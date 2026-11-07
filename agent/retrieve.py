"""Step 4 — rank the filtered movies by similarity to the soft preferences (RAG).

Index layout (built offline by data/build_index.py):
    data/index/chunks.parquet   chunk_id, movie_id, source, review_id, review_author, text
    data/index/embeddings.npy   float32 [n_chunks, 384], L2-normalised, same row order

Because we filter first, search runs only over the chunks of the filtered
movies. That is at most a few thousand rows x 384 dims, so an exact numpy
dot product is fast enough. A FAISS index can be swapped in behind
`ChunkIndex` if needed.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from agent.schemas import Candidate, ExtractedRequest, Snippet
from agent.trace import Tracer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
POPULARITY_WEIGHT = 0.05  # small tie-breaker so well-known films win close calls
SNIPPET_WORDS = 70        # snippets shown to the LLM are trimmed to keep the prompt small


def trim_snippet(text: str, max_words: int = SNIPPET_WORDS) -> str:
    """Keep whole sentences up to ~max_words. The verifier checks quotes against
    this trimmed text, i.e. exactly what the LLM saw."""
    words = text.split()
    if len(words) <= max_words:
        return text
    cut = " ".join(words[:max_words])
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > len(cut) // 3 else cut


@dataclass
class ChunkIndex:
    chunks: pd.DataFrame
    embeddings: np.ndarray

    def __post_init__(self) -> None:
        if len(self.chunks) != len(self.embeddings):
            raise ValueError(f"{len(self.chunks)} chunks but {len(self.embeddings)} embeddings")
        self.chunks = self.chunks.reset_index(drop=True)
        self._movie_ids = self.chunks["movie_id"].to_numpy()
        self._by_id = dict(zip(self.chunks["chunk_id"], self.chunks.index))

    @classmethod
    def load(cls, index_dir: Path) -> "ChunkIndex":
        """Load chunks.parquet + embeddings.npy and check they line up."""
        chunks = pd.read_parquet(index_dir / "chunks.parquet")
        emb = np.load(index_dir / "embeddings.npy").astype(np.float32)
        return cls(chunks, emb)

    def chunk(self, chunk_id: str) -> dict | None:
        i = self._by_id.get(chunk_id)
        return None if i is None else self.chunks.iloc[i].to_dict()

    def search(
        self, query_vec: np.ndarray, movie_ids: Iterable[int], top_chunks: int | None = None
    ) -> pd.DataFrame:
        """Chunks (with a `score` column) restricted to `movie_ids`, best first."""
        mask = np.isin(self._movie_ids, np.fromiter(movie_ids, dtype=np.int64))
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return self.chunks.iloc[0:0].assign(score=pd.Series(dtype=float))
        scores = self.embeddings[idx] @ query_vec.astype(np.float32)
        out = self.chunks.iloc[idx].assign(score=scores).sort_values("score", ascending=False)
        return out.head(top_chunks) if top_chunks else out


class Embedder:
    """Thin wrapper so tests can replace the sentence-transformers model."""

    def __init__(self, model_name: str = EMBED_MODEL) -> None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised float32 vectors, shape [len(texts), dim]."""
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                 batch_size=64, show_progress_bar=False).astype(np.float32)


def build_query_texts(request: ExtractedRequest, refs: pd.DataFrame) -> list[str]:
    """Texts to embed: mood words + description, and each similar_to movie's overview.

    `soft.avoid` terms are NOT put in the query (embeddings don't handle
    negation); they are passed to the choose step instead.
    """
    soft = request.soft
    texts = []
    main = " ".join(filter(None, [soft.description, ", ".join(soft.mood)]))
    if main.strip():
        texts.append(main)
    for ref in refs.to_dict("records"):
        kw = ", ".join(list(ref.get("keywords") or [])[:8])
        texts.append(f"{ref['overview']} {kw}".strip())
    return texts or ["a great, popular, well-reviewed movie"]


def retrieve(
    request: ExtractedRequest,
    filtered: pd.DataFrame,
    index: ChunkIndex,
    embedder: Embedder,
    tracer: Tracer,
    refs: pd.DataFrame | None = None,
    k: int = 10,
    snippets_per_movie: int = 2,
    attempt: int = 0,
) -> list[Candidate]:
    """Return the top-k candidates from `filtered`, each with its best snippets.

    Movie score = best chunk similarity + a small popularity prior. Only movies
    that have at least one *review* snippet are returned, since the verifier
    requires a review quote.
    """
    with tracer.step("retrieve", attempt=attempt) as ev:
        refs = refs if refs is not None else filtered.iloc[0:0]
        texts = build_query_texts(request, refs)
        vecs = embedder.encode(texts)
        q = vecs.mean(axis=0)
        q /= np.linalg.norm(q) + 1e-9

        hits = index.search(q, filtered["movie_id"].tolist())
        candidates: list[Candidate] = []
        if not hits.empty:
            reviews = hits[hits["source"] == "review"]
            best = hits.groupby("movie_id")["score"].max()
            best = best[best.index.isin(reviews["movie_id"].unique())]
            meta = filtered.set_index("movie_id")
            votes = np.log1p(meta["vote_count"].astype(float))
            pop = (votes - votes.min()) / (votes.max() - votes.min() + 1e-9)
            final = (best + POPULARITY_WEIGHT * pop.reindex(best.index).fillna(0)).sort_values(ascending=False)
            for movie_id, score in final.head(k).items():
                row = meta.loc[movie_id]
                snips = reviews[reviews["movie_id"] == movie_id].head(snippets_per_movie)
                candidates.append(Candidate(
                    movie_id=int(movie_id),
                    title=row["title"],
                    year=None if pd.isna(row["year"]) else int(row["year"]),
                    genres=list(row["genres"]),
                    runtime_min=None if pd.isna(row["runtime_min"]) else int(row["runtime_min"]),
                    us_certification=row["us_certification"] if isinstance(row["us_certification"], str) else None,
                    overview=row["overview"],
                    score=round(float(score), 4),
                    snippets=[Snippet(chunk_id=s["chunk_id"], source="review", text=trim_snippet(s["text"]),
                                      score=round(float(s["score"]), 4),
                                      review_author=s.get("review_author"))
                              for s in snips.to_dict("records")],
                ))
        ev.input = {"query_texts": [t[:200] for t in texts], "n_filtered": len(filtered), "k": k}
        ev.output = {"n_chunks_searched": int(len(hits)),
                     "candidates": [{"movie_id": c.movie_id, "title": c.title, "score": c.score}
                                    for c in candidates]}
    return candidates
