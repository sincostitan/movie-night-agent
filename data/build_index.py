"""One-off: chunk overviews + reviews and embed them locally.

    python -m data.build_index

Reads data/movies.parquet and data/reviews.parquet, writes:
    data/index/chunks.parquet   chunk_id, movie_id, source, review_id, review_author, text
    data/index/embeddings.npy   float32 [n_chunks, 384], L2-normalised
    data/index/meta.json        model name, n_chunks, build date, input file hashes

Chunk ids: "o_{movie_id}" for overviews, "r_{review_id}_{i}" for review chunks.
Reviews are split on sentence boundaries into chunks of ~120 words (MiniLM
truncates at 256 word-pieces), so a quoted sentence is always inside one chunk.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

INDEX_DIR = Path("data/index")
DATA_DIR = Path("data")
CHUNK_WORDS = 120
MAX_REVIEWS_PER_MOVIE = 8
MAX_CHUNKS_PER_REVIEW = 5

_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(])")


def clean_review(text: str) -> str:
    """Strip markdown/HTML and collapse whitespace. The SAME cleaned text is what
    the verifier matches quotes against, so never clean differently elsewhere."""
    text = html.unescape(text or "")
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)            # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)         # links -> text
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"(\*\*|__|\*|~~|`)", "", text)                # emphasis markers
    text = re.sub(r"(?m)^\s{0,3}(#{1,6}|>|-{3,}|\*{3,})\s*", "", text)
    text = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
    """Split on sentence boundaries into chunks of at most ~max_words words."""
    chunks, current, count = [], [], 0
    for sentence in _SENT_SPLIT.split(text):
        words = sentence.split()
        if not words:
            continue
        while len(words) > max_words:  # one very long "sentence"
            if current:
                chunks.append(" ".join(current))
                current, count = [], 0
            chunks.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if count + len(words) > max_words and current:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(" ".join(words))
        count += len(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(movies: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in movies.itertuples():
        kw = ", ".join(list(m.keywords)[:10]) if m.keywords is not None else ""
        text = f"{m.title}. {m.overview} Keywords: {kw}".strip()
        rows.append({"chunk_id": f"o_{m.movie_id}", "movie_id": m.movie_id, "source": "overview",
                     "review_id": None, "review_author": None, "text": text})
    if not reviews.empty:
        reviews = reviews.assign(_len=reviews["content"].str.len())
        reviews = reviews.groupby("movie_id", group_keys=False).head(MAX_REVIEWS_PER_MOVIE)
        for r in reviews.itertuples():
            cleaned = clean_review(r.content)
            for i, chunk in enumerate(chunk_text(cleaned)[:MAX_CHUNKS_PER_REVIEW]):
                if len(chunk.split()) < 8:
                    continue
                rows.append({"chunk_id": f"r_{r.review_id}_{i}", "movie_id": r.movie_id,
                             "source": "review", "review_id": r.review_id,
                             "review_author": r.author, "text": chunk})
    return pd.DataFrame(rows)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    from agent.retrieve import EMBED_MODEL, Embedder

    movies = pd.read_parquet(DATA_DIR / "movies.parquet")
    reviews = pd.read_parquet(DATA_DIR / "reviews.parquet")
    chunks = build_chunks(movies, reviews)
    n_rev = (chunks.source == "review").sum()
    print(f"{len(chunks)} chunks ({n_rev} review chunks) from {len(movies)} movies")

    embedder = Embedder()
    texts = chunks["text"].tolist()
    parts = []
    batch = 2048
    for start in range(0, len(texts), batch):
        parts.append(embedder.encode(texts[start : start + batch]))
        print(f"  embedded {min(start + batch, len(texts))}/{len(texts)}", flush=True)
    emb = np.vstack(parts).astype(np.float32)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(INDEX_DIR / "chunks.parquet", index=False)
    np.save(INDEX_DIR / "embeddings.npy", emb)
    meta = {
        "model": EMBED_MODEL,
        "n_chunks": len(chunks),
        "n_review_chunks": int(n_rev),
        "n_movies": len(movies),
        "n_movies_with_reviews": int(chunks.loc[chunks.source == "review", "movie_id"].nunique()),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "movies_sha": _sha(DATA_DIR / "movies.parquet"),
        "reviews_sha": _sha(DATA_DIR / "reviews.parquet"),
    }
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
