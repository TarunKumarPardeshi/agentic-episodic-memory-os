"""Zero-cost deterministic local text embeddings and lexical similarity."""

import hashlib
import math
import re
from typing import List, Set

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "with",
}


def tokenize(text: str) -> List[str]:
    """Extract normalized non-stopword tokens from input text."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


def estimate_tokens(text: str) -> int:
    """Fast BPE-equivalent token count heuristic (~4 chars/token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class LocalHashEmbedder:
    """Feature-hashing n-gram embedder requiring zero external APIs or GPUs."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed(self, text: str) -> List[float]:
        """Map unigrams and bigrams into an L2-normalized dense vector."""
        tokens = tokenize(text)
        if not tokens:
            return [0.0] * self.dim

        vec = [0.0] * self.dim
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "little")
            idx = raw_int % self.dim
            sign = 1.0 if ((raw_int >> 8) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute bounded cosine similarity in [0.0, 1.0] for retrieval scoring."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(0.0, min(1.0, dot))


def jaccard_overlap(text_a: str, text_b: str) -> float:
    """Compute token-level Jaccard similarity for hybrid lexical reinforcement."""
    set_a = set(tokenize(text_a))
    set_b = set(tokenize(text_b))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)
