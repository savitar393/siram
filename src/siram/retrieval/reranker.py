"""Cross-Encoder reranker untuk menyusun ulang kandidat hasil Hybrid RRF."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from siram.config import DEFAULT_RERANKER_MODEL


def _stable_sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Reranker berbasis SentenceTransformers CrossEncoder."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "Paket 'sentence-transformers' belum terinstal. "
                "Jalankan `pip install sentence-transformers` atau `pip install -e .`."
            ) from exc

        self.model_name = model_name
        self.cross_encoder = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Hitung ulang skor kandidat dengan kombinasi probabilitas cross-encoder dan prior RRF."""
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        ce_scores = self.cross_encoder.predict(pairs, show_progress_bar=False)

        reranked: List[Dict[str, Any]] = []
        for cand, ce_sc in zip(candidates, ce_scores):
            item = dict(cand)
            ce_val = float(ce_sc)
            item["rerank_score"] = ce_val
            prob_ce = _stable_sigmoid(ce_val)
            rrf_prior = float(cand.get("rrf_score", 0.0))
            item["final_score"] = 0.70 * prob_ce + 0.30 * (rrf_prior * 60.0)
            item["score"] = item["final_score"]
            reranked.append(item)

        reranked.sort(key=lambda x: x["final_score"], reverse=True)
        for idx, rec in enumerate(reranked, start=1):
            rec["rerank_rank"] = idx
        return reranked[:top_k]
