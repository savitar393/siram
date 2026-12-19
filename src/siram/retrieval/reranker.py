"""Cross-Encoder reranker untuk menyusun ulang kandidat hasil Hybrid RRF (patch P3).

Perbaikan dari versi sebelumnya:

* Model default ``BAAI/bge-reranker-v2-m3`` (multibahasa, ``max_length=1024``) menggantikan
  ``ms-marco-MiniLM-L-6-v2`` yang hanya dilatih untuk bahasa Inggris. Revisi di-pin.
* Skor RRF dinormalisasi ke [0, 1] sebelum digabung. Rumus lama ``rrf_prior * 60`` bisa mencapai
  1,967 sehingga prior RRF mengalahkan cross-encoder yang bobotnya 0,70.
* Logit mentah diminta dari cross-encoder (``Identity``) lalu disigmoid SATU kali di sini. Model
  satu-label yang config-nya tidak menyebut aktivasi (termasuk BGE) sudah menyigmoid di
  ``predict``; menyigmoid lagi memampatkan probabilitas ke (0,5; 0,73) dan menghapus daya beda.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Dict, List, Optional, Sequence

from siram.config import DEFAULT_RERANKER_MODEL, RERANKER_MODEL_PROFILES

DEFAULT_CE_WEIGHT = 0.70
DEFAULT_RRF_WEIGHT = 0.30
# Skor RRF maksimum untuk rrf_k=60 dan bobot dense=bm25=1; dipakai bila kandidat belum membawa `rrf_norm`.
RRF_DEFAULT_MAX = 2.0 / 61.0


def _stable_sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normalized_rrf(candidate: Dict[str, Any]) -> float:
    """Skor RRF kandidat dalam [0, 1]."""
    value = candidate.get("rrf_norm")
    if value is None:
        value = float(candidate.get("rrf_score", 0.0)) / RRF_DEFAULT_MAX
    return min(1.0, max(0.0, float(value)))


class CrossEncoderReranker:
    """Reranker berbasis SentenceTransformers CrossEncoder.

    ``final_score = ce_weight * sigmoid(logit) + rrf_weight * rrf_norm`` selalu berada di [0, 1].
    ``cross_encoder`` dapat disuntikkan (tes atau model yang sudah dimuat).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        max_length: Optional[int] = None,
        revision: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 16,
        ce_weight: float = DEFAULT_CE_WEIGHT,
        rrf_weight: float = DEFAULT_RRF_WEIGHT,
        cross_encoder: Any = None,
    ) -> None:
        if abs((ce_weight + rrf_weight) - 1.0) > 1e-9 or ce_weight < 0 or rrf_weight < 0:
            raise ValueError("ce_weight dan rrf_weight harus tidak negatif dan berjumlah 1,0.")
        profile = RERANKER_MODEL_PROFILES.get(model_name, {})
        self.model_name = model_name
        self.max_length = max_length if max_length is not None else profile.get("max_length")
        self.revision = revision if revision is not None else profile.get("revision")
        self.batch_size = int(batch_size)
        self.ce_weight = float(ce_weight)
        self.rrf_weight = float(rrf_weight)

        if cross_encoder is not None:
            self.cross_encoder = cross_encoder
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "Paket 'sentence-transformers' belum terinstal. "
                "Jalankan `pip install sentence-transformers` atau `pip install -e .`."
            ) from exc

        kwargs: Dict[str, Any] = {}
        if self.max_length:
            kwargs["max_length"] = int(self.max_length)
        if self.revision:
            kwargs["revision"] = self.revision
        if device:
            kwargs["device"] = device
        self.cross_encoder = CrossEncoder(model_name, **kwargs)

    # ------------------------------------------------------------------ util
    def describe(self) -> Dict[str, Any]:
        """Deskriptor untuk manifest run."""
        return {
            "model": self.model_name,
            "revision": self.revision,
            "max_length": self.max_length,
            "ce_weight": self.ce_weight,
            "rrf_weight": self.rrf_weight,
            "score": "ce_weight*sigmoid(logit) + rrf_weight*rrf_norm",
        }

    def _predict_logits(self, pairs: Sequence[Sequence[str]]) -> List[float]:
        """Logit mentah (tanpa aktivasi), apa pun default aktivasi modelnya.

        Nama argumen berbeda antar versi sentence-transformers (``activation_fct`` pada v3-v5,
        ``activation_fn`` pada v6); keduanya ditangani. Bila tidak ada, gagal keras: lebih baik
        berhenti daripada diam-diam memakai probabilitas yang disigmoid dua kali.
        """
        import numpy as np
        import torch

        params = inspect.signature(self.cross_encoder.predict).parameters
        kwargs: Dict[str, Any] = {"show_progress_bar": False}
        if "batch_size" in params:
            kwargs["batch_size"] = self.batch_size
        if "activation_fn" in params:
            kwargs["activation_fn"] = torch.nn.Identity()
        elif "activation_fct" in params:
            kwargs["activation_fct"] = torch.nn.Identity()
        else:
            raise RuntimeError(
                "CrossEncoder.predict tidak menerima activation_fn/activation_fct; "
                "tidak dapat menjamin logit mentah. Perbarui/pin versi sentence-transformers."
            )
        scores = self.cross_encoder.predict(list(pairs), **kwargs)
        return [float(v) for v in np.asarray(scores, dtype=float).reshape(-1)]

    # ---------------------------------------------------------------- rerank
    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Hitung ulang skor kandidat dengan kombinasi probabilitas cross-encoder dan prior RRF."""
        if not candidates:
            return []
        logits = self._predict_logits([(query, c["text"]) for c in candidates])
        if len(logits) != len(candidates):
            raise RuntimeError(f"Jumlah skor ({len(logits)}) tidak sama dengan kandidat ({len(candidates)}).")

        reranked: List[Dict[str, Any]] = []
        for cand, logit in zip(candidates, logits):
            item = dict(cand)
            prob = _stable_sigmoid(logit)
            rrf_norm = normalized_rrf(cand)
            item["rerank_score"] = logit
            item["rerank_prob"] = prob
            item["rrf_norm"] = rrf_norm
            item["final_score"] = self.ce_weight * prob + self.rrf_weight * rrf_norm
            item["score"] = item["final_score"]
            reranked.append(item)

        reranked.sort(key=lambda x: x["final_score"], reverse=True)
        for idx, rec in enumerate(reranked, start=1):
            rec["rerank_rank"] = idx
        return reranked[:top_k]
