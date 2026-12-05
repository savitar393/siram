"""Embedding chunk RPS dengan SentenceTransformer (default: multilingual-e5-small).

Aturan penting model e5:
- Index memakai prefix ``passage: `` dan query memakai ``query: `` (harus konsisten).
- Embedding dinormalisasi (cosine similarity setara dot product).
- ``max_seq_length`` dipaksa dari profil model; model 128 token (MiniLM) ditolak
  karena akan memotong mayoritas isi chunk (median 1.000-2.000 karakter).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from siram.config import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_MODEL_PROFILES,
    EMBEDDING_MODEL_REVISIONS,
    embedding_slug,
)

MIN_ACCEPTABLE_MAX_SEQ_LENGTH = 256


class EmbedderError(RuntimeError):
    """Kesalahan konfigurasi/eksekusi embedder."""


@dataclass(frozen=True)
class EmbeddingSpec:
    """Metadata yang wajib ikut tercatat di manifest dan nama koleksi."""

    model_name: str
    dim: int
    max_seq_length: int
    query_prefix: str
    passage_prefix: str
    normalize: bool = True
    model_revision: str = ""

    @property
    def slug(self) -> str:
        return embedding_slug(self.model_name)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dim": self.dim,
            "max_seq_length": self.max_seq_length,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "normalize": self.normalize,
            "model_revision": self.model_revision,
            "slug": self.slug,
        }


class Embedder:
    """Wrapper tipis SentenceTransformer dengan guard profil dan batch encoding."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: Optional[str] = None,
        batch_size: int = 64,
        show_progress: bool = True,
        allow_legacy_model: bool = False,
        trust_remote_code: bool = False,
        model_revision: Optional[str] = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - bergantung environment
            raise EmbedderError(
                "Paket 'sentence-transformers' belum terpasang. Jalankan `pip install -e .`."
            ) from exc

        profile = EMBEDDING_MODEL_PROFILES.get(model_name, {})
        if profile.get("legacy") and not allow_legacy_model:
            raise EmbedderError(
                f"Model '{model_name}' hanya mendukung {profile.get('max_seq_length')} token sehingga "
                "memotong isi chunk. Gunakan intfloat/multilingual-e5-small (512 token) atau "
                "set `allow_legacy_model=True` bila benar-benar disengaja."
            )

        self.batch_size = int(batch_size)
        self.show_progress = bool(show_progress)
        revision = (
            model_revision
            if model_revision is not None
            else EMBEDDING_MODEL_REVISIONS.get(model_name, "")
        )
        self._model = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
            revision=revision or None,
        )

        resolved_dim = int(self._model.get_sentence_embedding_dimension() or profile.get("dim") or 0)
        if resolved_dim <= 0:
            raise EmbedderError(f"Tidak dapat menentukan dimensi embedding untuk model '{model_name}'.")

        model_max_seq = int(getattr(self._model, "max_seq_length", 0) or profile.get("max_seq_length") or 0)
        max_seq = int(profile.get("max_seq_length") or model_max_seq or 0)
        if max_seq and model_max_seq and max_seq > model_max_seq:
            raise EmbedderError(
                f"Profil model meminta max_seq_length={max_seq}, tetapi model hanya mendukung {model_max_seq}."
            )
        if not max_seq or max_seq < MIN_ACCEPTABLE_MAX_SEQ_LENGTH:
            raise EmbedderError(
                f"max_seq_length={max_seq} terlalu kecil (minimal {MIN_ACCEPTABLE_MAX_SEQ_LENGTH} token); "
                "chunk RPS akan terpotong sehingga kualitas retrieval turun."
            )
        self._model.max_seq_length = max_seq

        self.spec = EmbeddingSpec(
            model_name=model_name,
            dim=resolved_dim,
            max_seq_length=max_seq,
            query_prefix=str(profile.get("query_prefix", "")),
            passage_prefix=str(profile.get("passage_prefix", "")),
            normalize=True,
            model_revision=str(revision or ""),
        )

    # ------------------------------------------------------------------ encode
    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.spec.dim), dtype=np.float32)
        payload = [f"{prefix}{text}" for text in texts]
        vectors = self._model.encode(
            payload,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.spec.normalize,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Embed chunk untuk indexing (prefix ``passage: ``)."""
        return self._encode(texts, self.spec.passage_prefix)

    def encode_query(self, query: str) -> np.ndarray:
        """Embed satu query (prefix ``query: ``)."""
        return self._encode([query], self.spec.query_prefix)[0]

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode(queries, self.spec.query_prefix)

    # ------------------------------------------------------------------ utility
    @property
    def dim(self) -> int:
        return self.spec.dim

    def collection_name(self, prefix: str, strategy: str) -> str:
        return f"{prefix}_{strategy}_{self.spec.slug}_{self.spec.dim}"

    def texts_fingerprint(self, texts: Iterable[str]) -> str:
        """Sidik jari urutan teks yang di-embed (untuk verifikasi manifest)."""
        digest = hashlib.sha256()
        for text in texts:
            digest.update(text.encode("utf-8"))
            digest.update(b"\x1e")
        return digest.hexdigest()

    def close(self) -> None:
        """Lepaskan model dari memori GPU bila memungkinkan."""
        try:
            del self._model
        finally:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # pragma: no cover - opsional
                pass


def l2_norm(vector: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(vector, dtype=np.float32)))


def assert_normalized(vectors: np.ndarray, tolerance: float = 1e-3) -> None:
    """Pastikan vektor benar-benar ternormalisasi (prasyarat cosine similarity)."""
    if vectors.size == 0:
        return
    norms = np.linalg.norm(vectors, axis=1)
    worst = float(np.max(np.abs(norms - 1.0)))
    if worst > tolerance:
        raise EmbedderError(f"Vektor tidak ternormalisasi (deviasi maksimum {worst:.4f}).")


def save_embeddings(
    path: Union[str, Path],
    vectors: np.ndarray,
    chunk_ids: Sequence[str],
    spec: EmbeddingSpec,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Simpan matriks embedding + urutan chunk_id ke satu berkas .npz."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(list(chunk_ids), dtype=object)
    meta = {
        "spec": spec.as_dict(),
        "count": int(len(chunk_ids)),
        "dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
    }
    if extra:
        meta.update(extra)
    np.savez_compressed(
        out_path,
        vectors=np.asarray(vectors, dtype=np.float32),
        chunk_ids=ids,
        meta=np.asarray([meta], dtype=object),
    )
    return out_path


def load_embeddings(path: Union[str, Path]) -> Dict[str, Any]:
    """Muat kembali berkas .npz hasil :func:`save_embeddings`."""
    data = np.load(Path(path), allow_pickle=True)
    meta = data["meta"][0] if "meta" in data else {}
    return {
        "vectors": np.asarray(data["vectors"], dtype=np.float32),
        "chunk_ids": [str(x) for x in data["chunk_ids"].tolist()],
        "meta": dict(meta) if isinstance(meta, dict) else {},
    }


def estimate_embedding_cost(
    n_chunks: int,
    mean_chars: float,
    chars_per_token: float = 3.5,
    throughput_tokens_per_s: float = 25000.0,
) -> Dict[str, float]:
    """Estimasi kasar biaya embedding (token dan detik) untuk perencanaan eksperimen."""
    tokens = max(0.0, float(n_chunks) * max(0.0, mean_chars) / max(0.1, chars_per_token))
    seconds = tokens / max(1.0, throughput_tokens_per_s)
    return {
        "n_chunks": float(n_chunks),
        "estimated_tokens": round(tokens, 0),
        "estimated_seconds": round(seconds, 1),
        "estimated_minutes": round(seconds / 60.0, 1),
    }
