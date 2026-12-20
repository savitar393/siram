"""Akses Qdrant untuk indexing chunk RPS dan pencarian vektor.

Modul ini menjadi satu-satunya tempat yang berbicara dengan Qdrant sehingga
komponen lain (retriever, CLI, evaluasi) tidak bergantung langsung pada client.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from siram.config import DEFAULT_QDRANT_URL

# Field metadata yang diberi payload index agar filter B3 cepat.
PAYLOAD_INDEX_FIELDS: Tuple[str, ...] = (
    "doc_id",
    "kode_fakultas",
    "prodi",
    "jenjang",
    "kode_mk",
    "section",
    "chunk_strategy",
    "version",
)

# Field payload skalar yang disimpan apa adanya (selain teks chunk).
PAYLOAD_SCALAR_FIELDS: Tuple[str, ...] = (
    "doc_id",
    "parent_id",
    "kode_fakultas",
    "fakultas",
    "prodi",
    "jenjang",
    "kode_mk",
    "nama_mk",
    "semester",
    "sks",
    "jenis_mk",
    "tahun_rps",
    "version",
    "revision_number",
    "published_date",
    "effective_date",
    "effective_date_source",
    "section",
    "chunk_strategy",
    "chunk_index",
    "word_count",
    "parent_word_count",
)

_ID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


class QdrantStoreError(RuntimeError):
    """Kesalahan koneksi/operasi Qdrant."""


def point_id(chunk_id: str) -> str:
    """UUID deterministik dari chunk_id (Qdrant hanya menerima UUID/uint64)."""
    return str(uuid.uuid5(_ID_NAMESPACE, str(chunk_id)))


@dataclass(frozen=True)
class QdrantConfig:
    url: str = DEFAULT_QDRANT_URL
    api_key: Optional[str] = None
    timeout_s: float = 60.0
    prefer_grpc: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "timeout_s": self.timeout_s,
            "prefer_grpc": self.prefer_grpc,
            "api_key_set": bool(self.api_key),
        }


@dataclass
class CollectionSpec:
    """Parameter koleksi; disimpan di manifest agar reproducible."""

    name: str
    dim: int
    distance: str = "Cosine"
    on_disk_payload: bool = True
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dim": self.dim,
            "distance": self.distance,
            "on_disk_payload": self.on_disk_payload,
            "hnsw_m": self.hnsw_m,
            "hnsw_ef_construct": self.hnsw_ef_construct,
        }


def build_payload(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Ratakan metadata chunk menjadi payload Qdrant (tanpa nilai None)."""
    metadata = chunk.get("metadata") or {}
    payload: Dict[str, Any] = {"text": str(chunk.get("text", ""))}
    for field_name in PAYLOAD_SCALAR_FIELDS:
        value = metadata.get(field_name, chunk.get(field_name))
        if value is None or value == "":
            continue
        if isinstance(value, (str, int, float, bool)):
            payload[field_name] = value
    # pastikan identitas chunk selalu tersedia
    payload.setdefault("chunk_id", str(chunk.get("chunk_id", "")))
    if chunk.get("raw_body"):
        payload["raw_body_chars"] = len(str(chunk["raw_body"]))
    return payload


class QdrantVectorStore:
    """Pembungkus tipis qdrant-client dengan operasi yang dipakai pipeline SIRAM."""

    def __init__(self, config: Optional[QdrantConfig] = None) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover - bergantung environment
            raise QdrantStoreError(
                "Paket 'qdrant-client' belum terpasang. Jalankan `pip install qdrant-client` "
                "atau `pip install -e .`."
            ) from exc
        self.config = config or QdrantConfig()
        self._client = QdrantClient(
            url=self.config.url,
            api_key=self.config.api_key,
            timeout=self.config.timeout_s,
            prefer_grpc=self.config.prefer_grpc,
        )

    # ------------------------------------------------------------------ koneksi
    def ping(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception as exc:  # pragma: no cover - bergantung server
            raise QdrantStoreError(f"Qdrant tidak dapat dihubungi di {self.config.url}: {exc}") from exc

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # pragma: no cover - opsional
            pass

    # ------------------------------------------------------------------ koleksi
    def collection_exists(self, name: str) -> bool:
        try:
            return bool(self._client.collection_exists(name))
        except AttributeError:  # qdrant-client lama
            names = {c.name for c in self._client.get_collections().collections}
            return name in names

    def ensure_collection(self, spec: CollectionSpec, recreate: bool = False) -> None:
        from qdrant_client import models as qmodels

        if recreate and self.collection_exists(spec.name):
            self._client.delete_collection(spec.name)
        if self.collection_exists(spec.name):
            return
        self._client.create_collection(
            collection_name=spec.name,
            vectors_config=qmodels.VectorParams(
                size=int(spec.dim),
                distance=getattr(qmodels.Distance, spec.distance.upper(), qmodels.Distance.COSINE),
                on_disk=True,
            ),
            hnsw_config=qmodels.HnswConfigDiff(m=spec.hnsw_m, ef_construct=spec.hnsw_ef_construct),
            on_disk_payload=spec.on_disk_payload,
        )

    def create_payload_indexes(self, name: str, fields: Sequence[str] = PAYLOAD_INDEX_FIELDS) -> List[str]:
        from qdrant_client import models as qmodels

        created: List[str] = []
        for field_name in fields:
            try:
                self._client.create_payload_index(
                    collection_name=name,
                    field_name=field_name,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
                created.append(field_name)
            except Exception:
                # index yang sudah ada akan memunculkan error; abaikan agar idempoten
                continue
        return created

    def delete_collection(self, name: str) -> None:
        if self.collection_exists(name):
            self._client.delete_collection(name)

    def count(self, name: str) -> int:
        return int(self._client.count(collection_name=name, exact=True).count)

    def count_filtered(self, name: str, filters: Optional[Dict[str, Any]]) -> int:
        """Jumlah titik yang cocok dengan `filters` (sama seperti filter pencarian)."""
        return int(
            self._client.count(
                collection_name=name,
                count_filter=build_qdrant_filter(filters),
                exact=True,
            ).count
        )

    def list_collections(self) -> List[str]:
        """Nama semua koleksi (tanpa mengakses atribut privat client)."""
        response = self._client.get_collections()
        return sorted(collection.name for collection in response.collections)

    def info(self, name: str) -> Dict[str, Any]:
        detail = self._client.get_collection(name)
        vectors = getattr(detail.config.params, "vectors", None)
        dim = getattr(vectors, "size", None)
        distance = getattr(vectors, "distance", None)
        return {
            "name": name,
            "points_count": int(getattr(detail, "points_count", 0) or 0),
            "vectors_count": int(getattr(detail, "vectors_count", 0) or 0),
            "status": str(getattr(detail, "status", "")),
            "dim": dim,
            "distance": str(distance),
            "on_disk_payload": getattr(detail.config, "on_disk_payload", None),
            "payload_schema": list(getattr(detail, "payload_schema", {}) or {}),
        }

    # -------------------------------------------------------------------- titik
    def upsert_chunks(
        self,
        name: str,
        chunks: Sequence[Dict[str, Any]],
        vectors: Any,
        batch_size: int = 256,
        wait: bool = False,
        show_progress: bool = True,
    ) -> int:
        """Upsert chunk + vektor. `vectors` boleh ndarray (urutan sama dengan chunks)."""
        from qdrant_client import models as qmodels

        if len(chunks) == 0:
            return 0
        total = len(chunks)
        iterator: Iterable[int] = range(0, total, batch_size)
        progress = None
        if show_progress:
            try:
                from tqdm import tqdm

                progress = tqdm(total=total, unit="chunk", desc=f"upsert {name}")
            except Exception:  # pragma: no cover - tqdm opsional
                progress = None

        written = 0
        try:
            for start in iterator:
                end = min(start + batch_size, total)
                points = []
                for local_idx in range(start, end):
                    chunk = chunks[local_idx]
                    vector = vectors[local_idx]
                    points.append(
                        qmodels.PointStruct(
                            id=point_id(str(chunk["chunk_id"])),
                            vector=[float(x) for x in vector],
                            payload=build_payload(chunk),
                        )
                    )
                self._client.upsert(
                    collection_name=name,
                    points=points,
                    wait=(True if wait else (start + batch_size >= total)),
                )
                written += len(points)
                if progress is not None:
                    progress.update(len(points))
        finally:
            if progress is not None:
                progress.close()

        return written

    def iter_payloads(
        self,
        name: str,
        fields: Optional[Sequence[str]] = None,
        batch_size: int = 2000,
    ) -> Iterable[Dict[str, Any]]:
        """Iterasi payload seluruh titik koleksi (tanpa vektor), mis. untuk Index Gate."""
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=name,
                limit=int(batch_size),
                offset=offset,
                with_payload=list(fields) if fields else True,
                with_vectors=False,
            )
            for point in points:
                yield dict(point.payload or {})
            if offset is None:
                break

    def scroll(self, name: str, limit: int = 5) -> List[Dict[str, Any]]:
        points, _ = self._client.scroll(collection_name=name, limit=limit, with_payload=True, with_vectors=False)
        return [{"id": p.id, "payload": p.payload} for p in points]

    def search(
        self,
        name: str,
        vector: Sequence[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """Pencarian vektor (cosine). Skor yang dikembalikan Qdrant = similarity."""
        response = self._client.query_points(
            collection_name=name,
            query=[float(x) for x in vector],
            query_filter=build_qdrant_filter(filters),
            limit=int(limit),
            with_payload=True,
            with_vectors=False,
        )
        return list(response.points)


def build_qdrant_filter(filters: Optional[Dict[str, Any]]) -> Optional[Any]:
    """Konversi filter dict sederhana menjadi `qdrant_client.models.Filter`.

    Mendukung nilai tunggal (`{"prodi": "Informatika"}`) dan daftar nilai
    (`{"jenjang": ["S1", "D3"]}`). Nilai kosong/None diabaikan.
    """
    if not filters:
        return None
    from qdrant_client import models as qmodels

    conditions = []
    for key, value in filters.items():
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, (list, tuple, set)):
            values = [v for v in value if v not in (None, "")]
            if not values:
                continue
            conditions.append(
                qmodels.FieldCondition(key=key, match=qmodels.MatchAny(any=[str(v) for v in values]))
            )
        else:
            conditions.append(
                qmodels.FieldCondition(key=key, match=qmodels.MatchValue(value=value))
            )
    if not conditions:
        return None
    return qmodels.Filter(must=conditions)


def collection_manifest_entry(
    spec: CollectionSpec,
    count: int,
    chunk_file_sha256: str,
    chunk_file_mb: float,
    embedding_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "collection": spec.as_dict(),
        "points": int(count),
        "chunk_file_sha256": chunk_file_sha256,
        "chunk_file_mb": chunk_file_mb,
        "est_vector_index_mb": round((int(count) * int(spec.dim) * 4) / (1024.0 * 1024.0), 2),
    }
    if embedding_spec:
        entry["embedding"] = embedding_spec
    return entry
