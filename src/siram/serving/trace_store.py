"""Penyimpanan trace JSONL thread-safe untuk observabilitas dan /v1/traces/{trace_id}."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional

from siram.serving.schemas import QueryResponse, TraceSummaryItem


class TraceStore:
    """Simpan dan baca ulang jejak lengkap query SIRAM dalam format JSONL."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cache: Dict[str, QueryResponse] = {}
        self._order: List[str] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.path.exists():
            return
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            text = line.strip()
            if not text:
                continue
            try:
                record = QueryResponse.model_validate_json(text)
            except Exception:
                continue
            self._cache[record.trace_id] = record
            self._order.append(record.trace_id)

    def append(self, record: QueryResponse) -> None:
        payload = record.model_dump_json() + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
            self._cache[record.trace_id] = record
            self._order.append(record.trace_id)

    def get(self, trace_id: str) -> Optional[QueryResponse]:
        with self._lock:
            return self._cache.get(trace_id)

    def list_recent(self, limit: int = 20) -> List[TraceSummaryItem]:
        with self._lock:
            ids = list(reversed(self._order[-max(1, limit) :]))
            items: List[TraceSummaryItem] = []
            for tid in ids:
                rec = self._cache.get(tid)
                if rec is None:
                    continue
                items.append(
                    TraceSummaryItem(
                        trace_id=rec.trace_id,
                        created_at=rec.created_at,
                        config=rec.config,
                        budget=rec.budget,
                        query=rec.query,
                        verdict=rec.verdict,
                        fallback_kind=rec.fallback.kind,
                        total_ms=rec.latency_ms.total_ms,
                    )
                )
            return items
