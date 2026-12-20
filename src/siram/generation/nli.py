"""Verifier NLI independen untuk klaim dan kalimat jawaban (Fase 5.1, patch P9).

Pengganti verifier leksikal B4 (:func:`siram.generation.adaptive.verify_claims`) yang membuang token
pendek (``sks``, ``3``) dan bersifat semua-atau-tidak-sama-sekali.

Alur:

1. Passage dipecah menjadi **jendela 2-3 kalimat** (premis NLI dilatih pada pasangan <=512 token,
   sedangkan satu chunk bisa 600-850 token).
2. Untuk tiap unit (klaim atau kalimat jawaban) dipilih ``top_windows`` jendela dengan overlap
   term tertinggi; skor unit = entailment **maksimum** antar jendela.
3. Unit didukung bila ``entailment >= threshold`` dan ``entailment >= contradiction``.
4. :func:`verify_with_nli` memangkas klaim, kalimat jawaban, dan kutipan panjang yang tidak
   didukung, lalu hanya meminta abstain penuh bila **tidak ada** unit yang didukung.

Model tidak dimuat saat impor: :class:`HFNLIScorer` memuat ``transformers`` secara lazy. Tes memakai
penilai tiruan (:class:`NLIScorer` adalah protokol sederhana).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from siram.config import NLI_MODEL_PROFILES

STOPWORDS = frozenset(
    {
        "yang", "untuk", "dengan", "pada", "dari", "adalah", "dalam", "akan", "tidak", "atau",
        "dan", "ini", "itu", "apa", "serta", "agar", "adakah", "apakah", "bagaimana", "oleh",
        "the", "and", "for", "with", "di", "ke", "se", "juga", "dapat", "para", "sebagai",
    }
)
_TOKEN = re.compile(r"[a-z0-9]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")

DEFAULT_THRESHOLD = 0.5  # placeholder: WAJIB dikalibrasi di dev (A3), bukan di test
DEFAULT_TOP_WINDOWS = 6
DEFAULT_WINDOW_SENTENCES = 3
MAX_WINDOW_WORDS = 160
MAX_SENTENCE_WORDS = 60
MAX_ANSWER_UNITS = 12
MAX_QUOTE_CHARS = 300


# ----------------------------------------------------------------------------- teks

def content_terms(text: str) -> List[str]:
    """Token isi: huruf kecil, tanpa stopword; angka dan singkatan pendek (``3``, ``sks``) dipertahankan."""
    terms: List[str] = []
    for token in _TOKEN.findall(str(text).casefold()):
        if token in STOPWORDS:
            continue
        if len(token) >= 2 or token.isdigit():
            terms.append(token)
    return terms


def split_sentences(text: str, max_words: int = MAX_SENTENCE_WORDS) -> List[str]:
    """Pecah teks menjadi kalimat; fragmen <3 kata digabung, kalimat >``max_words`` dipotong."""
    parts = [p.strip() for p in _SENT_SPLIT.split(str(text or "")) if p and p.strip()]
    merged: List[str] = []
    for part in parts:
        if merged and len(part.split()) < 3:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    out: List[str] = []
    for sentence in merged:
        words = sentence.split()
        if len(words) <= max_words:
            out.append(sentence)
        else:
            for start in range(0, len(words), max_words):
                out.append(" ".join(words[start : start + max_words]))
    return out


def build_windows(
    text: str,
    size: int = DEFAULT_WINDOW_SENTENCES,
    stride: int = 1,
    max_words: int = MAX_WINDOW_WORDS,
) -> List[str]:
    """Jendela ``size`` kalimat berurutan (geser ``stride``); selalu menghasilkan >=1 jendela bila ada teks."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    size = max(1, int(size))
    stride = max(1, int(stride))
    if len(sentences) <= size:
        windows = [" ".join(sentences)]
    else:
        windows = [" ".join(sentences[i : i + size]) for i in range(0, len(sentences) - size + 1, stride)]
        last = " ".join(sentences[-size:])
        if windows[-1] != last:
            windows.append(last)
    clipped: List[str] = []
    for window in windows:
        words = window.split()
        clipped.append(window if len(words) <= max_words else " ".join(words[:max_words]))
    return clipped


def rank_windows(hypothesis: str, windows: Sequence[str], top_n: int) -> List[int]:
    """Indeks ``top_n`` jendela dengan overlap term tertinggi terhadap hipotesis (stabil untuk seri)."""
    terms = set(content_terms(hypothesis))
    scored: List[Tuple[float, int]] = []
    for index, window in enumerate(windows):
        window_terms = set(content_terms(window))
        overlap = (len(terms & window_terms) / len(terms)) if terms else 0.0
        scored.append((overlap, index))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [index for _, index in scored[: max(1, int(top_n))]]


def trim_quote(quote: str, max_chars: int = MAX_QUOTE_CHARS) -> str:
    """Pangkas kutipan ke ``max_chars`` pada batas kata. Awalan kutipan verbatim tetap verbatim."""
    text = str(quote or "")
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if " " in cut and not text[max_chars].isspace():
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip()


# ---------------------------------------------------------------------------- penilai

@dataclass(frozen=True)
class NLIScore:
    entailment: float
    neutral: float
    contradiction: float


class NLIScorer(Protocol):
    """Penilai NLI: ``score_pairs([(premis, hipotesis), ...])`` -> satu :class:`NLIScore` per pasangan."""

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[NLIScore]: ...


class HFNLIScorer:
    """Penilai NLI berbasis ``transformers`` (model NLI tiga kelas). Dimuat lazy."""

    def __init__(
        self,
        model_name: str,
        revision: Optional[str] = None,
        max_length: Optional[int] = None,
        batch_size: int = 16,
        device: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        profile = NLI_MODEL_PROFILES.get(model_name, {})
        self.model_name = model_name
        self.revision = revision if revision is not None else profile.get("revision")
        self.max_length = int(max_length or profile.get("max_length") or 512)
        self.batch_size = max(1, int(batch_size))
        self._device_request = device
        self._local_files_only = bool(local_files_only)
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._label_index: Dict[str, int] = {}
        self.device = ""
        self.tokenizer_source = model_name
        self._tokenizer_fallback = dict(profile.get("tokenizer_fallback") or {})

    def _load_tokenizer(self, auto_tokenizer: Any, kwargs: Dict[str, Any]) -> Any:
        """Muat tokenizer; bila gagal dan ada cadangan terdaftar, pakai tokenizer yang berkasnya identik."""
        try:
            return auto_tokenizer.from_pretrained(self.model_name, **kwargs)
        except Exception as exc:
            fallback = self._tokenizer_fallback
            if not fallback.get("name"):
                raise
            fb_kwargs: Dict[str, Any] = {"local_files_only": self._local_files_only}
            if fallback.get("revision"):
                fb_kwargs["revision"] = fallback["revision"]
            print(
                f"[nli] tokenizer {self.model_name} gagal dimuat ({type(exc).__name__}); "
                f"memakai tokenizer identik {fallback['name']}@{str(fallback.get('revision'))[:8]}"
            )
            tokenizer = auto_tokenizer.from_pretrained(fallback["name"], **fb_kwargs)
            self.tokenizer_source = f"{fallback['name']}@{fallback.get('revision')}"
            return tokenizer

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        kwargs: Dict[str, Any] = {"local_files_only": self._local_files_only}
        if self.revision:
            kwargs["revision"] = self.revision
        self._torch = torch
        self._tokenizer = self._load_tokenizer(AutoTokenizer, kwargs)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name, **kwargs)
        self.device = self._device_request or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self.device)
        self._model.eval()
        self._label_index = resolve_label_indices(dict(self._model.config.id2label))

    def describe(self) -> Dict[str, Any]:
        return {
            "model": self.model_name,
            "revision": self.revision,
            "tokenizer_source": self.tokenizer_source,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "device": self.device or self._device_request or "auto",
            "labels": dict(self._label_index),
        }

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[NLIScore]:
        if not pairs:
            return []
        self._load()
        torch = self._torch
        scores: List[NLIScore] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            encoded = self._tokenizer(
                [premise for premise, _ in batch],
                [hypothesis for _, hypothesis in batch],
                truncation="only_first",  # hipotesis (klaim) tidak boleh terpotong
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = self._model(**encoded).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row in probs:
                scores.append(
                    NLIScore(
                        entailment=float(row[self._label_index["entailment"]]),
                        neutral=float(row[self._label_index["neutral"]]),
                        contradiction=float(row[self._label_index["contradiction"]]),
                    )
                )
        return scores


def resolve_label_indices(id2label: Dict[Any, str]) -> Dict[str, int]:
    """Petakan label model (``entailment``/``neutral``/``contradiction``) ke indeks logit."""
    mapping: Dict[str, int] = {}
    for raw_index, label in id2label.items():
        name = str(label).casefold()
        index = int(raw_index)
        if "entail" in name:
            mapping["entailment"] = index
        elif "neutral" in name:
            mapping["neutral"] = index
        elif "contra" in name:
            mapping["contradiction"] = index
    missing = {"entailment", "neutral", "contradiction"} - set(mapping)
    if missing:
        raise ValueError(f"Label NLI tidak dikenali (hilang: {sorted(missing)}); id2label={dict(id2label)}")
    return mapping


# ---------------------------------------------------------------------------- penilaian

@dataclass
class UnitJudgement:
    text: str
    entailment: float
    contradiction: float
    supported: bool
    n_windows_scored: int
    best_window: str = ""
    # 5.2: indeks premis (passage) pemilik jendela terbaik, dan alasan penolakan atribusi ("" = lolos).
    source_index: int = -1
    attribution: str = ""

    def as_dict(self) -> Dict[str, Any]:
        data = {
            "text": self.text,
            "entailment": round(self.entailment, 4),
            "contradiction": round(self.contradiction, 4),
            "supported": self.supported,
            "n_windows_scored": self.n_windows_scored,
            "best_window": self.best_window[:240],
        }
        if self.attribution:
            data["attribution_rejected"] = self.attribution
        return data


def judge_units(
    units: Sequence[str],
    premise_texts: Sequence[str],
    scorer: NLIScorer,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_windows: int = DEFAULT_TOP_WINDOWS,
    window_sentences: int = DEFAULT_WINDOW_SENTENCES,
) -> List[UnitJudgement]:
    """Nilai tiap unit terhadap jendela terbaik dari ``premise_texts`` (satu panggilan penilai)."""
    windows: List[str] = []
    window_source: List[int] = []
    for premise_index, text in enumerate(premise_texts):
        built = build_windows(text, size=window_sentences)
        windows.extend(built)
        window_source.extend([premise_index] * len(built))
    unit_list = [str(u).strip() for u in units]
    pairs: List[Tuple[str, str]] = []
    owner: List[Tuple[int, int]] = []  # (indeks unit, indeks jendela)
    for unit_index, unit in enumerate(unit_list):
        if not unit or not windows:
            continue
        for window_index in rank_windows(unit, windows, top_windows):
            pairs.append((windows[window_index], unit))
            owner.append((unit_index, window_index))
    scores = scorer.score_pairs(pairs) if pairs else []

    best: Dict[int, Tuple[float, float, int]] = {}
    counts: Dict[int, int] = {}
    for (unit_index, window_index), score in zip(owner, scores):
        counts[unit_index] = counts.get(unit_index, 0) + 1
        current = best.get(unit_index)
        if current is None or score.entailment > current[0]:
            best[unit_index] = (score.entailment, score.contradiction, window_index)

    judgements: List[UnitJudgement] = []
    for unit_index, unit in enumerate(unit_list):
        if unit_index in best:
            entail, contra, window_index = best[unit_index]
            judgements.append(
                UnitJudgement(
                    text=unit,
                    entailment=entail,
                    contradiction=contra,
                    supported=bool(entail >= float(threshold) and entail >= contra),
                    n_windows_scored=counts.get(unit_index, 0),
                    best_window=windows[window_index],
                    source_index=window_source[window_index],
                )
            )
        else:
            judgements.append(UnitJudgement(unit, 0.0, 0.0, False, 0))
    return judgements


def answer_sentences(answer: str) -> List[str]:
    """Kalimat jawaban yang dinilai (maks ``MAX_ANSWER_UNITS``; sisanya digabung ke unit terakhir)."""
    sentences = split_sentences(answer)
    if len(sentences) <= MAX_ANSWER_UNITS:
        return sentences
    head = sentences[: MAX_ANSWER_UNITS - 1]
    head.append(" ".join(sentences[MAX_ANSWER_UNITS - 1 :]))
    return head


# --------------------------------------------------------------------------- verifier

@dataclass
class NLIVerification:
    claims: List[UnitJudgement]
    sentences: List[UnitJudgement]
    premise_scope: str
    n_premise_texts: int
    verifier_passed: bool
    pruned: Optional[Dict[str, Any]] = None
    quotes_trimmed: int = 0
    answer_pruned: bool = False
    answer_prune_skipped: bool = False
    attribution_rejected: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def n_claims(self) -> int:
        return len(self.claims)

    @property
    def n_claims_supported(self) -> int:
        return sum(1 for c in self.claims if c.supported)

    @property
    def unsupported_claims(self) -> List[str]:
        return [c.text for c in self.claims if not c.supported]

    @property
    def n_sentences(self) -> int:
        return len(self.sentences)

    @property
    def n_sentences_supported(self) -> int:
        return sum(1 for s in self.sentences if s.supported)


def select_premises(parsed: Dict[str, Any], passages: Sequence[Any], quote_checker: Any) -> Tuple[List[str], str]:
    """Premis = passage yang sitasinya lolos verifikasi kutipan; jika tak ada, seluruh konteks.

    ``quote_checker(quote, passage_text) -> bool``. Mengembalikan ``(teks_premis, cakupan)``.
    """
    chosen, scope = select_premise_passages(parsed, passages, quote_checker)
    return [p.text for p in chosen], scope


def select_premise_passages(
    parsed: Dict[str, Any], passages: Sequence[Any], quote_checker: Any
) -> Tuple[List[Any], str]:
    """Seperti :func:`select_premises` tetapi mengembalikan objek passage (metadata MK/prodi ikut)."""
    by_key: Dict[Tuple[str, str], List[Any]] = {}
    for passage in passages:
        by_key.setdefault((passage.doc_id, passage.section), []).append(passage)
    selected: List[Any] = []
    for citation in parsed.get("citations") or []:
        if not isinstance(citation, dict):
            continue
        quote = str(citation.get("quote") or "")
        if not quote:
            continue
        candidates = by_key.get((str(citation.get("doc_id", "")), str(citation.get("section", ""))), [])
        matched = next((c for c in candidates if quote_checker(quote, c.text)), None)
        if matched is not None and matched not in selected:
            selected.append(matched)
    if selected:
        return selected, "cited"
    return list(passages), "context_fallback"


def verify_with_nli(
    parsed: Optional[Dict[str, Any]],
    passages: Sequence[Any],
    scorer: NLIScorer,
    *,
    quote_checker: Any,
    threshold: float = DEFAULT_THRESHOLD,
    top_windows: int = DEFAULT_TOP_WINDOWS,
    window_sentences: int = DEFAULT_WINDOW_SENTENCES,
    prune_answer: bool = True,
    max_quote_chars: int = MAX_QUOTE_CHARS,
    check_attribution_enabled: bool = False,
) -> NLIVerification:
    """Verifikasi dan pangkas satu output terstruktur.

    - Output yang sudah abstain (``answer`` kosong) tidak diverifikasi (``verifier_passed=True``).
    - Klaim tak didukung dibuang; kalimat jawaban tak didukung dibuang bila ``prune_answer``
      (supaya ``answer`` tidak memuat isi yang klaimnya sudah dibuang).
    - Lolos bila ada >=1 unit didukung. Unit keputusan = klaim bila ada, selain itu kalimat jawaban.
    - Kutipan >``max_quote_chars`` dipangkas pada batas kata.
    """
    if not isinstance(parsed, dict) or not str(parsed.get("answer") or "").strip():
        return NLIVerification([], [], "none", 0, True, notes=["already_abstained_or_empty"])

    claims_in = [str(c).strip() for c in (parsed.get("claims") or []) if str(c).strip()]
    answer = str(parsed.get("answer") or "")
    sentences_in = answer_sentences(answer)
    premise_passages, scope = select_premise_passages(parsed, passages, quote_checker)
    premises = [p.text for p in premise_passages]
    judged = judge_units(
        claims_in + sentences_in,
        premises,
        scorer,
        threshold=threshold,
        top_windows=top_windows,
        window_sentences=window_sentences,
    )
    n_attribution_rejected = 0
    if check_attribution_enabled:
        from siram.generation.entities import check_attribution

        for unit in judged:
            if not unit.supported or not (0 <= unit.source_index < len(premise_passages)):
                continue
            verdict = check_attribution(unit.text, premise_passages[unit.source_index], list(passages))
            if not verdict.ok:
                unit.supported = False
                unit.attribution = verdict.reason
                n_attribution_rejected += 1
    claim_j = judged[: len(claims_in)]
    sent_j = judged[len(claims_in) :]

    decision_units = claim_j if claim_j else sent_j
    passed = any(u.supported for u in decision_units)
    result = NLIVerification(claim_j, sent_j, scope, len(premises), passed)
    result.attribution_rejected = n_attribution_rejected

    pruned = dict(parsed)
    kept_claims = [c.text for c in claim_j if c.supported]
    pruned["claims"] = kept_claims if claim_j else list(parsed.get("claims") or [])

    if prune_answer and sent_j:
        kept_sentences = [s.text for s in sent_j if s.supported]
        if kept_sentences and len(kept_sentences) < len(sent_j):
            pruned["answer"] = " ".join(kept_sentences)
            result.answer_pruned = True
        elif not kept_sentences and passed:
            result.answer_prune_skipped = True
            result.notes.append("answer_prune_skipped: klaim didukung tetapi tidak ada kalimat jawaban yang didukung")

    trimmed = 0
    new_citations: List[Dict[str, Any]] = []
    for citation in parsed.get("citations") or []:
        if not isinstance(citation, dict):
            continue
        entry = dict(citation)
        quote = str(entry.get("quote") or "")
        short = trim_quote(quote, max_quote_chars)
        if short != quote:
            entry["quote"] = short
            trimmed += 1
        new_citations.append(entry)
    pruned["citations"] = new_citations
    result.quotes_trimmed = trimmed
    result.pruned = pruned
    return result
