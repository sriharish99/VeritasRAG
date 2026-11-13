"""Detect supported PII and create redacted copies for cloud transmission.

Source documents remain unredacted in local storage. Callers must screen every
cloud-bound text and handle screening failures; this module is not an access-control
or prompt-injection boundary. Detection is best-effort, not a privacy guarantee.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import spacy
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from pydantic import BaseModel
from pydantic import Field as PydanticField

from observability.structured_logger import get_logger

logger = get_logger(__name__)

class PIIAuditEntry(BaseModel):
    """Redaction metadata without the detected value; offsets refer to the input text."""
    timestamp: datetime = PydanticField(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: str
    source: str
    entity_type: str
    replacement_token: str
    char_positions: List[int]


class PanRecognizer(PatternRecognizer):
    """Pattern-based PAN detection; this does not establish identifier validity."""
    def __init__(self) -> None:
        super().__init__(
            supported_entity="IN_PAN",
            name="PanRecognizer",
            patterns=[Pattern("PAN_INDIA", r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", 0.85)],
        )


class AadhaarRecognizer(PatternRecognizer):
    """Pattern-based Aadhaar detection, including supported masked forms; no checksum validation."""
    def __init__(self) -> None:
        super().__init__(
            supported_entity="IN_AADHAAR",
            name="AadhaarRecognizer",
            patterns=[
                Pattern(
                    "AADHAAR_INDIA",
                    r"\b(?:[0-9X*]{4}[\s\-]?[0-9X*]{4}[\s\-]?[0-9]{4})\b",
                    0.85,
                )
            ],
        )


_ENTITY_TOKENS: Dict[str, str] = {
    "PERSON": "[PERSON]",
    "EMAIL_ADDRESS": "[EMAIL]",
    "PHONE_NUMBER": "[PHONE]",
    "IN_PAN": "[PAN]",
    "IN_AADHAAR": "[AADHAAR]",
}

_OPERATORS: Dict[str, OperatorConfig] = {
    entity: OperatorConfig("replace", {"new_value": token})
    for entity, token in _ENTITY_TOKENS.items()
}

_SUPPORTED_ENTITIES = list(_ENTITY_TOKENS.keys())


_analyzer: Optional[AnalyzerEngine] = None
_anonymizer: Optional[AnonymizerEngine] = None
_AUDIT_LOG = Path("logs/pii_audit.log")

def _get_analyzer() -> AnalyzerEngine:
    """Lazily share the entity-detection engine and custom identifier recognizers."""
    global _analyzer
    if _analyzer is None:
        nlp_engine = SpacyNlpEngine(
            models=[{"lang_code": "en", "model_name": "en_core_web_sm"}]
        )
        _analyzer = AnalyzerEngine(nlp_engine = nlp_engine)
        _analyzer.registry.add_recognizer(PanRecognizer())
        _analyzer.registry.add_recognizer(AadhaarRecognizer())
    return _analyzer


def get_nlp_model() -> spacy.language.Language:
    """Expose the detector's shared language model for local routing.

    Initialises the detector on first access rather than loading another model copy.
    """
    return _get_analyzer().nlp_engine.nlp["en"]


def _get_anonymizer() -> AnonymizerEngine:
    global _anonymizer
    if _anonymizer is None:
        _anonymizer = AnonymizerEngine()
    return _anonymizer


# Only approved contact names and emails may bypass redaction.
_EXEMPTIBLE_ENTITIES: frozenset = frozenset({"PERSON", "EMAIL_ADDRESS"})

def _filter_allowlist(results: list, text: str, allowlist: Set[str]) -> list:
    """Exempt exact, case-insensitive approved names/emails; retain identifier detections."""
    if not allowlist:
        return results
    lower_allowlist = {a.lower() for a in allowlist}
    return [
        r for r in results
        if r.entity_type not in _EXEMPTIBLE_ENTITIES
        or text[r.start:r.end].lower() not in lower_allowlist
    ]


def _build_audit_entries(
    results: list,
    correlation_id: str,
    source: str,
) -> List[PIIAuditEntry]:
    """Create value-free audit metadata using original-text offsets."""
    return [
        PIIAuditEntry(
            correlation_id=correlation_id,
            source=source,
            entity_type=r.entity_type,
            replacement_token=_ENTITY_TOKENS.get(r.entity_type, "[REDACTED]"),
            char_positions=[r.start, r.end],
        )
        for r in results
    ]


def _batch_write_audit(entries: List[PIIAuditEntry]) -> None:
    """Append audit records; an audit-file error does not undo or block redaction."""
    if not entries:
        return
    try:
        _AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(_AUDIT_LOG, "a", encoding="utf-8") as f:
            f.writelines(entry.model_dump_json() + "\n" for entry in entries)
    except OSError as exc:
        logger.error("pii_audit_write_failed", extra={"error": str(exc)})


def redact(
    text: str,
    correlation_id: str = "",
    source: str = "query",
    allowlist: Optional[Set[str]] = None,
) -> Tuple[str, List[PIIAuditEntry]]:
    """Replace supported detections and return value-free audit metadata.

    The original input remains with the caller. Allowlist exemptions apply only to
    supported contact entity types and must be explicitly supplied by the caller.
    """
    analyzer = _get_analyzer()
    anonymizer = _get_anonymizer()

    results = analyzer.analyze(text=text, language="en", entities=_SUPPORTED_ENTITIES)
    results = _filter_allowlist(results, text, allowlist or set())

    if not results:
        return text, []

    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators=_OPERATORS,
    )

    audit_entries = _build_audit_entries(results, correlation_id, source)
    _batch_write_audit(audit_entries)

    logger.info(
        "pii_redacted",
        extra={
            "source": source,
            "correlation_id": correlation_id,
            "redactions": len(audit_entries),
            "types": list({e.entity_type for e in audit_entries}),
        },
    )
    return anonymized.text, audit_entries


@dataclass
class ScreeningResult:
    """Redacted transmission copies and audit metadata for one screening operation."""
    redacted_query: str
    redacted_chunks: List[str]
    pii_detected: bool
    audit_entries: List[PIIAuditEntry] = field(default_factory=list)


def screen_transmission(
    query: str,
    chunks: List[str],
    correlation_id: str = "",
    allowlist: Optional[Set[str]] = None,
) -> ScreeningResult:
    """Screen a question and retrieved texts without modifying source content.

    Return copies and detection metadata. The caller decides routing and must account
    for detection limits before sending the result to a cloud service.
    """
    resolved_allowlist = allowlist or set()

    redacted_query, query_audit = redact(
        query, correlation_id, source="query", allowlist=resolved_allowlist
    )

    redacted_chunks: List[str] = []
    chunk_audit: List[PIIAuditEntry] = []

    for i, chunk_text in enumerate(chunks):
        redacted, audit = redact(
            chunk_text,
            correlation_id,
            source=f"chunk_{i}",
            allowlist=resolved_allowlist,
        )
        redacted_chunks.append(redacted)
        chunk_audit.extend(audit)

    if chunk_audit:
        logger.info(
            "pii_redacted_from_chunks",
            extra={
                "correlation_id": correlation_id,
                "chunks_with_pii": len({e.source for e in chunk_audit}),
                "types": list({e.entity_type for e in chunk_audit}),
            },
        )

    all_audit = query_audit + chunk_audit
    return ScreeningResult(
        redacted_query=redacted_query,
        redacted_chunks=redacted_chunks,
        pii_detected=bool(all_audit),
        audit_entries=all_audit,
    )
