"""Check screening policy and element grouping independently of NLP model accuracy."""
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

from presidio_analyzer import RecognizerResult
from presidio_anonymizer import AnonymizerEngine

from ingestion import pii_shield
from ingestion.parsers.unstructured_parser import UnstructuredParser


def test_contact_allowlist_does_not_exempt_identifiers(monkeypatch, tmp_path):
    text = "Alice alice@example.org ABCDE1234F"
    analyzer = Mock()
    analyzer.analyze.return_value = [
        RecognizerResult("PERSON", 0, 5, 0.9),
        RecognizerResult("EMAIL_ADDRESS", 6, 23, 0.9),
        RecognizerResult("IN_PAN", 24, 34, 0.9),
    ]
    monkeypatch.setattr(pii_shield, "_get_analyzer", lambda: analyzer)
    monkeypatch.setattr(pii_shield, "_get_anonymizer", lambda: AnonymizerEngine())
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(pii_shield, "_AUDIT_LOG", audit_path)
    redacted, audit = pii_shield.redact(
        text, "request-1", allowlist={"ALICE", "ALICE@EXAMPLE.ORG", "ABCDE1234F"},
    )
    assert redacted == "Alice alice@example.org [PAN]"
    assert len(audit) == 1 and audit[0].entity_type == "IN_PAN"
    assert audit[0].correlation_id == "request-1"
    assert "ABCDE1234F" not in audit_path.read_text()
    assert text == "Alice alice@example.org ABCDE1234F"


def test_screening_covers_query_and_every_chunk_without_mutating_sources(monkeypatch):
    audit = pii_shield.PIIAuditEntry(
        correlation_id="request", source="query", entity_type="PERSON",
        replacement_token="[PERSON]", char_positions=[0, 5],
    )
    redact = Mock(side_effect=[("[PERSON] asks", [audit]), ("clean", []), ("[PERSON]", [audit])])
    monkeypatch.setattr(pii_shield, "redact", redact)
    chunks = ["clean", "Alice"]
    result = pii_shield.screen_transmission("Alice asks", chunks, "request", {"HR"})
    assert result.redacted_query == "[PERSON] asks"
    assert result.redacted_chunks == ["clean", "[PERSON]"]
    assert result.pii_detected and len(result.audit_entries) == 2
    assert chunks == ["clean", "Alice"]
    assert [call.kwargs["source"] for call in redact.call_args_list] == ["query", "chunk_0", "chunk_1"]
    assert all(call.kwargs["allowlist"] == {"HR"} for call in redact.call_args_list)


def test_non_pdf_elements_group_by_page_and_default_missing_page(tmp_path, monkeypatch):
    class Element:
        def __init__(self, text, page):
            self.text = text
            self.metadata = SimpleNamespace(page_number=page)

        def __str__(self):
            return self.text

    partition_module = ModuleType("unstructured.partition.auto")
    partition_module.partition = Mock(return_value=[
        Element("second page", 2), Element("first page", None),
        Element("continuation", 2), Element(" ", 3),
    ])
    monkeypatch.setitem(sys.modules, "unstructured.partition.auto", partition_module)
    path = tmp_path / "policy.html"
    path.write_text("placeholder")
    pages = UnstructuredParser().parse(str(path))
    assert [(page.page_no, page.text) for page in pages] == [
        (1, "first page"), (2, "second page\ncontinuation"),
    ]
