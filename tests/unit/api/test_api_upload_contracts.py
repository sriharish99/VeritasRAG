from pathlib import Path
import tempfile
from unittest.mock import Mock

import pytest


@pytest.fixture
def upload_setup(api_client, monkeypatch, tmp_path):
    module = api_client.modules.ingest
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    original = tempfile.NamedTemporaryFile
    monkeypatch.setattr(module.tempfile, "NamedTemporaryFile", lambda **kwargs: original(dir=upload_dir, **kwargs))
    jobs, thread = Mock(), Mock()
    monkeypatch.setattr(module, "create_ingestion_job", jobs)
    monkeypatch.setattr(module, "Thread", thread)
    return module, jobs, thread, upload_dir


@pytest.mark.parametrize("case,status", [("user", 403), ("name", 422), ("extension", 400), ("size", 413)])
def test_invalid_uploads_do_not_schedule_processing(api_client, upload_setup, monkeypatch, case, status):
    module, jobs, thread, directory = upload_setup
    if case == "size":
        monkeypatch.setattr(module, "_MAX_UPLOAD_BYTES", 4)
    response = api_client.client.post("/admin/ingest", headers=api_client.headers["user" if case == "user" else "admin"],
        data={"doc_name": " " if case == "name" else "Policy"},
        files={"file": ("file.exe" if case == "extension" else "file.pdf", b"content", "application/pdf")})
    assert response.status_code == status
    jobs.assert_not_called()
    thread.assert_not_called()
    assert list(directory.iterdir()) == []


def test_valid_upload_returns_job_id_and_preserves_file_for_worker(api_client, upload_setup):
    _, jobs, thread, _ = upload_setup
    response = api_client.client.post("/admin/ingest", headers=api_client.headers["admin"],
        data={"doc_name": " Policy "}, files={"file": ("policy.pdf", b"document", "application/pdf")})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued" and body["doc_name"] == "Policy"
    jobs.assert_called_once_with(api_client.db, body["job_id"], "Policy")
    args = thread.call_args.kwargs["args"]
    assert args[0] == body["job_id"] and args[2] == "Policy"
    assert Path(args[1]).read_bytes() == b"document"
    thread.return_value.start.assert_called_once()


def test_worker_start_failure_marks_job_failed_and_removes_upload(api_client, upload_setup, monkeypatch):
    module, _, thread, directory = upload_setup
    thread.return_value.start.side_effect = RuntimeError("cannot start")
    update = Mock()
    monkeypatch.setattr(module, "update_ingestion_job", update)
    response = api_client.client.post("/admin/ingest", headers=api_client.headers["admin"],
        data={"doc_name": "Policy"}, files={"file": ("policy.pdf", b"document", "application/pdf")})
    assert response.status_code == 500 and list(directory.iterdir()) == []
    assert update.call_args.args[2] == "failed"
