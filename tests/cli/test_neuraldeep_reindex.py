from pathlib import Path

import pytest

from people_context.adapters import neuraldeep_settings
from people_context.adapters.sqlite.db import open_db
from people_context.cli.main import main


class FakeProvider:
    model_id = "fake"
    dimension = 3

    def embed_packed(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--semantic", "--profile", "records-neuraldeep"],
        ["--repair-semantic-profile", "records-neuraldeep"],
    ],
)
def test_remote_rebuild_and_repair_are_explicit(tmp_path: Path, monkeypatch, arguments):
    db = tmp_path / "people.db"
    open_db(db).close()
    monkeypatch.setenv("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS", "1")
    monkeypatch.setattr(neuraldeep_settings, "create_records_provider", lambda: FakeProvider())
    assert main(["--db", str(db), "reindex", *arguments]) == 0
    conn = open_db(db)
    try:
        assert (
            conn.execute("SELECT projection FROM semantic_profiles WHERE profile = 'records-neuraldeep'").fetchone()[0]
            == "records-v2"
        )
    finally:
        conn.close()


def test_remote_rebuild_without_enable_or_semantic_never_calls_provider(tmp_path, monkeypatch):
    db = tmp_path / "people.db"
    open_db(db).close()
    monkeypatch.delenv("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS", raising=False)
    assert main(["--db", str(db), "reindex", "--profile", "records-neuraldeep"]) == 2
    assert main(["--db", str(db), "reindex", "--semantic", "--profile", "records-neuraldeep"]) == 1


def test_failed_remote_rebuild_keeps_published_profile(tmp_path, monkeypatch):
    from people_context.adapters.sqlite import semantic_records
    from people_context.app.semantic.record_projection import RecordProjection

    db = tmp_path / "people.db"
    open_db(db).close()
    record = RecordProjection("fact", "f1", "p1", "fictional", None, None)
    monkeypatch.setattr(semantic_records.SqliteRecordProjectionReader, "list_records", lambda self: [record])
    monkeypatch.setenv("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS", "1")
    monkeypatch.setattr(neuraldeep_settings, "create_records_provider", lambda: FakeProvider())
    args = ["--db", str(db), "reindex", "--semantic", "--profile", "records-neuraldeep"]
    assert main(args) == 0

    class FailingProvider(FakeProvider):
        def embed_packed(self, texts):
            raise RuntimeError("secret content")

    monkeypatch.setattr(neuraldeep_settings, "create_records_provider", lambda: FailingProvider())
    assert main(args) == 1
    conn = open_db(db)
    try:
        assert (
            conn.execute("SELECT model_id FROM semantic_profiles WHERE profile = 'records-neuraldeep'").fetchone()[0]
            == "fake"
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM semantic_profile_records WHERE profile = 'records-neuraldeep'"
            ).fetchone()[0]
            == 1
        )
    finally:
        conn.close()


def test_missing_vector_extension_refuses_before_provider(tmp_path, monkeypatch):
    from people_context.cli import maintenance

    db = tmp_path / "people.db"
    open_db(db).close()
    monkeypatch.setenv("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS", "1")
    calls = []
    monkeypatch.setattr(neuraldeep_settings, "create_records_provider", lambda: calls.append(1))

    def fail_index(*args):
        raise RuntimeError("sqlite-vec missing")

    monkeypatch.setattr(maintenance, "SqliteProfileIndex", fail_index)
    assert main(["--db", str(db), "reindex", "--semantic", "--profile", "records-neuraldeep"]) == 1
    assert calls == []


def test_remote_rebuild_sends_history_text_without_dates(tmp_path, monkeypatch):
    from people_context.adapters.sqlite import semantic_records
    from people_context.app.semantic.record_projection import RecordProjection

    db = tmp_path / "history.db"
    open_db(db).close()
    record = RecordProjection("affiliation", "role", "p", "engineer: old company", "2010", "2018")
    monkeypatch.setattr(semantic_records.SqliteRecordProjectionReader, "list_records", lambda self: [record])
    monkeypatch.setenv("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS", "1")
    sent = []

    class CapturingProvider(FakeProvider):
        def embed_packed(self, texts):
            sent.extend(texts)
            return super().embed_packed(texts)

    monkeypatch.setattr(neuraldeep_settings, "create_records_provider", CapturingProvider)
    assert main(["--db", str(db), "reindex", "--semantic", "--profile", "records-neuraldeep"]) == 0
    assert sent == ["engineer: old company"]
