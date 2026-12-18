import pytest

pytest.importorskip("sqlite_vec")

from people_context.adapters.sqlite import open_db
from people_context.adapters.sqlite.db import _discover_migrations
from people_context.adapters.sqlite.semantic import (
    SqliteProfileIndex,
    create_sqlite_vector_index,
    rollback_semantic_profiles,
)
from people_context.ports.semantic import SemanticDocument, SemanticIndexMetadata


def test_profiles_publish_independently_and_reject_stale_rebuild() -> None:
    conn = open_db(":memory:")
    a, b = SqliteProfileIndex(conn, "a"), SqliteProfileIndex(conn, "b")
    doc = SemanticDocument("person", "one", "one")
    meta = SemanticIndexMetadata("model", 2)
    for index in (a, b):
        index.publish([doc], [[1.0, 0.0]], meta, "v1", lambda: [doc])
    b.publish([doc], [[0.0, 1.0]], meta, "v1", lambda: [doc])
    with pytest.raises(ValueError, match="changed"):
        b.publish([doc], [[1.0, 0.0]], meta, "v1", lambda: [])
    assert a.search("person", [1.0, 0.0], 1)[0].distance == pytest.approx(0)
    assert b.search("person", [0.0, 1.0], 1)[0].distance == pytest.approx(0)
    rollback_semantic_profiles(conn)
    predecessor = max(version for version, _ in _discover_migrations() if version < 18)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == predecessor


def test_repair_requires_unchanged_profile_and_pending_record() -> None:
    conn = open_db(":memory:")
    index = SqliteProfileIndex(conn, "records-local")
    doc = SemanticDocument("fact", "one", "text")
    meta = SemanticIndexMetadata("model", 2)
    mapping = {("fact", "one"): ("person", "fingerprint")}
    index.publish([doc], [[1.0, 0.0]], meta, "records-v1", lambda: [doc], mapping, lambda: mapping)
    conn.execute("INSERT INTO semantic_profile_pending VALUES ('records-local', 'fact', 'one')")
    conn.commit()
    with pytest.raises(ValueError, match="profile changed"):
        index.repair("fact", "one", [1.0, 0.0], "person", "fingerprint", lambda: mapping[("fact", "one")],
                     SemanticIndexMetadata("different", 2), "records-v1")
    assert index.pending(10) == [("fact", "one")]
    index.repair("fact", "one", [0.0, 1.0], "person", "fingerprint", lambda: mapping[("fact", "one")],
                 meta, "records-v1")
    assert index.pending(10) == []
    assert index.search("fact", [0.0, 1.0], 1)[0].entity_id == "one"


def test_legacy_rebuild_rejects_invalid_vectors_without_replacing_index() -> None:
    conn = open_db(":memory:")
    index = create_sqlite_vector_index(conn)
    doc = SemanticDocument("person", "one", "one")
    meta = SemanticIndexMetadata("model", 256)
    vector = [1.0] + [0.0] * 255
    index.replace_all([doc], [vector], meta)
    with pytest.raises(ValueError, match="invalid semantic vector"):
        index.replace_all([doc], [[float("nan")] + [0.0] * 255], meta)
    assert index.search("person", vector, 1)[0].entity_id == "one"


def test_legacy_update_and_query_reject_zero_vectors() -> None:
    conn = open_db(":memory:")
    index = create_sqlite_vector_index(conn)
    vector = [1.0] + [0.0] * 255
    index.upsert("person", "one", vector)
    with pytest.raises(ValueError, match="invalid semantic vector"):
        index.upsert("person", "one", [0.0] * 256)
    with pytest.raises(ValueError, match="invalid semantic vector"):
        index.search("person", [0.0] * 256, 1)
    assert index.search("person", vector, 1)[0].entity_id == "one"


def test_filtered_search_ranks_only_selected_people() -> None:
    conn = open_db(":memory:")
    index = SqliteProfileIndex(conn, "records")
    docs = [SemanticDocument("fact", "best", "a"), SemanticDocument("fact", "selected", "b")]
    records = {("fact", "best"): ("other", "a"), ("fact", "selected"): ("chosen", "b")}
    index.publish(docs, [[1.0, 0.0], [0.0, 1.0]], SemanticIndexMetadata("m", 2), "records-v2",
                  lambda: docs, records, lambda: records)
    assert [hit.entity_id for hit in index.search("fact", [1.0, 0.0], 1)] == ["best"]
    assert [hit.entity_id for hit in index.search("fact", [1.0, 0.0], 1, ["chosen"])] == ["selected"]
    assert index.search("fact", [1.0, 0.0], 1, []) == []
