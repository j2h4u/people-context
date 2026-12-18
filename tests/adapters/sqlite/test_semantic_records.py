from people_context.adapters.semantic_record_search import RecordSearch
from people_context.adapters.sqlite import open_db
from people_context.adapters.sqlite.semantic import SqliteProfileIndex
from people_context.adapters.sqlite.semantic_records import SqliteRecordProjectionReader
from people_context.ports.semantic import SemanticDocument, SemanticIndexMetadata


def test_records_are_visible_and_stale_fingerprints_do_not_rank() -> None:
    conn = open_db(":memory:")
    with conn:
        conn.execute(
            "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
            "VALUES ('p', 'Tatiana', 'tatiana', '2026', '2026')"
        )
        conn.execute(
            "INSERT INTO facts (id, person_id, predicate, value, recorded_at, sensitivity, provenance_source) "
            "VALUES ('f', 'p', 'job', 'guide', '2026', 'personal', 'test')"
        )
        conn.execute(
            "INSERT INTO facts (id, person_id, predicate, value, recorded_at, sensitivity, provenance_source) "
            "VALUES ('hidden', 'p', 'secret', 'sentinel', '2026', 'sensitive', 'test')"
        )
    reader = SqliteRecordProjectionReader(conn)
    records = reader.list_records()
    assert [r.entity_id for r in records] == ["f"]
    index = SqliteProfileIndex(conn, "records-local")
    docs = [SemanticDocument(r.kind, r.entity_id, r.text) for r in records]
    mapping = {(r.kind, r.entity_id): (r.person_id, r.fingerprint) for r in records}
    index.publish(
        docs, [[1.0, 0.0]], SemanticIndexMetadata("test", 2), "records-v1", lambda: docs, mapping, lambda: mapping
    )
    search = RecordSearch(index, reader, lambda _query: [])
    assert search.execute("guide", [1.0, 0.0], 10)["results"][0]["best_record"]["id"] == "f"
    with conn:
        conn.execute("UPDATE facts SET sensitivity = 'sensitive' WHERE id = 'f'")
    assert search.execute("guide", [1.0, 0.0], 10)["results"] == []


def test_pending_change_is_reindexed_on_next_search() -> None:
    import asyncio

    conn = open_db(":memory:")
    with conn:
        conn.execute(
            "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
            "VALUES ('p', 'Tatiana', 'tatiana', '2026', '2026')"
        )
        conn.execute(
            "INSERT INTO facts (id, person_id, predicate, value, recorded_at, sensitivity, provenance_source) "
            "VALUES ('f', 'p', 'job', 'guide', '2026', 'personal', 'test')"
        )
    reader = SqliteRecordProjectionReader(conn)
    records = reader.list_records()
    docs = [SemanticDocument(r.kind, r.entity_id, r.text) for r in records]
    mapping = {(r.kind, r.entity_id): (r.person_id, r.fingerprint) for r in records}
    index = SqliteProfileIndex(conn, "records-local")
    index.publish(
        docs, [[1.0, 0.0]], SemanticIndexMetadata("test", 2), "records-v1", lambda: docs, mapping, lambda: mapping
    )
    with conn:
        conn.execute("UPDATE facts SET value = 'teacher' WHERE id = 'f'")
    assert index.pending(32) == [("fact", "f")]

    class Provider:
        model_id = "test"
        dimension = 2

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    search = RecordSearch(index, reader, lambda _query: [])
    asyncio.run(search.refresh_pending(Provider))
    assert index.pending(32) == []
    assert search.execute("teacher", [1.0, 0.0], 10)["results"][0]["best_record"]["text"] == "job: teacher"
