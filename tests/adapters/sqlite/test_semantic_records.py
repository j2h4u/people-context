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
        docs, [[1.0, 0.0]], SemanticIndexMetadata("test", 2), "records-v2", lambda: docs, mapping, lambda: mapping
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
        docs, [[1.0, 0.0]], SemanticIndexMetadata("test", 2), "records-v2", lambda: docs, mapping, lambda: mapping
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


def test_projection_includes_historical_and_future_but_not_sensitive_records() -> None:
    conn = open_db(":memory:")
    with conn:
        conn.execute(
            "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
            "VALUES ('p', 'Private Name', 'private name', '2026', '2026')"
        )
        for record_id, start, end, sensitivity in [
            ("current", None, None, "personal"),
            ("past", "2000-01-01", "2001-01-01", "public"),
            ("future", "2998-01-01", None, "public"),
            ("secret", None, None, "sensitive"),
        ]:
            conn.execute(
                "INSERT INTO facts (id, person_id, predicate, value, recorded_at, sensitivity, provenance_source, "
                "valid_from, valid_to) VALUES (?, 'p', 'role', 'teacher', '2026', ?, 'test', ?, ?)",
                (record_id, sensitivity, start, end),
            )
    reader = SqliteRecordProjectionReader(conn)
    records = reader.list_records()
    assert {r.entity_id for r in records} == {"current", "past", "future"}
    assert reader.get_record("fact", "past") is not None
    assert len(SqliteRecordProjectionReader(conn).list_records()) == 3


def test_remote_profile_invalidation_enqueues_changed_record() -> None:
    conn = open_db(":memory:")
    with conn:
        conn.execute(
            "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
            "VALUES ('p', 'Name', 'name', '2026', '2026')"
        )
        conn.execute(
            "INSERT INTO facts (id, person_id, predicate, value, recorded_at, sensitivity, provenance_source) "
            "VALUES ('f', 'p', 'role', 'teacher', '2026', 'public', 'test')"
        )
    reader = SqliteRecordProjectionReader(conn)
    records = reader.list_records()
    docs = [SemanticDocument(r.kind, r.entity_id, r.text) for r in records]
    mapping = {(r.kind, r.entity_id): (r.person_id, r.fingerprint) for r in records}
    index = SqliteProfileIndex(conn, "records-neuraldeep")
    index.publish(
        docs,
        [[1.0, 0.0]],
        SemanticIndexMetadata("test", 2),
        "records-current-v1",
        lambda: docs,
        mapping,
        lambda: mapping,
    )
    with conn:
        conn.execute("UPDATE facts SET value = 'guide' WHERE id = 'f'")
    assert index.pending(32) == [("fact", "f")]
    assert index.is_dirty()


def test_shared_projection_excludes_contact_facts() -> None:
    conn = open_db(":memory:")
    with conn:
        conn.execute(
            "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
            "VALUES ('p', 'Name', 'name', '2026', '2026')"
        )
        for record_id, predicate, value in [
            ("email", "address", "person@example.com"),
            ("phone", "phone", "+7 777 123 45 67"),
            ("site", "profile", "https://example.com/person"),
            ("telegram", "telegram", "@example"),
            ("whatsapp", "WhatsApp", "private handle"),
            ("address", "address", "123 Example Street"),
            ("birthday", "birthday", "1990-12-31"),
            ("date", "other", "2025-06-15"),
            ("ordinary", "profession", "teacher"),
        ]:
            conn.execute(
                "INSERT INTO facts (id, person_id, predicate, value, recorded_at, sensitivity, provenance_source) "
                "VALUES (?, 'p', ?, ?, '2026', 'personal', 'test')",
                (record_id, predicate, value),
            )
    assert {r.entity_id for r in SqliteRecordProjectionReader(conn).list_records()} == {"ordinary"}


def test_projection_includes_visible_meaningful_record_types() -> None:
    conn = open_db(":memory:")
    with conn:
        conn.execute(
            "INSERT INTO persons (id, canonical_name, canonical_name_normalized, summary, created_at, updated_at) "
            "VALUES ('p', 'Private Name', 'private name', 'Helps teams learn', '2026', '2026')"
        )
        conn.execute(
            "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
            "VALUES ('q', 'Other Name', 'other name', '2026', '2026')"
        )
        conn.execute("INSERT INTO organizations (id, name, industry) VALUES ('org', 'School', 'science')")
        conn.execute(
            "INSERT INTO education (id, person_id, org_id, degree, field_of_study, provenance_source, created_at) "
            "VALUES ('edu', 'p', 'org', 'MSc', 'Physics', 'test', '2026')"
        )
        conn.execute(
            "INSERT INTO identified_groups (id, name, name_normalized, kind, sensitivity, "
            "provenance_source, created_at) "
            "VALUES ('g', 'Research team', 'research team', 'team', 'personal', 'test', '2026')"
        )
        conn.execute(
            "INSERT INTO group_memberships (id, person_id, group_id, role, temporal_basis, "
            "sensitivity, provenance_source, created_at) "
            "VALUES ('m', 'p', 'g', 'mentor', 'current', 'personal', 'test', '2026')"
        )
        conn.execute(
            "INSERT INTO interactions (id, summary, occurred_at, sensitivity, provenance_source) "
            "VALUES ('i', 'Discussed physics', '2026', 'personal', 'test')"
        )
        conn.execute("INSERT INTO interaction_participants VALUES ('i', 'p')")
        conn.execute(
            "INSERT INTO traits (id, person_id, category, value, sensitivity, provenance_source, updated_at) "
            "VALUES ('t', 'p', 'style', 'patient', 'personal', 'test', '2026')"
        )
        conn.execute("UPDATE traits SET evidence_note = 'Explains carefully' WHERE id = 't'")
        conn.execute(
            "INSERT INTO observations (id, person_id, text, observed_at, sensitivity, provenance_source) "
            "VALUES ('o', 'p', 'Likes learning', '2026', 'public', 'test')"
        )
        conn.execute(
            "INSERT INTO observations (id, person_id, text, observed_at, sensitivity, provenance_source) "
            "VALUES ('secret', 'p', 'hidden secret', '2026', 'sensitive', 'test')"
        )
        conn.execute(
            "INSERT INTO relationships (id, subject_id, object_id, type, label, provenance_source, created_at) "
            "VALUES ('r', 'p', 'q', 'colleague', 'mentor', 'test', '2026')"
        )
    records = SqliteRecordProjectionReader(conn).list_records()
    projected = {(r.kind, r.entity_id): r for r in records}
    assert {kind for kind, _ in projected} == {
        "summary",
        "education",
        "membership",
        "interaction",
        "trait",
        "observation",
        "relationship",
    }
    assert "science" in projected[("education", "edu")].text
    assert "Explains carefully" in projected[("trait", "t")].text
    assert projected[("interaction", "1:ip")].text == "Discussed physics"
    assert projected[("relationship", "1:rp")].text == "colleague: mentor"
    assert all("Private Name" not in r.text and "Other Name" not in r.text for r in records)
    assert ("observation", "secret") not in projected
    assert SqliteRecordProjectionReader(conn).get_record("relationship", "1:rp") is not None


def test_composite_identifiers_and_self_relationship() -> None:
    conn = open_db(":memory:")
    with conn:
        conn.execute(
            "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
            "VALUES ('p:x', 'Name', 'name', '2026', '2026')"
        )
        conn.execute(
            "INSERT INTO relationships (id, subject_id, object_id, type, provenance_source, created_at) "
            "VALUES ('r:x', 'p:x', 'p:x', 'colleague', 'test', '2026')"
        )
    reader = SqliteRecordProjectionReader(conn)
    records = reader.list_records()
    assert len(records) == 1
    assert records[0].entity_id == "3:r:xp:x"
    assert reader.get_record("relationship", "3:r:xp:x") is not None
