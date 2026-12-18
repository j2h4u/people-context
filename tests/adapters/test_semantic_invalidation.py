from __future__ import annotations

import pytest

from people_context.adapters.sqlite.db import open_db
from people_context.adapters.sqlite.semantic import _load_sqlite_vec
from people_context.adapters.sqlite.semantic_invalidation import drop_profile_triggers, install_profile_triggers


def test_invalidation_is_transactional_and_removes_dependent_vectors() -> None:
    conn = open_db(":memory:")
    try:
        vec = _load_sqlite_vec(conn)
    except RuntimeError:
        pytest.skip("sqlite-vec not installed")
    tables = ["semantic_profile_" + char * 64 for char in "ab"]
    for table in tables:
        conn.execute(
            f"CREATE VIRTUAL TABLE {table} USING vec0(entity_id TEXT PRIMARY KEY, "
            "kind TEXT PARTITION KEY, embedding FLOAT[3])"
        )
        conn.execute(
            "INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection) "
            "VALUES (?, ?, 'm', 3, 'p')",
            (table, table),
        )
        install_profile_triggers(conn, table)
    conn.execute(
        "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
        "VALUES ('p', 'name', 'name', 'now', 'now')"
    )
    conn.execute("INSERT INTO organizations (id, name) VALUES ('o', 'org')")
    conn.execute(
        "INSERT INTO affiliations (id, person_id, org_id, role, provenance_source, created_at) "
        "VALUES ('a', 'p', 'o', 'role', 'source', 'now')"
    )
    for table in tables:
        conn.execute(
            f"INSERT INTO {table} VALUES (?, ?, ?)", ("affiliation:a", "affiliation", vec.serialize_float32([1, 2, 3]))
        )
    conn.execute("UPDATE semantic_profiles SET dirty = 0")
    conn.commit()
    conn.execute("UPDATE organizations SET name = 'new' WHERE id = 'o'")
    assert all(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0 for table in tables)
    assert conn.execute("SELECT sum(dirty) FROM semantic_profiles").fetchone()[0] == 2
    conn.rollback()
    assert all(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1 for table in tables)
    assert conn.execute("SELECT sum(dirty) FROM semantic_profiles").fetchone()[0] == 0
    for table in tables:
        drop_profile_triggers(conn, table)
        conn.execute(f"DROP TABLE {table}")
    conn.execute("UPDATE organizations SET name = 'again' WHERE id = 'o'")


def test_legacy_vectors_are_removed_after_reopen_and_writes_fail_without_vec(tmp_path, monkeypatch) -> None:
    import sqlite3

    from people_context.adapters.sqlite import semantic

    path = tmp_path / "people.db"
    conn = open_db(path)
    try:
        vec = _load_sqlite_vec(conn)
    except RuntimeError:
        pytest.skip("sqlite-vec not installed")
    conn.execute(
        "CREATE VIRTUAL TABLE semantic_vectors USING vec0(entity_id TEXT PRIMARY KEY, "
        "kind TEXT PARTITION KEY, embedding FLOAT[3])"
    )
    conn.execute(
        "INSERT INTO interactions (id, summary, occurred_at, sensitivity, provenance_source) "
        "VALUES ('i', 'private content', 'now', 'personal', 'source')"
    )
    conn.execute(
        "INSERT INTO semantic_vectors VALUES (?, ?, ?)", ("i", "interaction", vec.serialize_float32([1, 2, 3]))
    )
    conn.commit()
    conn.close()
    conn = open_db(path)
    conn.close()
    raw = sqlite3.connect(path)
    with pytest.raises(sqlite3.OperationalError):
        raw.execute("UPDATE interactions SET sensitivity='secret' WHERE id='i'")
    raw.close()
    conn = open_db(path)
    conn.execute("UPDATE interactions SET sensitivity='secret' WHERE id='i'")
    assert conn.execute("SELECT count(*) FROM semantic_vectors").fetchone()[0] == 0
    conn.close()
    monkeypatch.setattr(semantic, "_load_sqlite_vec", lambda _: (_ for _ in ()).throw(RuntimeError("missing")))
    with pytest.raises(RuntimeError, match="missing"):
        open_db(path)


def test_fact_visibility_and_person_forget_remove_profile_vectors() -> None:
    conn = open_db(":memory:")
    try:
        vec = _load_sqlite_vec(conn)
    except RuntimeError:
        pytest.skip("sqlite-vec not installed")
    table = "semantic_profile_" + "c" * 64
    conn.execute(
        f"CREATE VIRTUAL TABLE {table} USING vec0(entity_id TEXT PRIMARY KEY, "
        "kind TEXT PARTITION KEY, embedding FLOAT[3])"
    )
    conn.execute(
        "INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection) "
        "VALUES ('c', ?, 'm', 3, 'p')",
        (table,),
    )
    install_profile_triggers(conn, table)
    conn.execute(
        "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
        "VALUES ('p', 'name', 'name', 'now', 'now')"
    )
    conn.execute(
        "INSERT INTO facts (id, person_id, predicate, value, recorded_at, provenance_source) "
        "VALUES ('f', 'p', 'key', 'value', 'now', 'source')"
    )
    vector = vec.serialize_float32([1, 2, 3])
    conn.execute(f"INSERT INTO {table} VALUES ('fact:f', 'fact', ?)", (vector,))
    conn.execute("UPDATE facts SET sensitivity='secret' WHERE id='f'")
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    conn.execute(f"INSERT INTO {table} VALUES ('fact:f', 'fact', ?)", (vector,))
    conn.execute("DELETE FROM persons WHERE id='p'")
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_pending_records_are_deduplicated_and_transactional() -> None:
    conn = open_db(":memory:")
    try:
        _load_sqlite_vec(conn)
    except RuntimeError:
        pytest.skip("sqlite-vec not installed")
    table = "semantic_profile_" + "d" * 64
    conn.execute(
        f"CREATE VIRTUAL TABLE {table} USING vec0(entity_id TEXT PRIMARY KEY, "
        "kind TEXT PARTITION KEY, embedding FLOAT[3])"
    )
    conn.execute(
        "INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection) "
        "VALUES ('records', ?, 'm', 3, 'records-v1')",
        (table,),
    )
    install_profile_triggers(conn, table)
    conn.execute(
        "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
        "VALUES ('p', 'name', 'name', 'now', 'now')"
    )
    conn.execute("INSERT INTO organizations (id, name) VALUES ('o', 'org')")
    conn.execute(
        "INSERT INTO facts (id, person_id, predicate, value, recorded_at, provenance_source) "
        "VALUES ('f', 'p', 'key', 'value', 'now', 'source')"
    )
    conn.execute(
        "INSERT INTO affiliations (id, person_id, org_id, role, provenance_source, created_at) "
        "VALUES ('a', 'p', 'o', 'role', 'source', 'now')"
    )
    conn.commit()
    conn.execute("DELETE FROM semantic_profile_pending")
    conn.commit()
    conn.execute("UPDATE organizations SET name='new' WHERE id='o'")
    conn.execute("UPDATE persons SET summary='changed' WHERE id='p'")
    conn.execute("UPDATE facts SET value='changed' WHERE id='f'")
    assert {tuple(row) for row in conn.execute("SELECT profile, kind, entity_id FROM semantic_profile_pending")} == {
        ("records", "fact", "f"),
        ("records", "affiliation", "a"),
    }
    conn.rollback()
    assert conn.execute("SELECT count(*) FROM semantic_profile_pending").fetchone()[0] == 0


def test_legacy_unrelated_fact_id_does_not_delete_person_vector() -> None:
    from people_context.adapters.sqlite.semantic_invalidation import install_legacy_triggers

    conn = open_db(":memory:")
    try:
        vec = _load_sqlite_vec(conn)
    except RuntimeError:
        pytest.skip("sqlite-vec not installed")
    conn.execute(
        "CREATE VIRTUAL TABLE semantic_vectors USING vec0(entity_id TEXT PRIMARY KEY, "
        "kind TEXT PARTITION KEY, embedding FLOAT[3])"
    )
    install_legacy_triggers(conn)
    conn.execute(
        "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
        "VALUES ('p', 'name', 'name', 'now', 'now')"
    )
    conn.execute("INSERT INTO semantic_vectors VALUES (?, ?, ?)", ("same", "person", vec.serialize_float32([1, 2, 3])))
    conn.execute(
        "INSERT INTO facts (id, person_id, predicate, value, recorded_at, provenance_source) "
        "VALUES ('same', 'p', 'key', 'value', 'now', 'source')"
    )
    assert conn.execute("SELECT count(*) FROM semantic_vectors").fetchone()[0] == 1


def test_unrelated_changes_leave_record_profile_clean() -> None:
    conn = open_db(":memory:")
    try:
        _load_sqlite_vec(conn)
    except RuntimeError:
        pytest.skip("sqlite-vec not installed")
    table = "semantic_profile_" + "e" * 64
    conn.execute(
        f"CREATE VIRTUAL TABLE {table} USING vec0(entity_id TEXT PRIMARY KEY, "
        "kind TEXT PARTITION KEY, embedding FLOAT[3])"
    )
    conn.execute(
        "INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection) "
        "VALUES ('records', ?, 'm', 3, 'records-v1')",
        (table,),
    )
    install_profile_triggers(conn, table)
    conn.execute(
        "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
        "VALUES ('p', 'name', 'name', 'now', 'now')"
    )
    conn.execute(
        "INSERT INTO interactions (id, summary, occurred_at, provenance_source) VALUES ('i', 'text', 'now', 'source')"
    )
    conn.execute(
        "INSERT INTO aliases (id, person_id, value, value_normalized, kind) "
        "VALUES ('a', 'p', 'alias', 'alias', 'other')"
    )
    assert conn.execute("SELECT dirty FROM semantic_profiles WHERE profile='records'").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM semantic_profile_pending").fetchone()[0] == 0


def test_v2_summary_is_queued_and_removed() -> None:
    conn = open_db(":memory:")
    vec = _load_sqlite_vec(conn)
    table = "semantic_profile_" + "f" * 64
    conn.execute(
        f"CREATE VIRTUAL TABLE {table} USING vec0(entity_id TEXT PRIMARY KEY, "
        "kind TEXT PARTITION KEY, embedding FLOAT[3])"
    )
    conn.execute(
        "INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection) "
        "VALUES ('v2', ?, 'm', 3, 'records-v2')",
        (table,),
    )
    install_profile_triggers(conn, table)
    conn.execute(
        "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
        "VALUES ('p', 'n', 'n', 'x', 'x')"
    )
    conn.execute(f"INSERT INTO {table} VALUES ('summary:p', 'summary', ?)", (vec.serialize_float32([1, 2, 3]),))
    conn.execute("DELETE FROM semantic_profile_pending")
    conn.execute("UPDATE persons SET summary='new' WHERE id='p'")
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    assert tuple(conn.execute("SELECT kind, entity_id FROM semantic_profile_pending").fetchone()) == ("summary", "p")


def test_v2_dependent_organization_and_participant_changes() -> None:
    conn = open_db(":memory:")
    vec = _load_sqlite_vec(conn)
    table = "semantic_profile_" + "9" * 64
    conn.execute(
        f"CREATE VIRTUAL TABLE {table} USING vec0(entity_id TEXT PRIMARY KEY, "
        "kind TEXT PARTITION KEY, embedding FLOAT[3])"
    )
    conn.execute(
        "INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection) "
        "VALUES ('v2', ?, 'm', 3, 'records-v2')",
        (table,),
    )
    install_profile_triggers(conn, table)
    conn.execute(
        "INSERT INTO persons (id, canonical_name, canonical_name_normalized, created_at, updated_at) "
        "VALUES ('p', 'n', 'n', 'x', 'x')"
    )
    conn.execute("INSERT INTO organizations (id, name) VALUES ('o', 'org')")
    conn.execute(
        "INSERT INTO education (id, person_id, org_id, provenance_source, created_at) VALUES ('e', 'p', 'o', 's', 'x')"
    )
    conn.execute("INSERT INTO interactions (id, summary, occurred_at, provenance_source) VALUES ('i', 's', 'x', 's')")
    conn.execute("INSERT INTO interaction_participants VALUES ('i', 'p')")
    vector = vec.serialize_float32([1, 2, 3])
    conn.execute(f"INSERT INTO {table} VALUES ('education:e', 'education', ?)", (vector,))
    conn.execute(f"INSERT INTO {table} VALUES ('interaction:1:ip', 'interaction', ?)", (vector,))
    conn.execute("DELETE FROM semantic_profile_pending")
    conn.commit()
    conn.execute("UPDATE organizations SET name = 'new' WHERE id = 'o'")
    conn.execute("DELETE FROM interaction_participants WHERE interaction_id='i' AND person_id='p'")
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    assert {tuple(row) for row in conn.execute("SELECT kind, entity_id FROM semantic_profile_pending")} == {
        ("education", "e"),
        ("interaction", "1:ip"),
    }
    conn.rollback()
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 2


def test_v2_trigger_lifecycle_removes_every_trigger() -> None:
    from people_context.adapters.sqlite.semantic_invalidation import drop_profile_triggers

    conn = open_db(":memory:")
    _load_sqlite_vec(conn)
    table = "semantic_profile_" + "8" * 64
    conn.execute(
        f"CREATE VIRTUAL TABLE {table} USING vec0(entity_id TEXT PRIMARY KEY, "
        "kind TEXT PARTITION KEY, embedding FLOAT[3])"
    )
    install_profile_triggers(conn, table)
    install_profile_triggers(conn, table)
    assert (
        conn.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='trigger' AND name LIKE ?", (table + "%",)
        ).fetchone()[0]
        > 0
    )
    drop_profile_triggers(conn, table)
    assert (
        conn.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='trigger' AND name LIKE ?", (table + "%",)
        ).fetchone()[0]
        == 0
    )
