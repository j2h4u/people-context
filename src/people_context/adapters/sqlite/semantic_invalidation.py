"""Transactional invalidation of derived semantic vectors."""

from __future__ import annotations

import re
import sqlite3

_TABLE = re.compile(r"semantic_profile_[0-9a-f]{64}\Z")


def _check(table: str) -> None:
    if not _TABLE.fullmatch(table):
        raise ValueError("invalid semantic profile table name")


def install_profile_triggers(conn: sqlite3.Connection, table: str) -> None:
    """Delete affected vectors in the same transaction as source changes."""
    _check(table)
    _install_triggers(conn, table, registered=True)
    _install_v2_triggers(conn, table)


def install_legacy_triggers(conn: sqlite3.Connection) -> None:
    """Protect the existing default index with the same transactional cleanup."""
    _install_triggers(conn, "semantic_vectors", registered=False)


def _install_triggers(conn: sqlite3.Connection, table: str, *, registered: bool) -> None:
    person = "'person:' || " if registered else ""
    interaction = "'interaction:' || " if registered else ""
    fact = "'fact:' || " if registered else ""
    affiliation = "'affiliation:' || " if registered else ""
    sources = {
        "persons": [
            f"entity_id = {person}{{row}}.id",
            f"entity_id IN (SELECT {fact}id FROM facts WHERE person_id = {{row}}.id)",
            f"entity_id IN (SELECT {affiliation}id FROM affiliations WHERE person_id = {{row}}.id)",
        ],
        "aliases": [f"entity_id = {person}{{row}}.person_id"],
        "interactions": [f"entity_id = {interaction}{{row}}.id"],
        "facts": [f"entity_id = {fact}{{row}}.id"],
        "affiliations": [f"entity_id = {affiliation}{{row}}.id"],
        "organizations": [f"entity_id IN (SELECT {affiliation}id FROM affiliations WHERE org_id = {{row}}.id)"],
    }
    if not registered:
        sources = {key: sources[key][:1] for key in ("persons", "aliases", "interactions")}
    pending = {
        "persons": [
            ("fact", "SELECT id FROM facts WHERE person_id = {row}.id"),
            ("affiliation", "SELECT id FROM affiliations WHERE person_id = {row}.id"),
        ],
        "facts": [("fact", "SELECT {row}.id AS id")],
        "affiliations": [("affiliation", "SELECT {row}.id AS id")],
        "organizations": [("affiliation", "SELECT id FROM affiliations WHERE org_id = {row}.id")],
    }
    for source, predicates in sources.items():
        for event, rows in (("INSERT", ("NEW",)), ("UPDATE", ("OLD", "NEW")), ("DELETE", ("OLD",))):
            name = f"{table}_{source}_{event.lower()}"
            where = " OR ".join(p.format(row=row) for row in rows for p in predicates)
            dirty = (
                f"UPDATE semantic_profiles SET dirty = 1 WHERE table_name = '{table}' "
                "AND (projection NOT IN ('records-v1', 'records-current-v1', 'records-v2') OR EXISTS "
                "(SELECT 1 FROM semantic_profile_pending WHERE profile = semantic_profiles.profile)); "
                if registered
                else ""
            )
            enqueue = ""
            if registered:
                for row in rows:
                    for kind, query in pending.get(source, []):
                        ids = query.format(row=row)
                        enqueue += (
                            "INSERT INTO semantic_profile_pending (profile, kind, entity_id) "
                            f"SELECT profile, '{kind}', ids.id FROM semantic_profiles, ({ids}) AS ids "
                            f"WHERE table_name = '{table}' AND projection IN ('records-v1', 'records-current-v1') "
                            "ON CONFLICT DO NOTHING; "
                        )
            conn.execute(
                f"CREATE TRIGGER IF NOT EXISTS {name} BEFORE {event} ON {source} BEGIN "
                f"DELETE FROM {table} WHERE {where}; "
                f"{enqueue}{dirty}END"
            )


def drop_profile_triggers(conn: sqlite3.Connection, table: str) -> None:
    """Remove triggers before dropping a derived profile table."""
    _check(table)
    _drop_triggers(conn, table)


def drop_legacy_triggers(conn: sqlite3.Connection) -> None:
    """Remove the triggers protecting the legacy index."""
    _drop_triggers(conn, "semantic_vectors")


def _drop_triggers(conn: sqlite3.Connection, table: str) -> None:
    for source in ("persons", "aliases", "interactions", "facts", "affiliations", "organizations"):
        for event in ("insert", "update", "delete"):
            conn.execute(f"DROP TRIGGER IF EXISTS {table}_{source}_{event}")
    for source in (
        "persons",
        "facts",
        "affiliations",
        "education",
        "group_memberships",
        "traits",
        "observations",
        "organizations",
        "identified_groups",
        "interactions",
        "interaction_participants",
        "relationships",
        "relationship_types",
    ):
        for event in ("insert", "update", "delete"):
            conn.execute(f"DROP TRIGGER IF EXISTS {table}_v2_{source}_{event}")


def _install_v2_triggers(conn: sqlite3.Connection, table: str) -> None:
    sources = {
        "persons": [
            ("summary", "SELECT {row}.id AS id"),
            *[
                (kind, f"SELECT id FROM {source} WHERE person_id = {{row}}.id")
                for kind, source in (
                    ("fact", "facts"),
                    ("affiliation", "affiliations"),
                    ("education", "education"),
                    ("membership", "group_memberships"),
                    ("trait", "traits"),
                    ("observation", "observations"),
                )
            ],
            (
                "interaction",
                "SELECT length(interaction_id) || ':' || interaction_id || person_id AS id FROM interaction_participants WHERE person_id = {row}.id",  # noqa: E501
            ),
            (
                "relationship",
                "SELECT length(id) || ':' || id || subject_id AS id FROM relationships WHERE subject_id = {row}.id OR object_id = {row}.id UNION SELECT length(id) || ':' || id || object_id AS id FROM relationships WHERE subject_id = {row}.id OR object_id = {row}.id",  # noqa: E501
            ),
        ],
        **{
            source: [(kind, "SELECT {row}.id AS id")]
            for kind, source in (
                ("fact", "facts"),
                ("affiliation", "affiliations"),
                ("education", "education"),
                ("membership", "group_memberships"),
                ("trait", "traits"),
                ("observation", "observations"),
            )
        },
        "organizations": [
            (kind, f"SELECT id FROM {source} WHERE org_id = {{row}}.id")
            for kind, source in (("affiliation", "affiliations"), ("education", "education"))
        ],
        "identified_groups": [("membership", "SELECT id FROM group_memberships WHERE group_id = {row}.id")],
        "interactions": [
            (
                "interaction",
                "SELECT length(interaction_id) || ':' || interaction_id || person_id AS id FROM interaction_participants WHERE interaction_id = {row}.id",  # noqa: E501
            )
        ],
        "interaction_participants": [
            (
                "interaction",
                "SELECT length({row}.interaction_id) || ':' || {row}.interaction_id || {row}.person_id AS id",
            )
        ],
        "relationship_types": [
            (
                "relationship",
                "SELECT length(id) || ':' || id || subject_id AS id FROM relationships WHERE type = {row}.type "
                "UNION SELECT length(id) || ':' || id || object_id AS id FROM relationships WHERE type = {row}.type",
            )
        ],
        "relationships": [
            (
                "relationship",
                "SELECT length({row}.id) || ':' || {row}.id || {row}.subject_id AS id UNION SELECT length({row}.id) || ':' || {row}.id || {row}.object_id AS id",  # noqa: E501
            )
        ],
    }
    for source, projections in sources.items():
        for event, rows in (("INSERT", ("NEW",)), ("UPDATE", ("OLD", "NEW")), ("DELETE", ("OLD",))):
            statements = ""
            for row in rows:
                for kind, query in projections:
                    ids = query.format(row=row)
                    statements += (
                        "INSERT INTO semantic_profile_pending (profile, kind, entity_id) "
                        f"SELECT profile, '{kind}', ids.id FROM semantic_profiles, ({ids}) AS ids "
                        f"WHERE table_name = '{table}' AND projection = 'records-v2' ON CONFLICT DO NOTHING; "
                        f"DELETE FROM {table} WHERE entity_id IN (SELECT '{kind}:' || id FROM ({ids})) "
                        f"AND EXISTS (SELECT 1 FROM semantic_profiles WHERE table_name = '{table}' AND projection = 'records-v2'); "  # noqa: E501
                    )
            statements += (
                f"UPDATE semantic_profiles SET dirty = 1 WHERE table_name = '{table}' "
                "AND projection = 'records-v2' AND EXISTS "
                "(SELECT 1 FROM semantic_profile_pending WHERE profile = semantic_profiles.profile); "
            )
            conn.execute(
                f"CREATE TRIGGER IF NOT EXISTS {table}_v2_{source}_{event.lower()} BEFORE {event} ON {source} BEGIN {statements} END"  # noqa: E501
            )
