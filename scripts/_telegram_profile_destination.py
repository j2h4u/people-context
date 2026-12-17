"""Receive a bounded Telegram profile frame and import accounts exactly once."""

import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

from people_context.adapters.runtime import build_runtime
from people_context.adapters.sqlite.db import inspect_schema, latest_schema_version
from people_context.adapters.sqlite.unit_of_work import SqliteUnitOfWork
from people_context.app._mutation import audit_mutation, snapshot
from people_context.domain.contacts import Contact
from people_context.domain.person import Alias, AliasKind, Person, check_alias_kind, check_person_name
from people_context.domain.shared import normalize_name

DB = Path("/data/people.db")
LIMIT = 2 * 1024 * 1024
KEYS = {"id", "name", "archived", "username", "phone", "first_name", "last_name", "saved_name", "alternate_usernames"}


def parse(data: bytes | str) -> list[tuple[dict[str, Any], Person]]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError()
            result[key] = value
        return result

    frame = json.loads(data, object_pairs_hook=pairs)
    if (
        type(frame) is not dict
        or set(frame) != {"version", "profiles"}
        or type(frame["version"]) is not int
        or frame["version"] != 1
        or type(frame["profiles"]) is not list
    ):
        raise ValueError()
    if len(frame["profiles"]) > 2000:
        raise ValueError()
    result = []
    ids = set()
    for row in frame["profiles"]:
        if (
            type(row) is not dict
            or set(row) != KEYS
            or type(row["id"]) is not int
            or not 0 < row["id"] <= 2**63 - 1
            or row["id"] in ids
            or type(row["archived"]) is not bool
        ):
            raise ValueError()
        ids.add(row["id"])
        for field in ("name", "username", "phone", "first_name", "last_name", "saved_name"):
            value = row[field]
            if (value is None and field == "name") or (
                value is not None and (type(value) is not str or not value.strip() or len(value) > 500)
            ):
                raise ValueError()
        alternatives = row["alternate_usernames"]
        if (
            type(alternatives) is not list
            or len(alternatives) > 32
            or any(
                type(v) is not str or not v.strip() or len(v) > 499 or not v.lstrip("@").strip() for v in alternatives
            )
        ):
            raise ValueError()
        name = row["name"]
        if name != name.strip():
            raise ValueError()
        check_person_name(name)
        contact = Contact(
            kind="account",
            platform="telegram",
            external_id=str(row["id"]),
            display_name=name,
            username=row["username"],
            phone=row["phone"],
        )
        aliases = []
        seen = {normalize_name(name)}
        public = " ".join(v.strip() for v in (row["first_name"], row["last_name"]) if v)
        for value in (row["saved_name"], public):
            if value:
                check_person_name(value)
                check_alias_kind(value, AliasKind.OTHER)
                key = normalize_name(value)
                if key not in seen:
                    aliases.append(Alias(value=value, kind=AliasKind.OTHER))
                    seen.add(key)
        for value in alternatives:
            value = "@" + value.lstrip("@")
            key = normalize_name(value)
            if key not in seen:
                aliases.append(Alias(value=value, kind=AliasKind.HANDLE))
                seen.add(key)
        person = Person(
            canonical_name=name,
            given_name=row["first_name"],
            family_name=row["last_name"],
            contacts=[contact],
            aliases=aliases,
        )
        result.append((row, person))
    return result


def status(conn: sqlite3.Connection, external_id: str) -> str:
    rows = conn.execute(
        "SELECT DISTINCT p.id, p.deleted_at FROM person_contacts c JOIN persons p ON p.id=c.person_id "
        "WHERE c.kind='account' AND c.platform='telegram' AND c.external_id=?",
        (external_id,),
    ).fetchall()
    active = sum(row[1] is None for row in rows)
    return "conflicts" if active > 1 else "existing" if active == 1 else "retired" if rows else "new"


def run(profiles: list[tuple[dict[str, Any], Person]], apply: bool, path: Path = DB) -> dict[str, int]:
    schema = inspect_schema(path)
    if schema is None or not schema.is_people_context or schema.version != latest_schema_version():
        raise ValueError()
    report = dict.fromkeys(
        ("eligible", "archived", "with_phone", "with_username", "existing", "new", "created", "conflicts", "retired"), 0
    )
    if apply:
        with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as check:
            if (
                not check.execute("SELECT 1 FROM devices WHERE retired_at IS NULL LIMIT 1").fetchone()
                or not check.execute("SELECT 1 FROM dataset_identity LIMIT 1").fetchone()
            ):
                raise ValueError()
    runtime = build_runtime(path) if apply else None
    conn = runtime.conn if runtime else sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    try:
        if not apply:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")
        for row, person in profiles:
            if row["archived"]:
                report["archived"] += 1
            report["eligible"] += 1
            report["with_phone"] += row["phone"] is not None
            report["with_username"] += row["username"] is not None
            if runtime:
                with SqliteUnitOfWork(conn, immediate=True):
                    state = status(conn, str(row["id"]))
                    if state == "new":
                        runtime.repo.save_person(person)
                        audit_mutation(
                            runtime.audit,
                            runtime.clock,
                            op="create",
                            entity_type="person",
                            entity_id=person.id,
                            payload={
                                "canonical_name": person.canonical_name,
                                "created": True,
                                "alias_count": len(person.aliases),
                            },
                            replay_payload=snapshot(person),
                            changed_fields=[],
                            source="telegram-profile-import",
                        )
                        report["created"] += 1
            else:
                state = status(conn, str(row["id"]))
            report[state] += 1
    finally:
        conn.close()
    return report


def main() -> None:
    os.umask(0o077)
    if len(sys.argv) != 2 or sys.argv[1] not in ("--dry-run", "--apply") or sys.stdin.isatty():
        raise ValueError()
    data = sys.stdin.buffer.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError()
    print(json.dumps(run(parse(data), sys.argv[1] == "--apply")))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("telegram profile import failed", file=sys.stderr)
        sys.exit(1)
