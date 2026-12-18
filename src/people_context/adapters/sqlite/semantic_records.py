"""Read visible, current source records for semantic indexing and hydration."""

from __future__ import annotations

import re
import sqlite3

from people_context.app.semantic.record_projection import RecordProjection, project_affiliation, project_fact
from people_context.domain.person import is_email_shaped


class SqliteRecordProjectionReader:
    """Use the same projection for rebuilding and validating search hits."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def list_records(self, entity_id: str | None = None) -> list[RecordProjection]:
        conn = self._conn
        source_id = _composite_source(entity_id) if entity_id else None

        def query(sql: str, column: str) -> sqlite3.Cursor:
            if entity_id is None:
                return conn.execute(sql)
            return conn.execute(f"{sql} AND {column} IN (?, ?)", (entity_id, source_id))

        records: list[RecordProjection] = []
        for row in query("SELECT id, summary FROM persons WHERE deleted_at IS NULL AND summary IS NOT NULL", "id"):
            if row[1].strip():
                records.append(RecordProjection("summary", row[0], row[0], row[1], None, None))
        for row in query(
            "SELECT f.id, f.person_id, f.predicate, f.value, f.valid_from, f.valid_to "
            "FROM facts f JOIN persons p ON p.id=f.person_id "
            "WHERE p.deleted_at IS NULL AND f.sensitivity IN ('public', 'personal')",
            "f.id",
        ):
            record = project_fact(*row)
            if not _contact_fact(record.text):
                records.append(record)
        for row in query(
            "SELECT a.id, a.person_id, a.role, o.name, a.valid_from, a.valid_to, "
            "a.valid_from_precision, a.valid_to_precision, o.industry FROM affiliations a "
            "JOIN persons p ON p.id=a.person_id JOIN organizations o ON o.id=a.org_id WHERE p.deleted_at IS NULL",
            "a.id",
        ):
            records.append(
                project_affiliation(
                    row[0],
                    row[1],
                    row[2],
                    ": ".join(x for x in (row[3], row[8]) if x),
                    _bound(row[4], row[6]),
                    _bound(row[5], row[7]),
                )
            )
        for row in query(
            "SELECT e.id, e.person_id, e.degree, e.field_of_study, o.name, e.valid_from, e.valid_to, "
            "e.valid_from_precision, e.valid_to_precision, o.industry FROM education e "
            "JOIN persons p ON p.id=e.person_id JOIN organizations o ON o.id=e.org_id WHERE p.deleted_at IS NULL",
            "e.id",
        ):
            records.append(
                RecordProjection(
                    "education",
                    row[0],
                    row[1],
                    ": ".join(x for x in (row[2], row[3], row[4], row[9]) if x),
                    _bound(row[5], row[7]),
                    _bound(row[6], row[8]),
                )
            )
        for row in query(
            "SELECT m.id, m.person_id, m.role, g.name, m.valid_from, m.valid_to FROM group_memberships m "
            "JOIN persons p ON p.id=m.person_id JOIN identified_groups g ON g.id=m.group_id "
            "WHERE p.deleted_at IS NULL AND m.sensitivity IN ('public','personal') "
            "AND g.sensitivity IN ('public','personal')",
            "m.id",
        ):
            records.append(RecordProjection("membership", row[0], row[1], f"{row[2]}: {row[3]}", row[4], row[5]))
        for row in query(
            "SELECT i.id, ip.person_id, i.summary FROM interactions i "
            "JOIN interaction_participants ip ON ip.interaction_id=i.id JOIN persons p ON p.id=ip.person_id "
            "WHERE p.deleted_at IS NULL AND i.sensitivity IN ('public','personal')",
            "i.id",
        ):
            records.append(RecordProjection("interaction", _composite_id(row[0], row[1]), row[1], row[2], None, None))
        for row in query(
            "SELECT o.id, o.person_id, o.text FROM observations o JOIN persons p ON p.id=o.person_id "
            "WHERE p.deleted_at IS NULL AND o.sensitivity IN ('public','personal')",
            "o.id",
        ):
            records.append(RecordProjection("observation", row[0], row[1], row[2], None, None))
        for row in query(
            "SELECT t.id, t.person_id, t.category, t.value, t.evidence_note FROM traits t "
            "JOIN persons p ON p.id=t.person_id "
            "WHERE p.deleted_at IS NULL AND t.sensitivity IN ('public','personal')",
            "t.id",
        ):
            records.append(
                RecordProjection(
                    "trait", row[0], row[1], ": ".join(x for x in (row[2], row[3], row[4]) if x), None, None
                )
            )
        for row in query(
            "SELECT r.id, r.subject_id, r.object_id, r.type, r.label, r.valid_from, r.valid_to, "
            "rt.inverse, rt.symmetric FROM relationships r "
            "JOIN persons a ON a.id=r.subject_id JOIN persons b ON b.id=r.object_id "
            "LEFT JOIN relationship_types rt ON rt.type=r.type WHERE a.deleted_at IS NULL AND b.deleted_at IS NULL",
            "r.id",
        ):
            endpoints = [(row[1], row[3])]
            if row[1] != row[2]:
                endpoints.append((row[2], row[7] if not row[8] and row[7] else row[3]))
            for person_id, rel_type in endpoints:
                text = ": ".join(x for x in (rel_type, row[4]) if x)
                records.append(
                    RecordProjection("relationship", _composite_id(row[0], person_id), person_id, text, row[5], row[6])
                )
        return sorted(
            (r for r in records if entity_id is None or r.entity_id == entity_id), key=lambda r: (r.kind, r.entity_id)
        )

    def get_record(self, kind: str, entity_id: str) -> tuple[RecordProjection, str] | None:
        for record in self.list_records(entity_id):
            if record.kind == kind and record.entity_id == entity_id:
                row = self._conn.execute(
                    "SELECT canonical_name FROM persons WHERE id = ?", (record.person_id,)
                ).fetchone()
                return record, row[0]
        return None


def _composite_id(source: str, owner: str) -> str:
    return f"{len(source)}:{source}{owner}"


def _composite_source(entity_id: str) -> str | None:
    length, separator, rest = entity_id.partition(":")
    if not separator or not length.isascii() or not length.isdigit():
        return None
    size = int(length)
    return rest[:size] if 0 < size < len(rest) else None


def _bound(value: str | None, precision: str) -> str | None:
    if value is None:
        return None
    return value[: {"year": 4, "month": 7, "day": 10}[precision]]


def _contact_fact(text: str) -> bool:
    predicate, _, value = text.partition(": ")
    value = value.strip()
    if predicate.strip().casefold() in {
        "email",
        "e-mail",
        "phone",
        "telephone",
        "mobile",
        "website",
        "url",
        "contact",
        "address",
        "telegram",
        "whatsapp",
        "signal",
        "skype",
        "instagram",
        "адрес",
        "телеграм",
        "ватсап",
        "birthday",
        "birthdate",
        "date of birth",
        "anniversary",
        "дата рождения",
        "день рождения",
        "годовщина",
        "электронная почта",
        "почта",
        "телефон",
        "мобильный",
        "сайт",
    }:
        return True
    if (
        is_email_shaped(value)
        or re.fullmatch(r"https?://\S+", value, re.IGNORECASE)
        or re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
    ):
        return True
    return bool(re.fullmatch(r"[+\d(). -]+", value) and sum(c.isdigit() for c in value) >= 7)
