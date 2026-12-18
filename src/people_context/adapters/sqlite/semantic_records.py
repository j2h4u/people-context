"""Read visible, current source records for semantic indexing and hydration."""

from __future__ import annotations

import re
import sqlite3
from datetime import date

from people_context.app.semantic.record_projection import RecordProjection, project_affiliation, project_fact
from people_context.domain.person import is_email_shaped
from people_context.domain.tenure import TenurePeriod


class SqliteRecordProjectionReader:
    """Use the same projection for rebuilding and validating search hits."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def list_records(self, entity_id: str | None = None) -> list[RecordProjection]:
        facts = self._conn.execute(
            "SELECT f.id, f.person_id, f.predicate, f.value, f.valid_from, f.valid_to "
            "FROM facts f JOIN persons p ON p.id = f.person_id "
            "WHERE p.deleted_at IS NULL AND f.sensitivity IN ('public', 'personal') "
            "AND (? IS NULL OR f.id = ?) ORDER BY f.id",
            (entity_id, entity_id),
        ).fetchall()
        roles = self._conn.execute(
            "SELECT a.id, a.person_id, a.role, o.name, a.valid_from, a.valid_to, "
            "a.valid_from_precision, a.valid_to_precision FROM affiliations a "
            "JOIN persons p ON p.id = a.person_id JOIN organizations o ON o.id = a.org_id "
            "WHERE p.deleted_at IS NULL AND (? IS NULL OR a.id = ?) ORDER BY a.id",
            (entity_id, entity_id),
        ).fetchall()
        return [project_fact(*row) for row in facts] + [
            project_affiliation(row[0], row[1], row[2], row[3], _bound(row[4], row[6]), _bound(row[5], row[7]))
            for row in roles
        ]

    def get_record(self, kind: str, entity_id: str) -> tuple[RecordProjection, str] | None:
        for record in self.list_records(entity_id):
            if record.kind == kind and record.entity_id == entity_id:
                row = self._conn.execute(
                    "SELECT canonical_name FROM persons WHERE id = ?", (record.person_id,)
                ).fetchone()
                return record, row[0]
        return None


def _bound(value: str | None, precision: str) -> str | None:
    if value is None:
        return None
    return value[: {"year": 4, "month": 7, "day": 10}[precision]]


class SqliteCurrentRecordProjectionReader(SqliteRecordProjectionReader):
    """Exclude past and future records from remote embedding input."""

    def list_records(self, entity_id: str | None = None) -> list[RecordProjection]:
        today = date.today()
        return [
            record for record in super().list_records(entity_id)
            if (record.kind != "fact" or not _contact_fact(record.text))
            and TenurePeriod.from_partial(
                record.valid_from[:10] if record.valid_from else None,
                record.valid_to[:10] if record.valid_to else None,
            ).is_current(today)
        ]


def _contact_fact(text: str) -> bool:
    predicate, _, value = text.partition(": ")
    value = value.strip()
    if predicate.strip().casefold() in {
        "email", "e-mail", "phone", "telephone", "mobile", "website", "url", "contact",
        "address", "telegram", "whatsapp", "signal", "skype", "instagram",
        "адрес", "телеграм", "ватсап",
        "электронная почта", "почта", "телефон", "мобильный", "сайт",
    }:
        return True
    if is_email_shaped(value) or re.fullmatch(r"https?://\S+", value, re.IGNORECASE):
        return True
    return bool(re.fullmatch(r"[+\d(). -]+", value) and sum(c.isdigit() for c in value) >= 7)
