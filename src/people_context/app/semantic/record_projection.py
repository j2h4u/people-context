"""Pure, stable search text for stored facts and affiliations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class RecordProjection:
    """Searchable record and its owner at the time of projection."""

    kind: str
    entity_id: str
    person_id: str
    text: str
    valid_from: str | None
    valid_to: str | None

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            [self.kind, self.entity_id, self.person_id, self.text, self.valid_from, self.valid_to],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def project_fact(
    entity_id: str, person_id: str, predicate: str, value: str, valid_from: str | None, valid_to: str | None
) -> RecordProjection:
    """Build text using only stored fact fields."""
    return RecordProjection("fact", entity_id, person_id, f"{predicate}: {value}", valid_from, valid_to)


def project_affiliation(
    entity_id: str, person_id: str, role: str, organization: str, valid_from: str | None, valid_to: str | None
) -> RecordProjection:
    """Build text using the stored role and organization name."""
    return RecordProjection("affiliation", entity_id, person_id, f"{role}: {organization}", valid_from, valid_to)
