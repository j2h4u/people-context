"""Search indexed records and revalidate source visibility before ranking."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from datetime import date
from typing import Any

from people_context.adapters.sqlite.semantic import SqliteProfileIndex
from people_context.adapters.sqlite.semantic_records import SqliteRecordProjectionReader
from people_context.adapters.sqlite.unit_of_work import SqliteUnitOfWork
from people_context.domain.tenure import span_end
from people_context.ports.semantic import EmbeddingProvider, SemanticIndexMetadata


class RecordSearch:
    def __init__(
        self,
        index: SqliteProfileIndex,
        records: SqliteRecordProjectionReader,
        profile: str = "records-local",
        projection: str = "records-v2",
    ) -> None:
        self._index = index
        self._records = records
        self._profile = profile
        self._projection = projection

    def _name_matches(self, query: str) -> tuple[set[str], set[str]]:
        query_words = re.findall(r"\w+", query.casefold())
        names = self._records.connection.execute(
            "SELECT id, canonical_name, preferred_name, given_name, family_name FROM persons WHERE deleted_at IS NULL"
        ).fetchall()
        aliases = self._records.connection.execute(
            "SELECT a.person_id, a.value FROM aliases a JOIN persons p ON p.id = a.person_id WHERE p.deleted_at IS NULL"
        ).fetchall()
        candidates: list[tuple[int, str, tuple[str, ...]]] = []
        for row in names:
            for value in row[1:]:
                if value:
                    parts = tuple(re.findall(r"\w+", value.casefold()))
                    candidates.extend((len(span), row[0], span) for span in (parts, *((part,) for part in parts)))
        for owner, value in aliases:
            parts = tuple(re.findall(r"\w+", value.casefold()))
            candidates.extend((len(span), owner, span) for span in (parts, *((part,) for part in parts)))
        matches: dict[tuple[int, int], set[str]] = {}
        for length, owner, span in candidates:
            if not length:
                continue
            for i in range(len(query_words) - length + 1):
                if tuple(query_words[i : i + length]) == span:
                    matches.setdefault((i, length), set()).add(owner)
        owners: set[str] = set()
        words: set[str] = set()
        occupied: set[int] = set()
        for (start, length), people in sorted(matches.items(), key=lambda item: (-item[0][1], item[0][0])):
            positions = set(range(start, start + length))
            if positions & occupied:
                continue
            occupied.update(positions)
            owners.update(people)
            words.update(query_words[start : start + length])
        return owners, words

    def remote_query(self, query: str) -> str:
        """Remove recognized person-name words before a remote embedding call."""
        rows = self._records.connection.execute(
            "SELECT canonical_name, preferred_name, given_name, family_name FROM persons WHERE deleted_at IS NULL"
        )
        words = {word for row in rows for value in row if value for word in re.findall(r"\w+", value.casefold())}
        aliases = self._records.connection.execute(
            "SELECT a.value FROM aliases a JOIN persons p ON p.id = a.person_id WHERE p.deleted_at IS NULL"
        )
        for row in aliases:
            words.update(re.findall(r"\w+", row[0].casefold()))
        return re.sub(r"\w+", lambda match: "" if match.group().casefold() in words else match.group(), query).strip()

    async def refresh_pending(self, provider_factory: Callable[[], EmbeddingProvider]) -> None:
        """Refresh at most 32 invalidated records before a search; leave races pending."""
        metadata = self._index.get_metadata()
        if metadata is None:
            return
        pending = self._index.pending(32)
        current = [(kind, entity_id, self._records.get_record(kind, entity_id)) for kind, entity_id in pending]
        texts = [entry[2][0].text for entry in current if entry[2] is not None]
        vectors = iter(await asyncio.to_thread(lambda: provider_factory().embed(texts)) if texts else [])
        for kind, entity_id, hydrated in current:
            record = hydrated[0] if hydrated else None
            vector = next(vectors) if record else None

            def current_identity(record_kind: str = kind, record_id: str = entity_id) -> tuple[str, str] | None:
                fresh = self._records.get_record(record_kind, record_id)
                return (fresh[0].person_id, fresh[0].fingerprint) if fresh else None

            try:
                self._index.repair(
                    kind,
                    entity_id,
                    vector,
                    record.person_id if record else None,
                    record.fingerprint if record else None,
                    current_identity,
                    metadata,
                    self._projection,
                )
            except ValueError:
                continue

    def execute(
        self, query: str, vector: list[float], limit: int, expected: SemanticIndexMetadata | None = None
    ) -> dict[str, Any]:
        with SqliteUnitOfWork(self._records.connection):
            row = self._records.connection.execute(
                "SELECT projection FROM semantic_profiles WHERE profile = ?", (self._profile,)
            ).fetchone()
            if (
                (expected is not None and self._index.get_metadata() != expected)
                or row is None
                or row[0] != self._projection
            ):
                return {"status": "not_available", "reason_code": "profile_changed"}
            return self._execute_snapshot(query, vector, limit)

    def _execute_snapshot(self, query: str, vector: list[float], limit: int) -> dict[str, Any]:
        budget = min(10 * limit, 1000)
        kinds = (
            "summary",
            "fact",
            "affiliation",
            "education",
            "membership",
            "interaction",
            "relationship",
            "trait",
            "observation",
        )
        matched_names, _ = self._name_matches(query)
        selected_hits = (
            [
                (kind, hit)
                for kind in kinds
                for hit in self._index.search(kind, vector, budget, person_ids=sorted(matched_names))
            ]
            if matched_names
            else []
        )
        global_hits = [(kind, hit) for kind in kinds for hit in self._index.search(kind, vector, budget)]
        selected_hits.sort(key=lambda pair: (pair[1].distance, pair[0], pair[1].entity_id))
        global_hits.sort(key=lambda pair: (pair[1].distance, pair[0], pair[1].entity_id))
        hits = selected_hits[:budget] + global_hits[:budget]
        incomplete = self._index.is_dirty() or len(selected_hits) >= budget or len(global_hits) >= budget
        if self._profile == "records-neuraldeep":
            conn = self._records.connection
            records = self._records.list_records()
            current_projection = {
                (record.kind, record.entity_id, record.person_id, record.fingerprint) for record in records
            }
            published = {
                tuple(row)
                for row in conn.execute(
                    "SELECT kind, entity_id, person_id, fingerprint FROM semantic_profile_records WHERE profile = ?",
                    (self._profile,),
                )
            }
            incomplete = incomplete or current_projection != published
        grouped: dict[str, dict[str, Any]] = {}
        for kind, hit in hits:
            current = self._records.get_record(kind, hit.entity_id)
            stored = self._index.lookup(kind, hit.entity_id)
            if current is None or stored is None:
                incomplete = True
                continue
            record, name = current
            if stored != (record.person_id, record.fingerprint):
                incomplete = True
                continue
            score = 1.0 - hit.distance
            if record.person_id not in grouped:
                grouped[record.person_id] = {
                    "person_id": record.person_id,
                    "name": name,
                    "score": score,
                    "best_record": {
                        "kind": kind,
                        "id": record.entity_id,
                        "text": record.text,
                        "period": {"valid_from": record.valid_from, "valid_to": record.valid_to},
                        "historical": bool(record.valid_to and span_end(record.valid_to[:10])[0] < date.today()),
                    },
                    "_name_match": record.person_id in matched_names,
                }
        results = list(grouped.values())
        results.sort(
            key=lambda item: (-int(item["_name_match"]), -item["score"], item["name"].casefold(), item["person_id"])
        )
        for item in results:
            del item["_name_match"]
        return {
            "status": "ok",
            "profile": self._profile,
            "remote": self._profile == "records-neuraldeep",
            "incomplete": incomplete,
            "candidates": True,
            "results": results[:limit],
        }
