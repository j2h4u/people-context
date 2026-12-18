"""sqlite-vec storage, semantic metadata, and eligible-document hydration."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from types import ModuleType

from people_context.adapters.model2vec_embeddings import MODEL_DIMENSION
from people_context.adapters.sqlite.semantic_invalidation import (
    drop_legacy_triggers,
    drop_profile_triggers,
    install_legacy_triggers,
    install_profile_triggers,
)
from people_context.adapters.sqlite.unit_of_work import SqliteUnitOfWork
from people_context.ports.semantic import (
    SemanticDocument,
    SemanticEntity,
    SemanticIndexMetadata,
    VectorSearchHit,
)

SEMANTIC_MODEL_ID_KEY = "semantic_embedding_model_id"
SEMANTIC_DIMENSION_KEY = "semantic_embedding_dimension"
_VECTOR_TABLE = "semantic_vectors"


class SqliteVecNotAvailableError(RuntimeError):
    """Raised when sqlite-vec is unavailable or cannot be loaded."""


class SqliteProfileIndex:
    """A separately published, derived vector index for one embedding profile."""

    def __init__(self, conn: sqlite3.Connection, profile: str) -> None:
        self._conn = conn
        self._profile = profile
        self._table = "semantic_profile_" + hashlib.sha256(profile.encode()).hexdigest()
        self._serialize = _load_sqlite_vec(conn).serialize_float32

    def get_metadata(self) -> SemanticIndexMetadata | None:
        row = self._conn.execute(
            "SELECT model_id, dimension FROM semantic_profiles WHERE profile = ?", (self._profile,)
        ).fetchone()
        return None if row is None else SemanticIndexMetadata(model_id=row[0], dimension=row[1])

    def search(
        self, kind: str, vector: list[float], limit: int, person_ids: Sequence[str] | None = None
    ) -> list[VectorSearchHit]:
        """Rank vectors belonging to the selected people, or all vectors when omitted."""
        metadata = self.get_metadata()
        if metadata is None:
            raise SqliteVecNotAvailableError("semantic profile is missing")
        self._validate(vector, metadata.dimension)
        if person_ids is not None:
            if not person_ids:
                return []
            rows = self._conn.execute(
                f"SELECT entity_id, distance FROM {self._table} "
                "WHERE embedding MATCH ? AND kind = ? AND entity_id IN ("
                "SELECT kind || ':' || entity_id FROM semantic_profile_records "
                "WHERE profile = ? AND kind = ? AND person_id IN (SELECT value FROM json_each(?))"
                ") AND k = ? ORDER BY distance",
                (self._serialize(vector), kind, self._profile, kind, json.dumps(list(person_ids)), limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT entity_id, distance FROM {self._table} "
                "WHERE embedding MATCH ? AND kind = ? AND k = ? ORDER BY distance",
                (self._serialize(vector), kind, limit),
            ).fetchall()
        return [VectorSearchHit(entity_id=row[0][len(kind) + 1 :], distance=float(row[1])) for row in rows]

    def publish(
        self,
        documents: list[SemanticDocument],
        vectors: Sequence[Sequence[float]],
        metadata: SemanticIndexMetadata,
        projection: str,
        current_documents: Callable[[], list[SemanticDocument]],
        records: dict[tuple[str, str], tuple[str, str]] | None = None,
        current_records: Callable[[], dict[tuple[str, str], tuple[str, str]]] | None = None,
    ) -> None:
        """Publish only if the source projection is unchanged under the write lock."""
        if self._conn.in_transaction:
            raise RuntimeError("profile publication requires an independent transaction")
        if len(documents) != len(vectors) or metadata.dimension <= 0:
            raise ValueError("invalid profile vectors")
        if records is not None and set(records) != {(doc.kind, doc.entity_id) for doc in documents}:
            raise ValueError("profile records do not match documents")
        for vector in vectors:
            self._validate(vector, metadata.dimension)
        with SqliteUnitOfWork(self._conn, immediate=True):
            if current_documents() != documents:
                raise ValueError("semantic source changed during rebuild")
            if records is not None and (current_records is None or current_records() != records):
                raise ValueError("semantic source changed during rebuild")
            previous = self.get_metadata()
            if previous is not None and previous.dimension != metadata.dimension:
                drop_profile_triggers(self._conn, self._table)
                self._conn.execute(f"DROP TABLE {self._table}")
            self._conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {self._table} USING vec0("
                f"entity_id TEXT PRIMARY KEY, kind TEXT PARTITION KEY, "
                f"embedding FLOAT[{metadata.dimension}] DISTANCE_METRIC=cosine)"
            )
            install_profile_triggers(self._conn, self._table)
            self._conn.execute(f"DELETE FROM {self._table}")
            self._conn.executemany(
                f"INSERT INTO {self._table} (entity_id, kind, embedding) VALUES (?, ?, ?)",
                ((f"{doc.kind}:{doc.entity_id}", doc.kind, self._serialize(vec))
                 for doc, vec in zip(documents, vectors, strict=True)),
            )
            self._conn.execute(
                "INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection, dirty) "
                "VALUES (?, ?, ?, ?, ?, 0) "
                "ON CONFLICT(profile) DO UPDATE SET model_id=excluded.model_id, "
                "dimension=excluded.dimension, projection=excluded.projection, dirty=0",
                (self._profile, self._table, metadata.model_id, metadata.dimension, projection),
            )
            self._conn.execute("DELETE FROM semantic_profile_records WHERE profile = ?", (self._profile,))
            self._conn.execute("DELETE FROM semantic_profile_pending WHERE profile = ?", (self._profile,))
            self._conn.executemany(
                "INSERT INTO semantic_profile_records VALUES (?, ?, ?, ?, ?)",
                [(self._profile, kind, entity_id, person_id, fingerprint)
                 for (kind, entity_id), (person_id, fingerprint) in (records or {}).items()],
            )

    def lookup(self, kind: str, entity_id: str) -> tuple[str, str] | None:
        row = self._conn.execute(
            "SELECT person_id, fingerprint FROM semantic_profile_records "
            "WHERE profile = ? AND kind = ? AND entity_id = ?",
            (self._profile, kind, entity_id),
        ).fetchone()
        return None if row is None else (row[0], row[1])

    def is_dirty(self) -> bool:
        row = self._conn.execute("SELECT dirty FROM semantic_profiles WHERE profile = ?", (self._profile,)).fetchone()
        return row is None or bool(row[0])

    def pending(self, limit: int) -> list[tuple[str, str]]:
        rows = self._conn.execute(
            "SELECT kind, entity_id FROM semantic_profile_pending WHERE profile = ? ORDER BY kind, entity_id LIMIT ?",
            (self._profile, limit),
        ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def repair(
        self, kind: str, entity_id: str, vector: list[float] | None, person_id: str | None,
        fingerprint: str | None, current_record: Callable[[], tuple[str, str] | None],
        expected_metadata: SemanticIndexMetadata, expected_projection: str,
    ) -> None:
        if self._conn.in_transaction:
            raise RuntimeError("profile repair requires an independent transaction")
        metadata = self.get_metadata()
        if metadata is None:
            raise ValueError("semantic profile is missing")
        expected = None if person_id is None or fingerprint is None else (person_id, fingerprint)
        if expected is not None:
            if vector is None:
                raise ValueError("semantic vector is missing")
            self._validate(vector, metadata.dimension)
        with SqliteUnitOfWork(self._conn, immediate=True):
            row = self._conn.execute(
                "SELECT model_id, dimension, projection FROM semantic_profiles WHERE profile = ?", (self._profile,)
            ).fetchone()
            pending = self._conn.execute(
                "SELECT 1 FROM semantic_profile_pending WHERE profile = ? AND kind = ? AND entity_id = ?",
                (self._profile, kind, entity_id),
            ).fetchone()
            if (row is None or (row[0], row[1], row[2]) !=
                    (expected_metadata.model_id, expected_metadata.dimension, expected_projection) or pending is None):
                raise ValueError("semantic profile changed during repair")
            if current_record() != expected:
                raise ValueError("semantic source changed during repair")
            vector_id = f"{kind}:{entity_id}"
            self._conn.execute(f"DELETE FROM {self._table} WHERE entity_id = ?", (vector_id,))
            self._conn.execute(
                "DELETE FROM semantic_profile_records WHERE profile = ? AND kind = ? AND entity_id = ?",
                (self._profile, kind, entity_id),
            )
            if expected is not None and vector is not None:
                self._conn.execute(f"INSERT INTO {self._table} VALUES (?, ?, ?)",
                                   (vector_id, kind, self._serialize(vector)))
                self._conn.execute("INSERT INTO semantic_profile_records VALUES (?, ?, ?, ?, ?)",
                                   (self._profile, kind, entity_id, *expected))
            self._conn.execute("DELETE FROM semantic_profile_pending WHERE profile = ? AND kind = ? AND entity_id = ?",
                               (self._profile, kind, entity_id))
            self._conn.execute(
                "UPDATE semantic_profiles SET dirty = EXISTS(SELECT 1 FROM semantic_profile_pending WHERE profile = ?) "
                "WHERE profile = ?", (self._profile, self._profile),
            )

    @staticmethod
    def _validate(vector: Sequence[float], dimension: int) -> None:
        if len(vector) != dimension or not all(math.isfinite(value) for value in vector) or not any(vector):
            raise ValueError("invalid semantic vector")


def rollback_semantic_profiles(conn: sqlite3.Connection) -> None:
    """Remove derived profile tables and restore the recorded predecessor schema version."""
    if conn.in_transaction:
        raise RuntimeError("profile rollback requires an independent transaction")
    with SqliteUnitOfWork(conn, immediate=True):
        if conn.execute("PRAGMA user_version").fetchone()[0] != 18:
            raise ValueError("later migrations prevent semantic profile rollback")
        previous = conn.execute("SELECT previous_version FROM semantic_profile_schema").fetchone()[0]
        rows = conn.execute("SELECT profile, table_name FROM semantic_profiles").fetchall()
        drop_legacy_triggers(conn)
        for profile, table in rows:
            if profile == "legacy" and table == "semantic_vectors":
                continue
            expected = "semantic_profile_" + hashlib.sha256(profile.encode()).hexdigest()
            if table != expected:
                raise ValueError("invalid semantic profile table name")
            drop_profile_triggers(conn, table)
            conn.execute(f"DROP TABLE {table}")
        conn.execute("DROP TABLE semantic_profile_pending")
        conn.execute("DROP TABLE semantic_profile_records")
        conn.execute("DROP TABLE semantic_profiles")
        conn.execute("DROP TABLE semantic_profile_schema")
        conn.execute(f"PRAGMA user_version = {int(previous)}")


class SqliteVectorIndex:
    """Store entity embeddings in a same-file vec0 table using cosine distance."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        serialize: Callable[[list[float]], bytes],
        *,
        create: bool = True,
    ) -> None:
        self._conn = conn
        self._serialize = serialize
        if create:
            self._ensure_table()
        elif not self._table_exists():
            raise SqliteVecNotAvailableError("semantic vector index is missing")

    def upsert(self, kind: str, entity_id: str, vector: list[float]) -> None:
        self._validate_vector(vector)
        with SqliteUnitOfWork(self._conn):
            self._conn.execute(f"DELETE FROM {_VECTOR_TABLE} WHERE entity_id = ?", (entity_id,))
            self._conn.execute(
                f"INSERT INTO {_VECTOR_TABLE} (entity_id, kind, embedding) VALUES (?, ?, ?)",
                (entity_id, kind, self._serialize(vector)),
            )

    def delete(self, entity_id: str) -> None:
        with SqliteUnitOfWork(self._conn):
            self._conn.execute(f"DELETE FROM {_VECTOR_TABLE} WHERE entity_id = ?", (entity_id,))

    def search(self, kind: str, vector: list[float], limit: int) -> list[VectorSearchHit]:
        self._validate_vector(vector)
        rows = self._conn.execute(
            f"""SELECT entity_id, distance FROM {_VECTOR_TABLE}
                WHERE embedding MATCH ? AND kind = ? AND k = ?
                ORDER BY distance""",
            (self._serialize(vector), kind, limit),
        ).fetchall()
        return [
            VectorSearchHit(entity_id=row["entity_id"], distance=float(row["distance"]))
            for row in rows
            if row["distance"] is not None
        ]

    def get_metadata(self) -> SemanticIndexMetadata | None:
        values = _read_preferences(self._conn, [SEMANTIC_MODEL_ID_KEY, SEMANTIC_DIMENSION_KEY])
        model_id = values.get(SEMANTIC_MODEL_ID_KEY)
        dimension = values.get(SEMANTIC_DIMENSION_KEY)
        if not isinstance(model_id, str) or not isinstance(dimension, int):
            return None
        return SemanticIndexMetadata(model_id=model_id, dimension=dimension)

    def replace_all(
        self,
        documents: list[SemanticDocument],
        vectors: list[list[float]],
        metadata: SemanticIndexMetadata,
    ) -> None:
        if len(documents) != len(vectors):
            raise ValueError("documents and vectors must have the same length")
        if metadata.dimension != MODEL_DIMENSION:
            raise ValueError(f"semantic index dimension must be {MODEL_DIMENSION}")
        for vector in vectors:
            self._validate_vector(vector)
        now = datetime.now(UTC).isoformat()
        with SqliteUnitOfWork(self._conn):
            self._conn.execute(f"DELETE FROM {_VECTOR_TABLE}")
            self._conn.executemany(
                f"INSERT INTO {_VECTOR_TABLE} (entity_id, kind, embedding) VALUES (?, ?, ?)",
                [
                    (document.entity_id, document.kind, self._serialize(vector))
                    for document, vector in zip(documents, vectors, strict=True)
                ],
            )
            self._write_preference(SEMANTIC_MODEL_ID_KEY, metadata.model_id, now)
            self._write_preference(SEMANTIC_DIMENSION_KEY, metadata.dimension, now)
            self._conn.execute(
                "INSERT INTO semantic_profiles (profile, table_name, model_id, dimension, projection) "
                "VALUES ('legacy', 'semantic_vectors', ?, ?, 'legacy-v1') "
                "ON CONFLICT(profile) DO UPDATE SET model_id=excluded.model_id, dimension=excluded.dimension",
                (metadata.model_id, metadata.dimension),
            )

    def replace_if_current(
        self,
        documents: list[SemanticDocument],
        vectors: list[list[float]],
        metadata: SemanticIndexMetadata,
        current_documents: Callable[[], list[SemanticDocument]],
    ) -> None:
        if self._conn.in_transaction:
            raise RuntimeError("semantic publication requires an independent transaction")
        with SqliteUnitOfWork(self._conn, immediate=True):
            if current_documents() != documents:
                raise ValueError("semantic source changed during rebuild")
            self.replace_all(documents, vectors, metadata)

    def _ensure_table(self) -> None:
        self._conn.execute(
            f"""CREATE VIRTUAL TABLE IF NOT EXISTS {_VECTOR_TABLE} USING vec0(
                entity_id TEXT PRIMARY KEY,
                kind TEXT PARTITION KEY,
                embedding FLOAT[{MODEL_DIMENSION}] DISTANCE_METRIC=cosine
            )"""
        )
        install_legacy_triggers(self._conn)

    def _table_exists(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (_VECTOR_TABLE,),
        ).fetchone()
        return row is not None

    def _validate_vector(self, vector: list[float]) -> None:
        if len(vector) != MODEL_DIMENSION:
            raise ValueError(f"semantic vector must contain {MODEL_DIMENSION} values")
        if not all(math.isfinite(value) for value in vector) or not any(vector):
            raise ValueError("invalid semantic vector")

    def _write_preference(self, key: str, value: str | int, updated_at: str) -> None:
        self._conn.execute(
            """INSERT INTO user_preferences (key, value_json, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at""",
            (key, json.dumps(value), updated_at),
        )


class SqliteSemanticDocumentReader:
    """Build deterministic person and eligible-interaction documents from SQLite."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def list_documents(self) -> list[SemanticDocument]:
        return [*self._person_documents(), *self._interaction_documents()]

    def _person_documents(self) -> list[SemanticDocument]:
        rows = self._conn.execute(
            "SELECT id, canonical_name, summary FROM persons WHERE deleted_at IS NULL ORDER BY id"
        ).fetchall()
        documents: list[SemanticDocument] = []
        for row in rows:
            aliases = self._conn.execute(
                "SELECT value FROM aliases WHERE person_id = ? ORDER BY id",
                (row["id"],),
            ).fetchall()
            parts = [row["canonical_name"], *(alias["value"] for alias in aliases)]
            if row["summary"]:
                parts.append(row["summary"])
            documents.append(SemanticDocument(kind="person", entity_id=row["id"], text="\n".join(parts)))
        return documents

    def _interaction_documents(self) -> list[SemanticDocument]:
        rows = self._conn.execute(
            """SELECT id, summary FROM interactions
               WHERE sensitivity IN ('public', 'personal') ORDER BY id"""
        ).fetchall()
        return [SemanticDocument(kind="interaction", entity_id=row["id"], text=row["summary"]) for row in rows]


class SqliteSemanticEntityReader:
    """Hydrate only active people and public/personal interactions."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def get_semantic_entity(self, kind: str, entity_id: str) -> SemanticEntity | None:
        if kind == "person":
            row = self._conn.execute(
                """SELECT id, canonical_name, summary FROM persons
                   WHERE id = ? AND deleted_at IS NULL""",
                (entity_id,),
            ).fetchone()
            if row is None:
                return None
            return SemanticEntity(
                kind="person",
                entity_id=row["id"],
                title=row["canonical_name"],
                summary=row["summary"] or "",
            )
        if kind == "interaction":
            row = self._conn.execute(
                """SELECT id, summary FROM interactions
                   WHERE id = ? AND sensitivity IN ('public', 'personal')""",
                (entity_id,),
            ).fetchone()
            if row is None:
                return None
            return SemanticEntity(
                kind="interaction",
                entity_id=row["id"],
                title="Interaction",
                summary=row["summary"],
            )
        return None


class SqliteSemanticMetadataReader:
    """Read semantic model metadata without loading optional packages or creating tables."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def get_metadata(self) -> SemanticIndexMetadata | None:
        return read_semantic_metadata(self._conn)


def create_sqlite_vector_index(conn: sqlite3.Connection) -> SqliteVectorIndex:
    """Load sqlite-vec into an existing connection and immediately disable extension loading."""
    sqlite_vec = _load_sqlite_vec(conn)
    return SqliteVectorIndex(conn, sqlite_vec.serialize_float32)


def open_sqlite_vector_index(conn: sqlite3.Connection) -> SqliteVectorIndex:
    """Open an existing vec0 table for search without creating missing index state."""
    sqlite_vec = _load_sqlite_vec(conn)
    return SqliteVectorIndex(conn, sqlite_vec.serialize_float32, create=False)


def read_semantic_metadata(conn: sqlite3.Connection) -> SemanticIndexMetadata | None:
    """Read semantic metadata without importing optional semantic packages."""
    values = _read_preferences(conn, [SEMANTIC_MODEL_ID_KEY, SEMANTIC_DIMENSION_KEY])
    model_id = values.get(SEMANTIC_MODEL_ID_KEY)
    dimension = values.get(SEMANTIC_DIMENSION_KEY)
    if not isinstance(model_id, str) or not isinstance(dimension, int):
        return None
    return SemanticIndexMetadata(model_id=model_id, dimension=dimension)


def _read_preferences(conn: sqlite3.Connection, keys: list[str]) -> dict[str, object]:
    placeholders = ", ".join("?" for _ in keys)
    rows = conn.execute(
        f"SELECT key, value_json FROM user_preferences WHERE key IN ({placeholders})",
        keys,
    ).fetchall()
    return {row["key"]: json.loads(row["value_json"]) for row in rows}


def _load_sqlite_vec(conn: sqlite3.Connection) -> ModuleType:
    try:
        import sqlite_vec
    except ImportError as exc:
        raise SqliteVecNotAvailableError("install the semantic optional dependencies") from exc
    if not hasattr(conn, "enable_load_extension"):
        # Some Python builds (e.g. the python.org macOS installer) compile sqlite3 without it.
        raise SqliteVecNotAvailableError("this Python's sqlite3 cannot load extensions; use a uv-managed Python")
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
    except Exception as exc:
        raise SqliteVecNotAvailableError("sqlite-vec could not be loaded") from exc
    finally:
        conn.enable_load_extension(False)
    return sqlite_vec
