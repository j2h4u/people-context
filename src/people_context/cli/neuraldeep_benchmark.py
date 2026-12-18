"""Isolated benchmark using only the frozen fictional Russian corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import statistics
import tempfile
import time
from contextlib import closing
from pathlib import Path

from people_context.adapters.filesystem.private_file import atomic_write_private_text
from people_context.adapters.neuraldeep_embeddings import NeuralDeepEmbeddingProvider
from people_context.adapters.sqlite.semantic_records import SqliteRecordProjectionReader
from people_context.app.semantic.record_projection import RecordProjection

# Fictional records and query labels are deliberately fixed for reproducible comparisons.
FACTS = (
    ("f1", "p1", "профессия", "экскурсовод по горам"),
    ("f2", "p2", "увлечение", "реставрация мебели"),
    ("f3", "p3", "профессия", "ветеринар"),
    ("f4", "p4", "навык", "перевод с японского"),
    ("f5", "p5", "профессия", "кондитер"),
    ("f6", "p6", "увлечение", "астрономия"),
)
QUERIES = (
    ("кто водит экскурсии в горы", "p1"),
    ("кто чинит старую мебель", "p2"),
    ("врач для животных", "p3"),
    ("переводчик японского языка", "p4"),
    ("кто печёт торты", "p5"),
    ("изучает звёзды", "p6"),
    ("проектирует подводные лодки", None),
    ("играет на скрипке", None),
)
ROLES = (("a1", "p1", "гид", "горный клуб"), ("a2", "p3", "врач", "ветеринарная клиника"))
THRESHOLD = 0.8


def manifest() -> dict[str, object]:
    corpus = json.dumps([FACTS, ROLES, QUERIES], ensure_ascii=False, separators=(",", ":")).encode()
    return {
        "version": 1,
        "sha256": hashlib.sha256(corpus).hexdigest(),
        "model": "openai/e5-large",
        "dimension": 1024,
        "projection": "records-v1",
        "records": len(FACTS) + len(ROLES),
        "queries": len(QUERIES),
        "negative_similarity_threshold": THRESHOLD,
        "comparison": (
            "same corpus, queries, projection and threshold; compare hit@5, MRR, negative matches, "
            "warm p50/p95, cold start, API attempts and errors; no promotion thresholds agreed"
        ),
        "attempt_limit": 27,
        "input_byte_limit": 16777216,
        "probe_request_limit": 1,
        "timings": "end-to-end query after build, new HTTP connection each time; remote model assumed warm",
    }


def _records(directory: str) -> list[RecordProjection]:
    path = Path(directory) / "source.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(
            "CREATE TABLE persons(id TEXT, canonical_name TEXT, deleted_at TEXT); "
            "CREATE TABLE facts(id TEXT, person_id TEXT, predicate TEXT, value TEXT, valid_from TEXT, "
            "valid_to TEXT, sensitivity TEXT); CREATE TABLE organizations(id TEXT, name TEXT); "
            "CREATE TABLE affiliations(id TEXT, person_id TEXT, role TEXT, org_id TEXT, valid_from TEXT, "
            "valid_to TEXT, valid_from_precision TEXT, valid_to_precision TEXT);"
        )
        conn.executemany("INSERT INTO persons VALUES (?, ?, NULL)", [(p, p) for _, p, _, _ in FACTS])
        conn.executemany("INSERT INTO facts VALUES (?, ?, ?, ?, NULL, NULL, 'personal')", FACTS)
        conn.executemany("INSERT INTO organizations VALUES (?, ?)", [(r[0], r[3]) for r in ROLES])
        conn.executemany(
            "INSERT INTO affiliations VALUES (?, ?, ?, ?, NULL, NULL, 'day', 'day')",
            [(r[0], r[1], r[2], r[0]) for r in ROLES],
        )
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        return SqliteRecordProjectionReader(conn).list_records()


def _normalize(vector: list[float]) -> list[float]:
    scale = max(abs(v) for v in vector)
    scaled = [v / scale for v in vector]
    norm = math.hypot(*scaled)
    return [v / norm for v in scaled]


def _run(args: argparse.Namespace) -> int:
    from people_context.adapters.neuraldeep_embeddings import NeuralDeepEmbeddingProvider, NeuralDeepError

    output = Path(args.manifest)
    output.mkdir(mode=0o700)
    atomic_write_private_text(output / "manifest.json", json.dumps(manifest(), ensure_ascii=False, indent=2) + "\n")
    provider = NeuralDeepEmbeddingProvider(
        endpoint="https://api.neuraldeep.ru/v1",
        api_key=os.environ["NEURALDEEP_PRIMARY_KEY"],
        max_total_attempts=1 if args.probe else 27,
        timeout=5.0 if args.probe else 30.0,
    )
    try:
        return _execute(args, provider)
    except (NeuralDeepError, OSError, ValueError):
        print(
            json.dumps(
                {
                    "error": "benchmark_failed",
                    "attempts": provider.attempts,
                    "errors": provider.errors,
                    "input_bytes": provider.input_bytes,
                }
            )
        )
        return 1


def _execute(args: argparse.Namespace, provider: NeuralDeepEmbeddingProvider) -> int:
    started = time.monotonic()
    if args.probe:
        with tempfile.TemporaryDirectory(prefix="pctx-fictional-") as directory:
            provider.embed([_records(directory)[0].text])
        print(
            json.dumps(
                {
                    "probe": "ok",
                    "attempts": provider.attempts,
                    "errors": provider.errors,
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
        )
        return 0
    with tempfile.TemporaryDirectory(prefix="pctx-fictional-") as directory:
        records = _records(directory)
        vectors = provider.embed([record.text for record in records])
        with closing(sqlite3.connect(Path(directory) / "vectors.sqlite")) as db, db:
            db.execute("CREATE TABLE vectors(person TEXT, vector TEXT)")
            db.executemany(
                "INSERT INTO vectors VALUES (?, ?)",
                [(r.person_id, json.dumps(v)) for r, v in zip(records, vectors, strict=True)],
            )
            cold = time.monotonic() - started
            ranks, negative, times = [], 0, []
            for query, expected in QUERIES:
                start = time.monotonic()
                q = provider.embed_query(query)
                results = []
                for person, raw in db.execute("SELECT person, vector FROM vectors"):
                    vector = json.loads(raw)
                    score = sum(a * b for a, b in zip(_normalize(q), _normalize(vector), strict=True))
                    results.append((score, person))
                best = {}
                for score, person in results:
                    best[person] = max(score, best.get(person, -1.0))
                results = sorted(((score, person) for person, score in best.items()), key=lambda x: (-x[0], x[1]))
                times.append(time.monotonic() - start)
                if expected is None:
                    negative += bool(results and results[0][0] >= THRESHOLD)
                else:
                    ranks.append(next((i for i, (_, p) in enumerate(results, 1) if p == expected), 0))
            ordered = sorted(times)
            print(
                json.dumps(
                    {
                        "attempts": provider.attempts,
                        "errors": provider.errors,
                        "input_bytes": provider.input_bytes,
                        "hit_at_5": sum(0 < r <= 5 for r in ranks) / len(ranks),
                        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
                        "negative_matches": negative,
                        "cold_seconds": cold,
                        "warm_p50_seconds": statistics.median(times),
                        "warm_p95_seconds": ordered[math.ceil(0.95 * len(ordered)) - 1],
                    },
                    ensure_ascii=False,
                )
            )
    return 0


def run(args: argparse.Namespace) -> int:
    """Run the benchmark and report safe error codes without input or secrets."""
    from people_context.adapters.neuraldeep_embeddings import NeuralDeepError

    try:
        return _run(args)
    except (NeuralDeepError, OSError, KeyError, ValueError):
        print(json.dumps({"error": "benchmark_failed", "errors": 1}))
        return 1
