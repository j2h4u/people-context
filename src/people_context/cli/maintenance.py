"""Changelog inspection and explicit index maintenance CLI commands."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Sequence

from people_context.adapters.runtime import ApplicationRuntime
from people_context.adapters.sqlite.semantic import (
    SqliteProfileIndex,
    create_sqlite_vector_index,
    rollback_semantic_profiles,
)
from people_context.adapters.sqlite.semantic_records import SqliteRecordProjectionReader
from people_context.app.context import CountEntry, StatsReport, render_stats_json
from people_context.app.records import (
    CliAction,
    DoctorError,
    DoctorFinding,
    McpAction,
    render_doctor_json,
)
from people_context.app.semantic import ReindexSemantic
from people_context.app.sync import WatchChangelogError
from people_context.config import EXPORT_ENV, SENSITIVE_CONTEXT_ENV, process_elevation_enabled
from people_context.ports.changelog import ChangelogEntry
from people_context.ports.semantic import EmbeddingProvider, SemanticDocument, SemanticIndexMetadata
from people_context.ports.stats import STORAGE_FILE

WATCH_DISCLOSURE_WARNING = (
    "Watch prints full replay payloads, which may contain sensitive personal data. "
    "They go to this terminal only; redirecting them anywhere else is your own disclosure decision."
)

DOCTOR_DISCLOSURE_WARNING = (
    "This report juxtaposes stored personal values, including elevated ones, and is outside the "
    "server's disclosure controls. Inspect it before sharing it anywhere."
)

STATS_DISCLOSURE_WARNING = (
    "This report carries counts only, never stored personal values, but how much you record "
    "about whom is itself revealing. Inspect it before sharing it anywhere."
)


def cmd_sync_log(runtime: ApplicationRuntime, args: argparse.Namespace) -> int:
    """Inspect the local replayable changelog."""
    entries = runtime.changelog.list_entries(limit=args.limit, entity_id=args.entity)
    if not entries:
        print("No changelog entries.")
        return 0
    for entry in entries:
        fields = ",".join(entry.changed_fields) if entry.changed_fields else "-"
        print(
            f"{entry.op_kind}  {entry.entity_type}:{entry.entity_id}  device={entry.device_id}  "
            f"hlc={entry.hlc_physical_ms}:{entry.hlc_logical}  fields={fields}"
        )
        if args.payloads:
            payload = json.dumps(entry.payload, ensure_ascii=False, sort_keys=True)
            print(f"  payload={payload}")
    return 0


def cmd_watch(runtime: ApplicationRuntime, args: argparse.Namespace) -> int:
    """Follow the local changelog, printing one JSON object per new entry."""
    try:
        stream = runtime.use_cases.watch_changelog.stream(
            interval_seconds=args.interval,
            from_start=args.from_start,
        )
    except WatchChangelogError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    # The notice and the interrupt acknowledgement go to stderr so that stdout stays a
    # clean stream of JSON lines even when it is redirected to a file or another program.
    print(WATCH_DISCLOSURE_WARNING, file=sys.stderr)
    try:
        for entry in stream:
            # Flushed per line: a tail is read as it happens, and a redirected stdout is
            # block-buffered, which would otherwise hold entries back indefinitely.
            print(_render_entry(entry), flush=True)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    except BrokenPipeError:
        # A reader such as `head` closed the pipe. Point the file descriptor at the null
        # device so the interpreter's final flush cannot raise again during shutdown.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0


def _render_entry(entry: ChangelogEntry) -> str:
    """Render one changelog entry as a canonical single-line JSON object."""
    return json.dumps(entry.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def cmd_doctor(runtime: ApplicationRuntime, args: argparse.Namespace) -> int:
    """Report deterministic data-quality findings without repairing anything."""
    only = _requested_codes(args.only)
    try:
        report = runtime.use_cases.report_doctor_findings.execute(only=only)
    except DoctorError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        # The document is the whole of stdout, so the notice goes to stderr and a redirected
        # report stays byte-identical to the rendered document.
        print(DOCTOR_DISCLOSURE_WARNING, file=sys.stderr)
        print(render_doctor_json(report), end="")
        return 0

    if not report.findings:
        # Nothing was found, so no stored personal value is about to be printed.
        print("No findings.")
        return 0
    # The notice precedes the evidence: a warning that arrives after the values are already on
    # screen cannot inform the decision it exists to inform.
    print(DOCTOR_DISCLOSURE_WARNING)
    print(f"\n{len(report.findings)} finding(s).")
    for finding in report.findings:
        print()
        _print_finding(finding)
    # Findings are a report, not a failure: the exit status says the report completed.
    return 0


def _requested_codes(only: str | None) -> list[str] | None:
    """Split a `--only` value into codes, leaving validation to the use case."""
    if only is None:
        return None
    return [value.strip() for value in only.split(",") if value.strip()]


def _print_finding(finding: DoctorFinding) -> None:
    """Render one finding, including a copyable rendering of each structured action."""
    print(f"[{finding.code}] {finding.message}")
    for person in finding.people:
        marker = " (self)" if person.is_self else ""
        print(f"  person   {person.person_id}  {person.name}{marker}")
    for name in finding.names:
        print(f"  name     {name.person_id}  {name.source}  {name.value!r}")
    for fact in finding.facts:
        period = f"{fact.valid_from or '-'}..{fact.valid_to or '-'}"
        print(f"  fact     {fact.fact_id}  {fact.predicate}={fact.value!r}  [{fact.sensitivity}]  {period}")
    for reference in finding.references:
        print(f"  ref      {reference.entity_type}:{reference.entity_id}")
    for action in finding.actions:
        print(f"  action   {_render_action(action)}")


def _render_action(action: CliAction | McpAction) -> str:
    """Render a structured action as copyable text; the JSON document keeps the structure."""
    if isinstance(action, CliAction):
        return f"cli  {shlex.join(action.argv)}"
    arguments = json.dumps(action.arguments, ensure_ascii=False)
    rendered = f"mcp  {action.tool} {arguments}"
    if not action.requires:
        return rendered
    # Say plainly that this one is a starting point rather than a call ready to run.
    return f"{rendered}  (you supply: {', '.join(action.requires)})"


def cmd_stats(runtime: ApplicationRuntime, args: argparse.Namespace) -> int:
    """Report aggregate-only counts and storage for the resolved database."""
    # The gate booleans describe *this* process's environment and are read here, at the
    # process boundary. Nothing downstream contacts, starts, or probes an MCP server to find
    # out what a server elsewhere would expose.
    report = runtime.use_cases.report_store_stats.execute(
        sensitive_context_enabled=process_elevation_enabled(SENSITIVE_CONTEXT_ENV),
        export_enabled=process_elevation_enabled(EXPORT_ENV),
        database_path=str(runtime.path),
        include_path=args.include_path,
    )

    if args.json:
        # The document is the whole of stdout, so the notice goes to stderr and a redirected
        # report stays byte-identical to the rendered document.
        print(STATS_DISCLOSURE_WARNING, file=sys.stderr)
        print(render_stats_json(report), end="")
        return 0

    print(STATS_DISCLOSURE_WARNING)
    _print_stats(report)
    return 0


def _print_stats(report: StatsReport) -> None:
    """Render the aggregate report as sectioned human text."""
    print()
    if report.database_path is not None:
        print(f"Database: {report.database_path}")
    print(f"Storage:  {_render_storage(report)}")
    print(
        f"People:   {report.people.active} active, "
        f"{report.people.soft_deleted} soft-deleted, {report.people.self_records} self"
    )
    for title, entries in (
        ("Tables", report.tables),
        ("Alias kinds", report.alias_kinds),
        ("Facts by sensitivity", report.fact_sensitivity),
        ("Observations by sensitivity", report.observation_sensitivity),
        ("Relationships by category", report.relationship_categories),
        ("Audit operations", report.audit_operations),
        ("Changelog entries by device", report.changelog_devices),
    ):
        print(f"\n{title}")
        _print_entries(entries)
    print("\nElevated MCP capabilities in this environment")
    print(f"  {'sensitive context':<26}  {_render_gate(report.environment.sensitive_context)}")
    print(f"  {'export':<26}  {_render_gate(report.environment.export)}")


def _print_entries(entries: list[CountEntry]) -> None:
    """Print one distribution, saying so explicitly when it holds nothing."""
    if not entries:
        print("  (none)")
        return
    width = max(len(entry.key) for entry in entries)
    for entry in entries:
        print(f"  {entry.key:<{width}}  {entry.count}")


def _render_storage(report: StatsReport) -> str:
    """Describe the footprint, or say why there is no measurable one."""
    storage = report.storage
    if storage.storage_kind != STORAGE_FILE or storage.database_bytes is None:
        # Never a zero here: an unmeasurable database is not an empty one.
        return f"{storage.storage_kind} (no measurable file)"
    return (
        f"{storage.database_bytes} bytes (main {storage.main_bytes}, wal {storage.wal_bytes}, shm {storage.shm_bytes})"
    )


def _render_gate(enabled: bool) -> str:
    return "enabled" if enabled else "disabled"


def cmd_reindex(runtime: ApplicationRuntime, args: argparse.Namespace) -> int:
    """Rebuild full-text and optionally semantic indexes."""
    if getattr(args, "list_semantic_profiles", False):
        from people_context.adapters.sqlite.semantic import read_semantic_metadata

        legacy = read_semantic_metadata(runtime.conn)
        row = runtime.conn.execute(
            "SELECT model_id, dimension FROM semantic_profiles WHERE profile = 'records-local'"
        ).fetchone()
        records = SemanticIndexMetadata(row[0], row[1]) if row else None
        remote_row = runtime.conn.execute(
            "SELECT model_id, dimension FROM semantic_profiles WHERE profile = 'records-neuraldeep'"
        ).fetchone()
        remote = SemanticIndexMetadata(remote_row[0], remote_row[1]) if remote_row else None
        for name, metadata, location in (
            ("legacy", legacy, "local"),
            ("records-local", records, "local"),
            ("records-neuraldeep", remote, "remote"),
        ):
            identity = f"{metadata.model_id} ({metadata.dimension} dimensions)" if metadata else "not built"
            enabled = os.environ.get("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS") == "1"
            state = (
                "; enabled"
                if name == "records-neuraldeep" and enabled
                else ("; disabled" if name == "records-neuraldeep" else "")
            )
            print(f"{name}: {identity}; {location}{state}")
        return 0
    if getattr(args, "rollback_semantic_profiles", False):
        rollback_semantic_profiles(runtime.conn)
        print("Removed derived semantic profiles and restored the previous schema version.")
        return 0
    repair = getattr(args, "repair_semantic_profile", None)
    profile = getattr(args, "profile", "legacy")
    if repair and (args.semantic or profile != "legacy"):
        print("Error: --repair-semantic-profile cannot be combined with --semantic or --profile.", file=sys.stderr)
        return 2
    if profile == "records-neuraldeep" and not args.semantic:
        print("Error: records-neuraldeep requires --semantic.", file=sys.stderr)
        return 2
    if repair or (args.semantic and profile == "records-neuraldeep"):
        try:
            if os.environ.get("PEOPLE_CONTEXT_ENABLE_NEURALDEEP_RECORDS") != "1":
                print("Remote semantic profile is disabled.", file=sys.stderr)
                return 1
            return _reindex_records(runtime, None, profile="records-neuraldeep")
        except Exception:  # noqa: BLE001 - do not print credentials or remote response data
            print("Remote semantic reindex failed; verify the enable flag, credentials, and service.", file=sys.stderr)
            return 1
    result = runtime.use_cases.reindex_people.execute()
    print(f"Reindexed {result.people} people and {result.names} names.")
    if not args.semantic:
        return 0
    from people_context.adapters.model2vec_embeddings import (
        MODEL_DOWNLOAD_SIZE,
        MODEL_ID,
        MODEL_URL,
        download_embedding_provider,
        semantic_cache_dir,
    )

    print(f"Semantic model: {MODEL_ID}")
    print(f"Pinned artifact: {MODEL_URL}")
    print(f"Download size: {MODEL_DOWNLOAD_SIZE}")
    print(f"Cache directory: {semantic_cache_dir()}")
    try:
        provider = download_embedding_provider()
        if getattr(args, "profile", "legacy") == "records-local":
            return _reindex_records(runtime, provider)
        semantic_result = ReindexSemantic(
            runtime.semantic_documents,
            provider,
            create_sqlite_vector_index(runtime.conn),
        ).execute()
    except Exception as exc:  # noqa: BLE001 - preserve prior index on package, download, or embedding failures
        print(f"Semantic reindex failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Reindexed {semantic_result.entities} semantic entities "
        f"({semantic_result.people} people, {semantic_result.interactions} interactions) "
        f"with {semantic_result.model_id}."
    )
    return 0


def _reindex_records(
    runtime: ApplicationRuntime, provider: EmbeddingProvider | None, *, profile: str = "records-local"
) -> int:
    reader = SqliteRecordProjectionReader(runtime.conn)
    records = reader.list_records()
    documents = [SemanticDocument(record.kind, record.entity_id, record.text) for record in records]
    mapping = {(record.kind, record.entity_id): (record.person_id, record.fingerprint) for record in records}

    def current_documents() -> list[SemanticDocument]:
        return [SemanticDocument(record.kind, record.entity_id, record.text) for record in reader.list_records()]

    def current_records() -> dict[tuple[str, str], tuple[str, str]]:
        return {
            (record.kind, record.entity_id): (record.person_id, record.fingerprint) for record in reader.list_records()
        }

    if sum(len(document.text.encode("utf-8")) for document in documents) > 16 * 1024 * 1024:
        raise ValueError("semantic rebuild exceeds the input size limit")
    dimension = 1024 if profile == "records-neuraldeep" else provider.dimension if provider else 0
    bytes_per_vector = dimension * 4 + 128 if profile == "records-neuraldeep" else dimension * 32
    if len(documents) * bytes_per_vector + 128 * 1024 > 16 * 1024 * 1024:
        print("Semantic rebuild exceeds the vector staging limit.", file=sys.stderr)
        return 1
    index = SqliteProfileIndex(runtime.conn, profile)
    vectors: Sequence[Sequence[float]]
    if profile == "records-neuraldeep":
        from people_context.adapters.neuraldeep_settings import create_records_provider

        remote_provider = create_records_provider()
        vectors = remote_provider.embed_packed([document.text for document in documents])
        metadata = SemanticIndexMetadata(remote_provider.model_id, remote_provider.dimension)
    else:
        if provider is None:
            raise ValueError("local embedding provider is missing")
        local_vectors: list[list[float]] = []
        for start in range(0, len(documents), 64):
            local_vectors.extend(provider.embed([document.text for document in documents[start : start + 64]]))
        vectors = local_vectors
        metadata = SemanticIndexMetadata(provider.model_id, provider.dimension)
    index.publish(
        documents,
        vectors,
        metadata,
        "records-v2",
        current_documents,
        mapping,
        current_records,
    )
    print(f"Reindexed {len(documents)} semantic records with {metadata.model_id}.")
    return 0
