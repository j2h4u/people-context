"""Read a bounded Telegram profile frame from one local metadata snapshot."""

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

PATH = "/var/lib/mcp-telegram/database/sync.db"
FIELDS = (
    "user.deleted",
    "user.bot",
    "user.first_name",
    "user.last_name",
    "user.contact",
    "owner.saved_contact_name",
    "owner.saved_contact_phone_access",
    "user.phone",
    "user.usernames",
)


def text(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 500:
        raise ValueError("invalid text")
    return value.strip() or None


def optional(values: dict[str, tuple[Any, Any]], field: str) -> str | None:
    value, kind = values[field]
    if kind not in (None, "null", "text"):
        raise ValueError("invalid field")
    return text(value)


def read_frame(db_path: str | Path) -> dict[str, Any]:
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        pub = conn.execute(
            "SELECT account_id,generation,observation_started_at,observation_completed_at "
            "FROM dialog_directory_publication WHERE singleton=1"
        ).fetchall()
        current = conn.execute("SELECT account_id FROM dialog_directory_state WHERE singleton=1").fetchall()
        if (
            len(pub) != 1
            or len(current) != 1
            or any(type(x) is not int or x <= 0 for x in pub[0])
            or pub[0][2] > pub[0][3]
            or current[0][0] != pub[0][0]
        ):
            raise ValueError("invalid publication")
        owner = pub[0][0]
        # Extract only fields needed for this transfer; never load full profile documents.
        expressions = []
        for field in FIELDS:
            path = '$."' + field + '"'
            expressions.extend(
                [
                    f"json_extract(s.fields_json, '{path}')",
                    f"json_type(s.fields_json, '{path}')",
                    f"json_extract(s.coverage_json, '{path}')",
                    f"json_extract(s.provenance_json, '$.fields.\"{field}\"')",
                ]
            )
        sql = (
            "SELECT d.dialog_id,d.name,d.archived,d.username,d.identity_complete,d.identity_observed_at,"
            + ",".join(expressions)
            + " FROM dialogs d LEFT JOIN entity_profile_semantic_snapshots s ON s.owner_account_id=? "
            "AND s.entity_id=d.dialog_id WHERE d.type='user' AND d.dialog_id>0 "
            "AND d.dialog_id NOT IN (?,?,?) AND NOT EXISTS (SELECT 1 FROM dialog_listing_observations l "
            "WHERE l.account_id=? AND l.dialog_id=d.dialog_id AND l.state='not_returned') "
            "ORDER BY d.dialog_id LIMIT 2001"
        )
        rows = conn.execute(sql, (owner, owner, 777000, 1271266957, owner)).fetchall()
        if len(rows) > 2000:
            raise ValueError("too many profiles")
        profiles = []
        for row in rows:
            ident, name, archived, username, complete, observed = row[:6]
            values = {}
            for i, field in enumerate(FIELDS):
                value, kind, coverage, provenance = row[6 + i * 4 : 10 + i * 4]
                coverage = json.loads(coverage) if coverage else {}
                provenance = json.loads(provenance) if provenance else {}
                valid = (
                    isinstance(coverage, dict)
                    and coverage.get("authoritative") is True
                    and coverage.get("state") == "present"
                    and isinstance(provenance, dict)
                    and provenance.get("source") in ("rpc", "update")
                    and type(provenance.get("order")) is int
                )
                values[field] = (value, kind) if valid else (None, None)
            if values["user.deleted"] == (1, "true") or values["user.bot"] == (1, "true"):
                continue
            if values["user.deleted"][1] not in ("true", "false") or values["user.bot"][1] not in ("true", "false"):
                raise ValueError("missing classification")
            if (
                type(ident) is not int
                or complete != 1
                or archived not in (0, 1)
                or not text(name)
                or type(observed) is not int
                or observed < pub[0][2]
            ):
                raise ValueError("invalid identity")

            saved = None
            if values["user.contact"] == (1, "true") and values["owner.saved_contact_name"][1] == "object":
                obj = json.loads(values["owner.saved_contact_name"][0])
                saved = text(" ".join(filter(None, (text(obj.get("first_name")), text(obj.get("last_name"))))))
            phone = (
                optional(values, "user.phone") if values["owner.saved_contact_phone_access"] != (0, "false") else None
            )
            aliases = []
            value, kind = values["user.usernames"]
            if kind is not None:
                if kind != "array":
                    raise ValueError("invalid aliases")
                items = json.loads(value)
                if len(items) > 32:
                    raise ValueError("too many aliases")
                for item in items:
                    if not isinstance(item, dict) or type(item.get("active")) is not bool:
                        raise ValueError("invalid alias")
                    alias = text(item.get("username"))
                    if item["active"] and alias:
                        aliases.append(alias)
            profiles.append(
                dict(
                    id=ident,
                    name=text(name),
                    archived=bool(archived),
                    username=text(username),
                    phone=phone,
                    first_name=optional(values, "user.first_name"),
                    last_name=optional(values, "user.last_name"),
                    saved_name=saved,
                    alternate_usernames=aliases,
                )
            )
        frame = {"version": 1, "profiles": profiles}
        if len(json.dumps(frame, ensure_ascii=False).encode("utf-8")) + 1 > 2 * 1024 * 1024:
            raise ValueError("frame too large")
        return frame
    finally:
        conn.close()


def main() -> None:
    try:
        if sys.stdout.isatty() or len(sys.argv) != 1:
            raise ValueError("invalid invocation")
        sys.stdout.buffer.write((json.dumps(read_frame(PATH), ensure_ascii=False) + "\n").encode("utf-8"))
    except Exception:
        print("telegram profile source failed", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
