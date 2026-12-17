#!/usr/bin/env python3
"""Transfer Telegram profiles between local containers without storing them on the host."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

MAX_FRAME = 2 * 1024 * 1024
TIMEOUT = 120
COUNTERS = {
    "eligible",
    "archived",
    "with_phone",
    "with_username",
    "existing",
    "new",
    "created",
    "conflicts",
    "retired",
}


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report changes without writing (default)")
    mode.add_argument("--apply", action="store_true", help="create profiles")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    try:
        source = (directory / "_telegram_profile_source.py").read_text(encoding="utf-8")
        destination = (directory / "_telegram_profile_destination.py").read_text(encoding="utf-8")
        result = subprocess.run(
            ["docker", "exec", "-i", "mcp-telegram", "python", "-B", "-c", source],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=TIMEOUT,
            check=False,
        )
        if result.returncode != 0 or len(result.stdout) > MAX_FRAME:
            raise ValueError
        frame = json.loads(result.stdout)
        if (
            not isinstance(frame, dict)
            or set(frame) != {"version", "profiles"}
            or type(frame["version"]) is not int
            or frame["version"] != 1
            or not isinstance(frame["profiles"], list)
        ):
            raise ValueError
    except (OSError, subprocess.SubprocessError, ValueError, RecursionError):
        print("Profile source failed; no import was attempted.", file=sys.stderr)
        return 1

    try:
        result = subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                "mcp-people-context",
                "python",
                "-B",
                "-c",
                destination,
                "--apply" if args.apply else "--dry-run",
            ],
            input=result.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=TIMEOUT,
            check=False,
        )
        if result.returncode != 0 or len(result.stdout) > 4096:
            raise ValueError
        report = json.loads(result.stdout)
        if (
            not isinstance(report, dict)
            or set(report) != COUNTERS
            or any(type(value) is not int or value < 0 for value in report.values())
        ):
            raise ValueError
    except (OSError, subprocess.SubprocessError, ValueError, RecursionError):
        print("Profile destination failed; check the service before retrying.", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Profile import interrupted; check the service before retrying.", file=sys.stderr)
        sys.exit(1)
