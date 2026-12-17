import importlib.util
import json
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location(
    "telegram_profile_driver", Path(__file__).resolve().parents[2] / "scripts/import_telegram_profiles.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


@pytest.mark.parametrize("payload,code", [(b"", 0), (b'{"version":1,"profiles":[', 0), (b"{}", 1)])
def test_source_failure_never_invokes_destination(payload, code, capsys):
    with (
        patch.object(driver.Path, "read_text", return_value="source"),
        patch.object(driver.subprocess, "run", return_value=CompletedProcess([], code, payload)) as run,
        patch("sys.argv", ["driver", "--apply"]),
    ):
        assert driver.main() == 1
        assert run.call_count == 1
    assert "no import was attempted" in capsys.readouterr().err


def test_destination_output_is_allowlisted(capsys):
    frame = json.dumps({"version": 1, "profiles": []}).encode()
    results = [CompletedProcess([], 0, frame), CompletedProcess([], 0, b"private garbage")]
    with (
        patch.object(driver.Path, "read_text", return_value="source"),
        patch.object(driver.subprocess, "run", side_effect=results) as run,
        patch("sys.argv", ["driver"]),
    ):
        assert driver.main() == 1
        assert run.call_args.args[0][-1] == "--dry-run"
    captured = capsys.readouterr()
    assert "private garbage" not in captured.out + captured.err
