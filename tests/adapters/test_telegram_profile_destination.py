import importlib.util
import json
from pathlib import Path

import pytest

from people_context.adapters.runtime import build_runtime

spec = importlib.util.spec_from_file_location(
    "destination", Path(__file__).parents[2] / "scripts/_telegram_profile_destination.py"
)
destination = importlib.util.module_from_spec(spec)
spec.loader.exec_module(destination)


def frame():
    return {
        "version": 1,
        "profiles": [
            {
                "id": 123,
                "name": "Example Person",
                "archived": False,
                "username": "example",
                "phone": "+123456",
                "first_name": "Example",
                "last_name": "Person",
                "saved_name": "Other Name",
                "alternate_usernames": ["other"],
            }
        ],
    }


def test_import_replay_and_rollback(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    build_runtime(path).close()
    data = frame()
    data["profiles"][0]["archived"] = True
    profiles = destination.parse(json.dumps(data))
    assert destination.run(profiles, False, path)["archived"] == 1
    assert destination.run(profiles, False, path)["new"] == 1
    original = destination.audit_mutation
    monkeypatch.setattr(destination, "audit_mutation", lambda *a, **kw: (_ for _ in ()).throw(ValueError()))
    with pytest.raises(ValueError):
        destination.run(profiles, True, path)
    assert destination.run(profiles, False, path)["new"] == 1
    monkeypatch.setattr(destination, "audit_mutation", original)
    assert destination.run(profiles, True, path)["created"] == 1
    assert destination.run(profiles, True, path)["existing"] == 1
    runtime = build_runtime(path)
    assert runtime.conn.execute("select count(*) from persons").fetchone()[0] == 1
    assert runtime.conn.execute("select count(*) from audit_log").fetchone()[0] == 1
    runtime.close()


def test_invalid_frame_and_conflict(tmp_path):
    path = tmp_path / "test.db"
    runtime = build_runtime(path)
    profiles = destination.parse(json.dumps(frame()))
    for _ in range(2):
        person = destination.parse(json.dumps(frame()))[0][1]
        runtime.repo.save_person(person)
    runtime.conn.commit()
    runtime.close()
    assert destination.run(profiles, True, path)["conflicts"] == 1
    for data in (
        b"{",
        json.dumps({"version": True, "profiles": []}),
        json.dumps({"version": 1, "profiles": [frame()["profiles"][0]] * 2}),
    ):
        with pytest.raises((ValueError, TypeError)):
            destination.parse(data)
    assert destination.run(profiles, False, path)["conflicts"] == 1
