import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "telegram_profile_source", Path(__file__).parents[2] / "scripts/_telegram_profile_source.py"
)
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)


def test_frame_filters_and_scoped_fields(tmp_path):
    path = tmp_path / "db"
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE dialog_directory_publication(singleton,account_id,generation,
        observation_started_at,observation_completed_at);
    INSERT INTO dialog_directory_publication VALUES(1,99,1,1,2);
    CREATE TABLE dialog_directory_state(singleton,account_id);
    INSERT INTO dialog_directory_state VALUES(1,99);
    CREATE TABLE dialogs(dialog_id,name,archived,username,identity_complete,identity_observed_at,type);
    CREATE TABLE dialog_listing_observations(account_id,dialog_id,state);
    CREATE TABLE entity_profile_semantic_snapshots(owner_account_id,entity_id,
        fields_json,coverage_json,provenance_json);
    """)
    fields = {
        "user.deleted": False,
        "user.bot": False,
        "user.first_name": "First",
        "user.contact": True,
        "owner.saved_contact_name": {"first_name": " Saved ", "last_name": "Name"},
        "user.phone": "123",
        "user.usernames": [{"username": "yes", "active": True}, {"username": "no", "active": False}],
    }
    coverage = {key: {"state": "present", "authoritative": True} for key in fields}
    provenance = {"fields": {key: {"source": "rpc", "order": 1} for key in fields}}
    for ident in (1, 2, 3, 99, 777000):
        con.execute("INSERT INTO dialogs VALUES(?, 'Display', 1, 'canonical', 1, 2, 'user')", (ident,))
        con.execute(
            "INSERT INTO entity_profile_semantic_snapshots VALUES(99,?,?,?,?)",
            (ident, json.dumps(fields), json.dumps(coverage), json.dumps(provenance)),
        )
    con.execute("INSERT INTO dialogs VALUES(4, NULL, 0, NULL, 0, NULL, 'user')")
    deleted = {"user.deleted": True}
    con.execute(
        "INSERT INTO entity_profile_semantic_snapshots VALUES(99,4,?,?,?)",
        (json.dumps(deleted), json.dumps(coverage), json.dumps(provenance)),
    )
    con.execute("INSERT INTO dialog_listing_observations VALUES(99,2,'not_returned')")
    fields["owner.saved_contact_phone_access"] = False
    coverage["owner.saved_contact_phone_access"] = {"state": "present", "authoritative": True}
    provenance["fields"]["owner.saved_contact_phone_access"] = {"source": "update", "order": 2}
    con.execute(
        "UPDATE entity_profile_semantic_snapshots SET fields_json=?,coverage_json=?,provenance_json=? "
        "WHERE entity_id=3",
        (json.dumps(fields), json.dumps(coverage), json.dumps(provenance)),
    )
    con.commit()
    frame = source.read_frame(path)
    assert [p["id"] for p in frame["profiles"]] == [1, 3]
    assert frame["profiles"][0]["phone"] == "123"
    assert frame["profiles"][1]["phone"] is None
    assert frame["profiles"][0]["saved_name"] == "Saved Name"
    assert frame["profiles"][0]["alternate_usernames"] == ["yes"]
    con.execute("UPDATE dialog_directory_state SET account_id=100")
    con.commit()
    with pytest.raises(ValueError):
        source.read_frame(path)
    con.close()
