"""Structured contacts validation and persistence."""

import pytest
from pydantic import ValidationError

from people_context.adapters.sqlite.db import open_db
from people_context.adapters.sqlite.forget_store import SqliteForgetStore
from people_context.adapters.sqlite.repository import SqlitePeopleRepository
from people_context.domain.contacts import Contact
from people_context.domain.person import Person


def test_contacts_validate_and_deduplicate() -> None:
    phone = Contact(kind="phone", phone=" +7 (123) 456-78 ")
    assert phone.phone == "+712345678"
    with pytest.raises(ValidationError):
        Contact(kind="email", email="bad")
    with pytest.raises(ValidationError):
        Contact(kind="phone", phone="123", username="x")
    with pytest.raises(ValidationError):
        Contact(kind="account", platform="x")
    with pytest.raises(ValidationError):
        Person(canonical_name="A", contacts=[phone, Contact(kind="phone", phone="+712345678")])
    Person(
        canonical_name="A",
        contacts=[
            Contact(kind="account", platform=" X ", external_id="123"),
            Contact(kind="account", platform="x", username="123"),
        ],
    )


def test_contacts_round_trip_replace_and_forget() -> None:
    conn = open_db(":memory:")
    repo = SqlitePeopleRepository(conn)
    person = Person(
        canonical_name="A",
        contacts=[
            Contact(kind="email", email="a@example.org"),
            Contact(kind="account", platform=" Telegram ", username="A"),
        ],
    )
    repo.save_person(person)
    loaded = repo.get(person.id)
    assert loaded is not None and loaded.contacts == person.contacts
    person.contacts = person.contacts[1:]
    repo.save_person(person)
    loaded = repo.get(person.id)
    assert loaded is not None and loaded.contacts == person.contacts
    SqliteForgetStore(conn).forget_person(person.id)
    assert conn.execute("SELECT count(*) FROM person_contacts").fetchone()[0] == 0


def test_contact_emails_include_legacy_and_structured_without_duplicates() -> None:
    from people_context.domain.person import Alias, AliasKind, contact_emails

    aliases = [Alias(value="A@example.org", kind=AliasKind.HANDLE), Alias(value="nickname")]
    contacts = [
        Contact(kind="email", email="a@example.org"),
        Contact(kind="account", platform="x", username="a", email="b@example.org"),
    ]
    assert contact_emails(aliases, contacts) == ["A@example.org", "b@example.org"]
    assert contact_emails(aliases) == ["A@example.org"]
