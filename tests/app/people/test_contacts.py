from datetime import UTC, datetime

from people_context.app.people.contacts import ManageContacts
from people_context.domain.contacts import Contact
from people_context.domain.person import Person
from tests.app.fakes import FakeAuditLog, FakeClock, FakePeopleRepository


def test_upsert_preserves_omitted_fields_and_is_idempotent() -> None:
    people, audit = FakePeopleRepository(), FakeAuditLog()
    person = Person(canonical_name="Alex")
    people.save_person(person)
    manage = ManageContacts(people, people, audit, FakeClock(datetime(2026, 1, 1, tzinfo=UTC)))
    contact = Contact(kind="account", platform="telegram", external_id="42", username="alex", label="work")
    manage.execute(person.id, contact)
    manage.execute(person.id, Contact(kind="account", platform="telegram", external_id="42", label="new"))
    result = manage.execute(person.id, Contact(kind="account", platform="telegram", external_id="42", label="new"))
    assert result[0].username == "alex"
    assert result[0].label == "new"
    assert len(audit.entries) == 2
    manage.execute(person.id, contact, remove=True)
    assert people.get(person.id).contacts == []
    assert len(audit.entries) == 3


def test_lookup_returns_all_matching_people_in_pages() -> None:
    people, audit = FakePeopleRepository(), FakeAuditLog()
    manage = ManageContacts(people, people, audit, FakeClock(datetime(2026, 1, 1, tzinfo=UTC)))
    for name in ("Alex", "Blair"):
        person = Person(canonical_name=name)
        people.save_person(person)
        manage.execute(person.id, Contact(kind="email", email="shared@example.com"))
    first = manage.list(field="email", value="SHARED@example.com", limit=1)
    second = manage.list(field="email", value="shared@example.com", limit=1, offset=1)
    assert first["truncated"] is True
    assert second["truncated"] is False
    assert first["results"][0]["person_id"] != second["results"][0]["person_id"]


def test_exact_filters_normalize_identifiers_and_reject_blank_values() -> None:
    import pytest

    people, audit = FakePeopleRepository(), FakeAuditLog()
    person = Person(canonical_name="Alex")
    people.save_person(person)
    manage = ManageContacts(people, people, audit, FakeClock(datetime(2026, 1, 1, tzinfo=UTC)))
    manage.execute(person.id, Contact(kind="account", platform="telegram", external_id="AbC", username="@Alex"))
    manage.execute(person.id, Contact(kind="phone", phone="+123456"))
    assert manage.list(field="external_id", value="AbC")["results"]
    assert not manage.list(field="external_id", value="abc")["results"]
    assert manage.list(field="username", value="alex")["results"]
    assert manage.list(field="phone", value="+1 (234) 56")["results"]
    assert manage.list(field="phone", value="123456")["results"]
    assert manage.list(person_id=person.id, field="phone", value="123456")["results"]
    assert not manage.list(person_id=person.id, field="phone", value="++123456")["results"]
    with pytest.raises(ValueError):
        manage.list(field="email", value=" ")
    with pytest.raises(ValueError):
        manage.list(offset=-1)
    assert audit.entries[-1].payload == {"fields": ["contacts"], "count": 2}


def test_username_identity_ignores_at_and_case() -> None:
    import pytest
    from pydantic import ValidationError

    from people_context.domain.contacts import contact_key

    first = Contact(kind="account", platform="telegram", username="@Иван")
    second = Contact(kind="account", platform="telegram", username="иван")
    assert contact_key(first) == contact_key(second)
    with pytest.raises(ValidationError):
        Contact(kind="account", platform="telegram", username="@@")
