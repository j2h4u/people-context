"""Manage structured contact information on a person."""

import contextlib
from typing import Literal

from people_context.app._mutation import (
    audit_mutation,
    require_active_person,
    snapshot,
    transactional,
    unit_of_work_for,
)
from people_context.domain.contacts import Contact, contact_key, normalize_profile_url, phone_lookup_values
from people_context.ports.audit_log import AuditLog
from people_context.ports.clock import Clock
from people_context.ports.repository import PersonReader, PersonWriter


class ManageContacts:
    def __init__(self, people: PersonReader, writer: PersonWriter, audit: AuditLog, clock: Clock) -> None:
        self._people = people
        self._writer = writer
        self._audit = audit
        self._clock = clock
        self._uow = unit_of_work_for(audit)

    @transactional
    def execute(self, person_id: str, contact: Contact, remove: bool = False) -> list[Contact]:
        person = require_active_person(self._people, person_id)
        before = snapshot(person)
        index = next((i for i, item in enumerate(person.contacts) if contact_key(item) == contact_key(contact)), None)
        if index is not None and remove:
            person.contacts.pop(index)
        elif index is not None:
            existing = person.contacts[index]
            values = existing.model_dump()
            values.update(contact.model_dump(exclude_unset=True))
            person.contacts[index] = Contact.model_validate(values)
        elif not remove:
            person.contacts.append(contact)
        if before["contacts"] == snapshot(person)["contacts"]:
            return person.contacts
        person.updated_at = self._clock.now()
        self._writer.save_person(person)
        audit_mutation(
            self._audit,
            self._clock,
            op="update",
            entity_type="person",
            entity_id=person.id,
            payload={"fields": ["contacts"], "count": len(person.contacts)},
            replay_payload=snapshot(person),
            changed_fields=["contacts", "updated_at"],
            source="agent",
        )
        return person.contacts

    def list(
        self,
        person_id: str | None = None,
        kind: str | None = None,
        platform: str | None = None,
        query: str | None = None,
        field: Literal["external_id", "username", "phone", "email", "profile_url"] | None = None,
        value: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        if (field is None) != (value is None):
            raise ValueError("field and value must be supplied together")
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("value must not be blank")
        if field == "profile_url" and value is not None:
            value = normalize_profile_url(value)
        if query:
            with contextlib.suppress(ValueError):
                query = normalize_profile_url(query)
        if offset < 0:
            raise ValueError("offset must be nonnegative")
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if person_id:
            people = [require_active_person(self._people, person_id)]
        elif field and value:
            people = [person for person, _ in self._people.find_by_contact(value)]
        else:
            people = self._people.list_people()
        result = []
        for person in people:
            contacts = [
                contact
                for contact in person.contacts
                if (not kind or contact.kind == kind)
                and (not platform or (contact.platform or "").casefold() == platform.casefold())
                and (not field or _matches(getattr(contact, field), field, value or ""))
                and (
                    not query
                    or any(
                        query.casefold() in str(value).casefold()
                        for value in contact.model_dump().values()
                        if value is not None
                    )
                )
            ]
            if contacts:
                result.append(
                    {
                        "person_id": person.id,
                        "canonical_name": person.canonical_name,
                        "contacts": [contact.model_dump(mode="json") for contact in contacts],
                    }
                )
        return {"results": result[offset : offset + limit], "truncated": len(result) > offset + limit}


def _matches(stored: str | None, field: str, value: str) -> bool:
    if not stored:
        return False
    if field == "username":
        return stored.lstrip("@").casefold() == value.lstrip("@").casefold()
    if field == "phone":
        return stored in phone_lookup_values(value)
    if field == "email":
        return stored.casefold() == value.casefold()
    return stored == value
