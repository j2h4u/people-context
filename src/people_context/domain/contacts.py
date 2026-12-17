"""Structured contact details."""

import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class Contact(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_max_length=500)

    kind: Literal["phone", "email", "account", "channel", "group"]
    platform: str | None = None
    external_id: str | None = None
    username: str | None = None
    display_name: str | None = None
    phone: str | None = None
    email: str | None = None
    role: str | None = None
    label: str | None = None

    @field_validator("platform", "external_id", "username", "display_name", "phone", "email", "role", "label")
    @classmethod
    def nonempty(cls, value: str | None) -> str | None:
        if value == "":
            raise ValueError("contact fields cannot be empty")
        return value

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str | None) -> str | None:
        if value is not None and not value.lstrip("@").strip():
            raise ValueError("username cannot be blank")
        return value

    @field_validator("platform")
    @classmethod
    def normalize_platform(cls, value: str | None) -> str | None:
        return value.casefold() if value else value

    @field_validator("phone")
    @classmethod
    def normalize_phone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = re.sub(r"[\s().-]", "", value)
        if not re.fullmatch(r"\+?[0-9]+", value):
            raise ValueError("invalid phone number")
        return value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("invalid email address")
        return value

    @model_validator(mode="after")
    def validate_kind(self) -> Self:
        if self.kind in ("phone", "email"):
            if not getattr(self, self.kind) or any(
                getattr(self, name) is not None
                for name in (
                    "platform",
                    "external_id",
                    "username",
                    "display_name",
                    "role",
                    "email" if self.kind == "phone" else "phone",
                )
            ):
                raise ValueError("phone and email contacts only allow their identifier and label")
        elif not self.platform or not (self.external_id or self.username):
            raise ValueError("account contacts require platform and external_id or username")
        return self


def contact_key(contact: Contact) -> tuple[str | None, ...]:
    identifier: tuple[str, str | None]
    if contact.external_id:
        identifier = ("external_id", contact.external_id)
    elif contact.username:
        identifier = ("username", contact.username.lstrip("@").casefold())
    elif contact.phone:
        identifier = ("phone", contact.phone)
    else:
        identifier = ("email", contact.email.casefold() if contact.email else None)
    return contact.kind, contact.platform, *identifier, contact.role


class ContactConflictError(ValueError):
    """Two records disagree about the same contact."""


def merge_contacts(current: list[Contact], incoming: list[Contact]) -> list[Contact]:
    """Combine contacts without silently discarding conflicting details."""
    result = [contact.model_copy(deep=True) for contact in current]
    by_key = {contact_key(contact): i for i, contact in enumerate(result)}
    for contact in incoming:
        key = contact_key(contact)
        if key not in by_key:
            by_key[key] = len(result)
            result.append(contact.model_copy(deep=True))
            continue
        existing = result[by_key[key]]
        values = existing.model_dump()
        for field, value in contact.model_dump().items():
            if value is not None and values[field] is not None and value != values[field]:
                raise ContactConflictError("conflicting contact details")
            if values[field] is None:
                values[field] = value
        result[by_key[key]] = Contact.model_validate(values)
    return result
