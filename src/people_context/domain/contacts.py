"""Structured contact details."""

import re
from typing import Literal, Self
from urllib.parse import quote, unquote, unquote_plus, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


def normalize_phone(value: str) -> str:
    value = re.sub(r"[\s().-]", "", value)
    if not re.fullmatch(r"\+?[0-9]+", value):
        raise ValueError("invalid phone number")
    return value


def phone_lookup_values(value: str) -> tuple[str | None, str | None]:
    try:
        digits = normalize_phone(value).lstrip("+")
    except ValueError:
        return None, None
    return digits, "+" + digits


def normalize_profile_url(value: str) -> str:
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c == "\\" for c in value):
        raise ValueError("invalid profile URL")
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
        if (parts.scheme.lower() not in ("http", "https") or not host
                or parts.username is not None or parts.password is not None):
            raise ValueError("invalid profile URL")
        host = host.encode("idna").decode("ascii").lower()
    except (ValueError, UnicodeError) as exc:
        raise ValueError("invalid profile URL") from exc
    scheme = parts.scheme.lower()
    if (re.fullmatch(r"(?:[a-z]{2}\.)?linkedin\.com", host) or host == "www.linkedin.com") and re.fullmatch(
        r"/in/[^/]+/?", parts.path, re.IGNORECASE
    ) and port in (None, 80, 443):
        slug = parts.path.rstrip("/")[4:]
        # Decode each segment separately so an encoded slash stays inside the slug.
        slug = quote(unquote(slug).casefold(), safe="")
        result = urlunsplit(("https", "www.linkedin.com", f"/in/{slug}", "", ""))
        if len(result) > 500:
            raise ValueError("profile URL exceeds 500 characters")
        return result
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc += f":{port}"
    query = "&".join(
        item for item in parts.query.split("&")
        if not (unquote_plus(item.partition("=")[0]).lower().startswith("utm_")
                or unquote_plus(item.partition("=")[0]).lower() in {"fbclid", "gclid", "dclid", "msclkid"})
    )
    result = urlunsplit((scheme, netloc, parts.path, query, parts.fragment))
    if len(result) > 500:
        raise ValueError("profile URL exceeds 500 characters")
    return result


class Contact(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_max_length=500)

    kind: Literal["phone", "email", "account", "channel", "group"]
    platform: str | None = None
    external_id: str | None = None
    username: str | None = None
    profile_url: str | None = None
    display_name: str | None = None
    phone: str | None = None
    email: str | None = None
    role: str | None = None
    label: str | None = None

    @field_validator("profile_url", mode="before")
    @classmethod
    def validate_profile_url(cls, value: str | None) -> str | None:
        return normalize_profile_url(value) if isinstance(value, str) else value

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
        return normalize_phone(value) if value is not None else None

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
                    "profile_url",
                    "display_name",
                    "role",
                    "email" if self.kind == "phone" else "phone",
                )
            ):
                raise ValueError("phone and email contacts only allow their identifier and label")
        elif not self.platform or not (self.external_id or self.username or self.profile_url):
            raise ValueError("account contacts require platform and an identifier")
        return self


def contact_key(contact: Contact) -> tuple[str | None, ...]:
    identifier: tuple[str, str | None]
    if contact.external_id:
        identifier = ("external_id", contact.external_id)
    elif contact.username:
        identifier = ("username", contact.username.lstrip("@").casefold())
    elif contact.profile_url:
        identifier = ("profile_url", contact.profile_url)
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
