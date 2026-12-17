"""Persistence for ordered person contacts."""

import sqlite3

from people_context.domain.contacts import Contact


def save_contacts(conn: sqlite3.Connection, person_id: str, contacts: list[Contact]) -> None:
    conn.execute("DELETE FROM person_contacts WHERE person_id = ?", (person_id,))
    conn.executemany(
        "INSERT INTO person_contacts (person_id, position, kind, platform, external_id, username, "
        "display_name, phone, email, role, label, username_normalized, email_normalized, profile_url) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                person_id,
                position,
                contact.kind,
                contact.platform,
                contact.external_id,
                contact.username,
                contact.display_name,
                contact.phone,
                contact.email,
                contact.role,
                contact.label,
                contact.username.lstrip("@").casefold() if contact.username else None,
                contact.email.casefold() if contact.email else None,
                contact.profile_url,
            )
            for position, contact in enumerate(contacts)
        ],
    )


def load_contacts(conn: sqlite3.Connection, person_id: str) -> list[Contact]:
    rows = conn.execute(
        "SELECT kind, platform, external_id, username, display_name, phone, email, role, label, profile_url "
        "FROM person_contacts WHERE person_id = ? ORDER BY position",
        (person_id,),
    ).fetchall()
    return [Contact(**dict(row)) for row in rows]
