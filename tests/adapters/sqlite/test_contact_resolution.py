from pathlib import Path

from people_context.adapters.runtime import build_runtime
from people_context.domain.contacts import Contact
from people_context.domain.person import Person


def test_contact_resolution_and_ambiguity(tmp_path: Path) -> None:
    runtime = build_runtime(tmp_path / "contacts.db")
    try:
        alice = Person(
            canonical_name="Alice",
            contacts=[
                Contact(kind="account", platform="telegram", external_id="123456", username="@Alice"),
                Contact(kind="phone", phone="+7 (123) 456-78"),
                Contact(kind="email", email="Alice@example.com"),
            ],
        )
        blair = Person(canonical_name="Blair", contacts=[Contact(kind="email", email="alice@example.com")])
        runtime.repo.save_person(alice)
        runtime.repo.save_person(blair)
        for query, detail in (
            ("123456", "external_id"),
            ("alice", "username"),
            ("@ALICE", "username"),
            ("+7 123 456-78", "phone"),
        ):
            result = runtime.use_cases.resolve_person.execute(query)
            assert result.candidates[0].person_id == alice.id
            assert result.candidates[0].match_detail == f"contact:{detail}"
        result = runtime.use_cases.resolve_person.execute("ALICE@EXAMPLE.COM")
        assert {candidate.person_id for candidate in result.candidates} == {alice.id, blair.id}
        assert result.ambiguous
        assert all(candidate.match_detail == "contact:email" for candidate in result.candidates)
    finally:
        runtime.close()


def test_unicode_username_uses_indexed_lookup(tmp_path: Path) -> None:
    runtime = build_runtime(tmp_path / "unicode.db")
    try:
        person = Person(
            canonical_name="Contact",
            contacts=[
                Contact(kind="account", platform="telegram", username="@Иван"),
            ],
        )
        runtime.repo.save_person(person)
        assert runtime.use_cases.resolve_person.execute("@иван").candidates[0].person_id == person.id
        plan = runtime.repo._conn.execute(
            "EXPLAIN QUERY PLAN SELECT person_id FROM person_contacts "
            "WHERE external_id = ? OR phone IN (?, ?) OR username_normalized = ? "
            "OR email_normalized = ? OR profile_url = ?",
            ("x", "x", "x", "x", "x", "x"),
        ).fetchall()
        description = " ".join(row[3] for row in plan)
        for index in ("external_lookup", "phone", "username_lookup", "email_lookup", "profile_url"):
            assert f"idx_person_contacts_{index}" in description
    finally:
        runtime.close()


def test_profile_url_resolution(tmp_path: Path) -> None:
    runtime = build_runtime(tmp_path / "profile.db")
    try:
        person = Person(canonical_name="Alice", contacts=[
            Contact(kind="account", platform="example", profile_url="https://example.com/alice")
        ])
        runtime.repo.save_person(person)
        assert runtime.repo.get(person.id).contacts == person.contacts
        result = runtime.use_cases.resolve_person.execute("https://example.com/alice")
        assert result.candidates[0].person_id == person.id
        assert result.candidates[0].match_detail == "contact:profile_url"
        assert runtime.repo.find_by_contact("not a url") == []
    finally:
        runtime.close()


def test_phone_lookup_matches_both_forms_and_preserves_external_ids(tmp_path: Path) -> None:
    runtime = build_runtime(tmp_path / "phones.db")
    try:
        alice = Person(canonical_name="Alice", contacts=[
            Contact(kind="account", platform="telegram", external_id="AbC", phone="12025550123")
        ])
        blair = Person(canonical_name="Blair", contacts=[Contact(kind="phone", phone="+12025550123")])
        runtime.repo.save_person(alice)
        runtime.repo.save_person(blair)
        for query in ("+1 (202) 555-0123", "12025550123"):
            result = runtime.use_cases.resolve_person.execute(query)
            assert {candidate.person_id for candidate in result.candidates} == {alice.id, blair.id}
            assert result.ambiguous
        assert runtime.repo.find_by_contact("++12025550123") == []
        assert runtime.repo.find_by_contact("abc") == []
        assert runtime.repo.find_by_contact("AbC")[0][0].id == alice.id
    finally:
        runtime.close()
