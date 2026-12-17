import pytest

from people_context.domain.contacts import Contact, contact_key, normalize_profile_url


def test_linkedin_profile_variants_share_key() -> None:
    a = Contact(kind="account", platform="linkedin", profile_url="http://uk.linkedin.com/in/alice/?utm_source=x")
    b = Contact(kind="account", platform="linkedin", profile_url="https://www.linkedin.com/in/alice")
    assert contact_key(a) == contact_key(b)


def test_other_paths_and_hosts_remain_distinct() -> None:
    assert normalize_profile_url("https://linkedin.com/company/a") != normalize_profile_url("https://linkedin.com/company/b")
    assert normalize_profile_url("https://linkedin.com.evil.org/in/a") != normalize_profile_url("https://linkedin.com/in/a")
    assert normalize_profile_url("https://example.org/a?id=1&utm_source=x#part") == "https://example.org/a?id=1#part"


def test_url_normalization_preserves_identity_and_is_idempotent() -> None:
    url = "https://EXAMPLE.org/a?id=значение&flag&fbclid=ignored&gclid=x#part"
    normalized = normalize_profile_url(url)
    assert normalized == "https://example.org/a?id=значение&flag#part"
    assert normalize_profile_url(normalized) == normalized
    contact = Contact(kind="account", platform="example", profile_url=normalized)
    assert Contact.model_validate(contact.model_dump()) == contact


def test_linkedin_unicode_case_and_encoded_delimiters() -> None:
    a = normalize_profile_url("https://linkedin.com/IN/ИВАН")
    assert a == normalize_profile_url("https://www.linkedin.com/in/%D0%B8%D0%B2%D0%B0%D0%BD/")
    assert normalize_profile_url(a) == a
    assert normalize_profile_url("https://linkedin.com/in/a%2Fb") != normalize_profile_url("https://linkedin.com/in/a/b")


def test_expanded_url_over_length_limit_is_rejected() -> None:
    with pytest.raises(ValueError):
        normalize_profile_url("https://linkedin.com/in/" + "я" * 100)


@pytest.mark.parametrize("value", ["foo", "https://user@example.org/", "https://example.org:bad/", "https://x/a b", "https://x/\\a"])
def test_invalid_urls(value: str) -> None:
    with pytest.raises(ValueError):
        normalize_profile_url(value)
