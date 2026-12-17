import pytest

from people_context.domain.contacts import Contact, merge_contacts


def test_merge_contacts_preserves_details_and_rejects_conflicts() -> None:
    base = Contact(kind="account", platform="telegram", username="alice")
    extra = Contact(kind="account", platform="telegram", username="alice", display_name="Alice")
    assert merge_contacts([base], [extra]) == [extra]
    with pytest.raises(ValueError, match="conflicting contact"):
        merge_contacts([extra], [extra.model_copy(update={"display_name": "Other"})])
