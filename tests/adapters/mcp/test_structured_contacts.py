from pathlib import Path

import anyio
from mcp.client import Client

from people_context.adapters.mcp.server import build_server


def test_merged_contacts_survive_a_fresh_mcp_server(tmp_path: Path) -> None:
    async def flow() -> None:
        db = tmp_path / "people.db"
        async with Client(build_server(db_path=db)) as client:
            ids = []
            for name, external_id, phone in (("Alex", "111", "+111"), ("Al", "222", "+222")):
                person = await client.call_tool("remember_person", {"name": name})
                person_id = person.structured_content["person"]["id"]
                ids.append(person_id)
                for contact in (
                    {"kind": "account", "platform": "telegram", "external_id": external_id},
                    {"kind": "phone", "phone": phone},
                ):
                    result = await client.call_tool("manage_contacts", {"person_id": person_id, "contact": contact})
                    assert not result.is_error
            merged = await client.call_tool("merge_people", {"primary_id": ids[0], "duplicate_id": ids[1]})
            assert not merged.is_error
        async with Client(build_server(db_path=db)) as client:
            context = await client.call_tool("get_person_context", {"person_id": ids[0]})
            contacts = context.structured_content["identity"]["contacts"]
            assert {c.get("external_id") for c in contacts if c.get("external_id")} == {"111", "222"}
            assert {c.get("phone") for c in contacts if c.get("phone")} == {"+111", "+222"}
            for query in ("111", "222", "+111", "+222"):
                result = await client.call_tool("resolve_person", {"query": query})
                assert result.structured_content["candidates"][0]["person_id"] == ids[0]

    anyio.run(flow)


def test_contacts_through_mcp(tmp_path: Path) -> None:
    async def flow() -> None:
        async with Client(build_server(db_path=tmp_path / "people.db")) as client:
            created = await client.call_tool("remember_person", {"name": "Alex"})
            person_id = created.structured_content["person"]["id"]
            contact = {"kind": "email", "email": "alex@example.com"}
            saved = await client.call_tool("manage_contacts", {"person_id": person_id, "contact": contact})
            assert saved.structured_content["contacts"][0]["email"] == "alex@example.com"
            found = await client.call_tool("list_contacts", {"field": "email", "value": "alex@example.com"})
            assert found.structured_content["results"][0]["person_id"] == person_id
            context = await client.call_tool("get_person_context", {"person_id": person_id})
            assert context.structured_content["identity"]["contacts"][0]["email"] == "alex@example.com"
            invalid = await client.call_tool("manage_contacts", {"person_id": person_id, "contact": {"kind": "email"}})
            assert invalid.is_error
            removed = await client.call_tool(
                "manage_contacts", {"person_id": person_id, "contact": contact, "remove": True}
            )
            assert removed.structured_content["contacts"] == []

    anyio.run(flow)


def test_profile_urls_through_mcp(tmp_path: Path) -> None:
    async def flow() -> None:
        async with Client(build_server(db_path=tmp_path / "people.db")) as client:
            created = await client.call_tool("remember_person", {"name": "Alex"})
            person_id = created.structured_content["person"]["id"]
            contact = {
                "kind": "account",
                "platform": "linkedin",
                "profile_url": "https://www.linkedin.com/in/alex/?trk=test",
            }
            saved = await client.call_tool("manage_contacts", {"person_id": person_id, "contact": contact})
            assert len(saved.structured_content["contacts"]) == 1
            url = "https://linkedin.com/in/alex"
            for params in (
                {"field": "profile_url", "value": contact["profile_url"]},
                {"query": contact["profile_url"]},
            ):
                found = await client.call_tool("list_contacts", params)
                assert found.structured_content["results"][0]["person_id"] == person_id
            resolved = await client.call_tool("resolve_person", {"query": url})
            assert resolved.structured_content["candidates"][0]["person_id"] == person_id
            context = await client.call_tool("get_person_context", {"person": url})
            assert (
                context.structured_content["identity"]["contacts"][0]["profile_url"]
                == "https://www.linkedin.com/in/alex"
            )
            removed = await client.call_tool(
                "manage_contacts", {"person_id": person_id, "contact": contact, "remove": True}
            )
            assert removed.structured_content["contacts"] == []

    anyio.run(flow)


def test_shared_profile_url_is_ambiguous_and_exact_filter_preserves_path_case(tmp_path: Path) -> None:
    async def flow() -> None:
        async with Client(build_server(db_path=tmp_path / "people.db")) as client:
            ids = []
            for name in ("Alex", "Blair"):
                created = await client.call_tool("remember_person", {"name": name})
                person_id = created.structured_content["person"]["id"]
                ids.append(person_id)
                await client.call_tool(
                    "manage_contacts",
                    {
                        "person_id": person_id,
                        "contact": {
                            "kind": "account",
                            "platform": "example",
                            "profile_url": "https://example.com/Alex",
                        },
                    },
                )
            result = await client.call_tool("resolve_person", {"query": "https://example.com/Alex"})
            assert result.structured_content["ambiguous"] is True
            assert {item["person_id"] for item in result.structured_content["candidates"]} == set(ids)
            result = await client.call_tool(
                "list_contacts", {"field": "profile_url", "value": "https://example.com/alex"}
            )
            assert result.structured_content["results"] == []

    anyio.run(flow)


def test_profile_url_update_by_external_id_and_username(tmp_path: Path) -> None:
    async def flow() -> None:
        async with Client(build_server(db_path=tmp_path / "people.db")) as client:
            created = await client.call_tool("remember_person", {"name": "Alex"})
            person_id = created.structured_content["person"]["id"]
            contact = {
                "kind": "account",
                "platform": "example",
                "external_id": "42",
                "username": "alex",
                "profile_url": "https://example.com/old",
            }
            await client.call_tool("manage_contacts", {"person_id": person_id, "contact": contact})
            contact["profile_url"] = "https://example.com/new"
            result = await client.call_tool("manage_contacts", {"person_id": person_id, "contact": contact})
            assert len(result.structured_content["contacts"]) == 1
            assert result.structured_content["contacts"][0]["profile_url"] == contact["profile_url"]
            result = await client.call_tool(
                "manage_contacts", {"person_id": person_id, "contact": contact, "remove": True}
            )
            assert result.structured_content["contacts"] == []

    anyio.run(flow)
