from pathlib import Path

import anyio
from mcp.client import Client

from people_context.adapters.mcp.server import build_server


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
