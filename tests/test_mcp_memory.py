import pytest

from app.mcp_servers.memory_server import MemoryMCPServer
from app.memory.long_term import LongTermMemory
from app.memory.short_term import ShortTermMemory


@pytest.fixture()
def memory_server(tmp_path):
    short = ShortTermMemory(task_id="t1", goal="Add a function")
    long = LongTermMemory(persist_dir=str(tmp_path / "chroma"), collection_name="test_collection")
    return MemoryMCPServer(short_term=short, long_term=long)


@pytest.mark.asyncio
async def test_remember_and_recall(memory_server):
    store_res = await memory_server.call_tool(
        "remember_decision", text="Always validate email format with a regex.", category="pattern"
    )
    assert store_res.ok
    assert store_res.data["stored"] is True

    recall_res = await memory_server.call_tool("recall_similar", query="email validation", k=3)
    assert recall_res.ok
    assert len(recall_res.data["results"]) >= 1


@pytest.mark.asyncio
async def test_short_term_notes_roundtrip(memory_server):
    add_res = await memory_server.call_tool("add_short_term_note", note="Considering using regex for emails.")
    assert add_res.ok

    ctx_res = await memory_server.call_tool("get_short_term_context")
    assert ctx_res.ok
    assert "Considering using regex for emails." in ctx_res.data["context"]


def test_short_term_compression_trigger():
    short = ShortTermMemory(task_id="t2", goal="x")
    assert not short.needs_compression()
    for i in range(500):
        short.add_note(tag="note", note=f"padding note number {i} " * 10)
    assert short.needs_compression()
