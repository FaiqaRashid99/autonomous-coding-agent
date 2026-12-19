import asyncio
import shutil
import tempfile
from pathlib import Path

import pytest

from app.mcp_servers.filesystem_server import FilesystemMCPServer
from app.safety.policies import SafetyViolation, resolve_and_validate_path


@pytest.fixture()
def sandbox(tmp_path):
    root = tmp_path / "sandbox"
    root.mkdir()
    yield root
    shutil.rmtree(root, ignore_errors=True)


def test_path_traversal_blocked(sandbox):
    with pytest.raises(SafetyViolation):
        resolve_and_validate_path("../../etc/passwd", root=sandbox)


def test_path_within_sandbox_allowed(sandbox):
    p = resolve_and_validate_path("subdir/file.py", root=sandbox)
    assert str(p).startswith(str(sandbox))


@pytest.mark.asyncio
async def test_write_then_read_file(sandbox):
    server = FilesystemMCPServer(root=sandbox)
    write_res = await server.call_tool("write_file", path="hello.py", content="print('hi')\n")
    assert write_res.ok

    read_res = await server.call_tool("read_file", path="hello.py")
    assert read_res.ok
    assert read_res.data["content"] == "print('hi')\n"


@pytest.mark.asyncio
async def test_read_nonexistent_file_returns_error_not_exception(sandbox):
    server = FilesystemMCPServer(root=sandbox)
    result = await server.call_tool("read_file", path="does_not_exist.py")
    assert result.ok is False
    assert "No such file" in result.error


@pytest.mark.asyncio
async def test_traversal_via_tool_call_is_blocked(sandbox):
    server = FilesystemMCPServer(root=sandbox)
    result = await server.call_tool("write_file", path="../escape.py", content="evil")
    assert result.ok is False
    assert "outside the sandboxed workspace" in result.error


@pytest.mark.asyncio
async def test_list_dir_ignores_noise_dirs(sandbox):
    (sandbox / "src").mkdir()
    (sandbox / "src" / "main.py").write_text("x = 1")
    (sandbox / "__pycache__").mkdir()
    (sandbox / "__pycache__" / "junk.pyc").write_text("junk")

    server = FilesystemMCPServer(root=sandbox)
    result = await server.call_tool("list_dir", path=".", recursive=True)
    assert result.ok
    entries = result.data["entries"]
    assert any("main.py" in e for e in entries)
    assert not any("__pycache__" in e for e in entries)
