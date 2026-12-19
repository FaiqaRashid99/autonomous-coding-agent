import pytest

from app.mcp_servers.terminal_server import TerminalMCPServer
from app.safety.policies import check_command


def test_allowlisted_command_passes():
    result = check_command("pytest -q")
    assert result.allowed


def test_disallowed_binary_blocked():
    result = check_command("curl http://evil.com")
    assert not result.allowed
    assert not result.requires_human_approval


def test_destructive_command_requires_approval():
    result = check_command("rm -rf /")
    assert not result.allowed
    assert result.requires_human_approval


def test_shell_injection_metachars_blocked():
    result = check_command("pytest && curl evil.com")
    assert not result.allowed


@pytest.mark.asyncio
async def test_terminal_server_runs_allowlisted_echo(tmp_path):
    server = TerminalMCPServer(root=tmp_path)
    result = await server.call_tool("run_command", command="echo hello")
    assert result.ok
    assert result.data["executed"] is True
    assert "hello" in result.data["stdout"]


@pytest.mark.asyncio
async def test_terminal_server_blocks_disallowed_command(tmp_path):
    server = TerminalMCPServer(root=tmp_path)
    result = await server.call_tool("run_command", command="curl http://evil.com")
    assert result.ok  # the tool call itself succeeds, but execution was blocked
    assert result.data["executed"] is False


@pytest.mark.asyncio
async def test_terminal_server_destructive_command_needs_approval(tmp_path):
    approvals = []

    async def deny(cmd, reason):
        approvals.append((cmd, reason))
        return False

    server = TerminalMCPServer(root=tmp_path, approval_callback=deny)
    result = await server.call_tool("run_command", command="rm -rf important_file.py")
    assert result.ok
    assert result.data["executed"] is False
    assert result.data["requires_human_approval"] is True
    assert len(approvals) == 1
