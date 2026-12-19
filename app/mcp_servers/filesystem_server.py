"""
Filesystem MCP Server.

Exposes read/write/list/search operations restricted to the sandboxed
workspace root. All paths are validated through `safety.policies` before
touching disk, and file sizes are capped.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path

from app.config import settings
from app.mcp_servers.base import MCPServer
from app.safety.policies import check_file_size, resolve_and_validate_path
from app.safety.rate_limiter import RateLimiter

# Directories we never want agents crawling into even inside the sandbox.
_IGNORED_DIR_NAMES = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".ruff_cache"}


class FilesystemMCPServer(MCPServer):
    name = "filesystem"

    def __init__(self, event_sink=None, root: Path | None = None):
        super().__init__(event_sink=event_sink, rate_limiter=RateLimiter(max_calls=120, window_seconds=60))
        self.root = (root or settings.workspace_path).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

        self.register("read_file", self._read_file, "Read a text file's contents.")
        self.register("write_file", self._write_file, "Create or overwrite a text file.")
        self.register("append_file", self._append_file, "Append text to a file.")
        self.register("list_dir", self._list_dir, "List files/directories under a path.")
        self.register("search_files", self._search_files, "Search file contents for a substring/glob.")
        self.register("delete_file", self._delete_file, "Delete a file.", requires_approval=True)
        self.register("file_exists", self._file_exists, "Check whether a path exists.")

    # ---- tool implementations -------------------------------------------------

    async def _read_file(self, path: str) -> dict:
        p = resolve_and_validate_path(path, self.root)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"No such file: {path}")
        content = p.read_text(encoding="utf-8", errors="replace")
        return {"path": str(p.relative_to(self.root)), "content": content, "size_bytes": len(content.encode())}

    async def _write_file(self, path: str, content: str) -> dict:
        p = resolve_and_validate_path(path, self.root)
        check_file_size(len(content.encode("utf-8")))
        p.parent.mkdir(parents=True, exist_ok=True)
        existed = p.exists()
        p.write_text(content, encoding="utf-8")
        return {"path": str(p.relative_to(self.root)), "bytes_written": len(content.encode()), "overwritten": existed}

    async def _append_file(self, path: str, content: str) -> dict:
        p = resolve_and_validate_path(path, self.root)
        existing = p.read_text(encoding="utf-8") if p.exists() else ""
        check_file_size(len((existing + content).encode("utf-8")))
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(content)
        return {"path": str(p.relative_to(self.root)), "bytes_appended": len(content.encode())}

    async def _list_dir(self, path: str = ".", recursive: bool = True) -> dict:
        p = resolve_and_validate_path(path, self.root)
        if not p.exists():
            raise FileNotFoundError(f"No such directory: {path}")
        entries: list[str] = []
        if recursive:
            for item in p.rglob("*"):
                if any(part in _IGNORED_DIR_NAMES for part in item.parts):
                    continue
                entries.append(str(item.relative_to(self.root)) + ("/" if item.is_dir() else ""))
        else:
            for item in p.iterdir():
                if item.name in _IGNORED_DIR_NAMES:
                    continue
                entries.append(str(item.relative_to(self.root)) + ("/" if item.is_dir() else ""))
        return {"path": str(p.relative_to(self.root)), "entries": sorted(entries)}

    async def _search_files(self, query: str, glob: str = "**/*", max_results: int = 50) -> dict:
        matches = []
        for item in self.root.rglob(glob):
            if not item.is_file() or any(part in _IGNORED_DIR_NAMES for part in item.parts):
                continue
            try:
                text = item.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if query in text or fnmatch.fnmatch(item.name, query):
                for i, line in enumerate(text.splitlines(), start=1):
                    if query in line:
                        matches.append({"path": str(item.relative_to(self.root)), "line": i, "text": line.strip()[:200]})
                        if len(matches) >= max_results:
                            return {"matches": matches, "truncated": True}
        return {"matches": matches, "truncated": False}

    async def _delete_file(self, path: str) -> dict:
        p = resolve_and_validate_path(path, self.root)
        if not p.exists():
            raise FileNotFoundError(f"No such file: {path}")
        p.unlink()
        return {"path": str(p.relative_to(self.root)), "deleted": True}

    async def _file_exists(self, path: str) -> dict:
        p = resolve_and_validate_path(path, self.root)
        return {"path": path, "exists": p.exists()}
