"""Local tools available to the agent.

Each tool is a plain Python function that takes JSON-serialisable arguments
and returns a string. `TOOL_SCHEMAS` describes the tools to the model using
the OpenAI-style function-calling format that Qwen2.5's chat template
expects (a list of {"type": "function", "function": {...}} objects).
"""

import ast
import fnmatch
import glob
import html
import json
import math
import operator
import os
import re as _re
import shutil
import subprocess
import time
import urllib.request
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Tool result memoization (read-only tools only)
# ---------------------------------------------------------------------------

# Tools whose results are safe to cache (deterministic, read-only).
_CACHEABLE_TOOLS = {
    "read_file",
    "search_files",
    "list_directory",
    "grep_search",
    "web_fetch",
    "calculate",
}

# Tool result cache: key -> (result_string, expiry_timestamp)
_TOOL_CACHE: Dict[str, Tuple[str, float]] = {}
_TOOL_CACHE_TTL = 60.0  # seconds


def _cache_key(name: str, arguments: Dict[str, Any]) -> str:
    return f"{name}:{json.dumps(arguments, sort_keys=True)}"


def _cache_get(name: str, arguments: Dict[str, Any]) -> Optional[str]:
    if name not in _CACHEABLE_TOOLS:
        return None
    key = _cache_key(name, arguments)
    entry = _TOOL_CACHE.get(key)
    if entry is None:
        return None
    result, expiry = entry
    if time.time() > expiry:
        del _TOOL_CACHE[key]
        return None
    return result


def _cache_set(name: str, arguments: Dict[str, Any], result: str) -> None:
    if name not in _CACHEABLE_TOOLS:
        return
    key = _cache_key(name, arguments)
    _TOOL_CACHE[key] = (result, time.time() + _TOOL_CACHE_TTL)


def _cache_invalidate_path(path: str) -> None:
    """Drop cached results for read-only tools that reference `path`."""
    path = os.path.abspath(os.path.expanduser(path))
    stale = [
        k for k, (result, _) in _TOOL_CACHE.items()
        if path in result or path in k
    ]
    for k in stale:
        del _TOOL_CACHE[k]


# ---------------------------------------------------------------------------
# Sandbox: confine every file tool to a single root directory
# ---------------------------------------------------------------------------
#
# The agent can read/write/run code, but only inside `_SANDBOX_ROOT`.
# Paths are resolved with realpath() so symlinks cannot be used to escape.
# run_command() executes with cwd=sandbox root — note a shell command can
# still `cd` elsewhere, so treat run_command as trusted-ish (it already
# requires --enable-shell).

_SANDBOX_ROOT: Optional[str] = None


def set_sandbox_root(path: str) -> str:
    """Set the directory the agent's file tools may touch.
    Returns the resolved absolute path."""
    global _SANDBOX_ROOT
    root = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
    _SANDBOX_ROOT = root
    return root


def sandbox_root() -> str:
    """Current sandbox root (defaults to the process cwd if unset)."""
    return _SANDBOX_ROOT or os.path.realpath(os.getcwd())


def _resolve(path: str) -> Tuple[Optional[str], Optional[str]]:
    """Resolve `path` to an absolute path inside the sandbox.

    Relative paths are interpreted *inside* the sandbox root (the agent's
    working directory), not the process cwd. Returns ``(resolved_path,
    None)`` on success, or ``(None, error)`` when the path escapes the
    sandbox root. realpath() is used so symlinks can't break out.
    """
    p = os.path.expanduser(path)
    if not os.path.isabs(p):
        p = os.path.join(sandbox_root(), p)
    full = os.path.realpath(p)
    root = sandbox_root()
    if full == root or full.startswith(root + os.sep):
        return full, None
    return None, f"Error: path outside sandbox '{root}': {full}"


def resolve_path(path: str) -> Tuple[Optional[str], Optional[str]]:
    """Public wrapper for _resolve — lets main.py locate the real file a
    tool call touched (used for live diff previews)."""
    return _resolve(path)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def read_file(
    path: str,
    max_chars: int = 20000,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
) -> str:
    """Read a text file and return its contents (truncated if very long).
    Optionally restrict to a 1-based line range."""
    path, err = _resolve(path)
    if err:
        return err
    if not os.path.isfile(path):
        return f"Error: file not found: {path}"
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            if start_line is None and end_line is None:
                content = f.read(max_chars)
            else:
                lines = f.readlines()
                lo = max(0, (start_line or 1) - 1)
                hi = len(lines) if end_line is None else min(len(lines), end_line)
                content = "".join(lines[lo:hi])[:max_chars]
                content = "".join(
                    f"{lo + i + 1}: {l}" for i, l in enumerate(content.splitlines(keepends=True))
                )
        if os.path.getsize(path) > max_chars and start_line is None and end_line is None:
            content += f"\n... [truncated at {max_chars} chars]"
        return content
    except OSError as e:
        return f"Error reading {path}: {e}"


def write_file(path: str, content: str) -> str:
    """Write text content to a file, creating parent directories if needed."""
    path, err = _resolve(path)
    if err:
        return err
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        _cache_invalidate_path(path)
        return f"Wrote {len(content)} chars to {path}"
    except OSError as e:
        return f"Error writing {path}: {e}"


def append_file(path: str, content: str) -> str:
    """Append text to a file, creating it (and parent dirs) if needed."""
    path, err = _resolve(path)
    if err:
        return err
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(content)
        _cache_invalidate_path(path)
        return f"Appended {len(content)} chars to {path}"
    except OSError as e:
        return f"Error appending to {path}: {e}"


def edit_file(path: str, old_string: str, new_string: str) -> str:
    """Replace an exact string in a file. Fails if old_string is not found
    or appears more than once (unless new_string disambiguates)."""
    path, err = _resolve(path)
    if err:
        return err
    if not os.path.isfile(path):
        return f"Error: file not found: {path}"
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        count = content.count(old_string)
        if count == 0:
            return f"Error: old_string not found in {path}"
        if count > 1:
            return (
                f"Error: old_string appears {count} times in {path}; "
                "include more surrounding context to make it unique"
            )
        content = content.replace(old_string, new_string, 1)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        _cache_invalidate_path(path)
        return f"Replaced 1 occurrence in {path}"
    except OSError as e:
        return f"Error editing {path}: {e}"


# Constant lookup tables for calculate() — hoisted to module level so they
# are built once instead of on every call.
_CALC_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_CALC_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log2": math.log2,
    "exp": math.exp,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CALC_CONSTS = {"pi": math.pi, "e": math.e}


def calculate(expression: str) -> str:
    """Evaluate a math expression safely (no function calls, no names)."""

    def evaluate(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _CALC_CONSTS:
            return _CALC_CONSTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _CALC_ALLOWED_OPS:
            return _CALC_ALLOWED_OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _CALC_ALLOWED_OPS:
            return _CALC_ALLOWED_OPS[type(node.op)](evaluate(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _CALC_FUNCS
            and not node.keywords
        ):
            return _CALC_FUNCS[node.func.id](*[evaluate(a) for a in node.args])
        raise ValueError("unsupported expression")

    try:
        result = evaluate(ast.parse(expression, mode="eval"))
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


def search_files(directory: str = ".", pattern: str = "*") -> str:
    """Search for files by glob pattern inside a directory (non-recursive by
    default; use '**' in the pattern for recursion)."""
    directory, err = _resolve(directory)
    if err:
        return err
    if not os.path.isdir(directory):
        return f"Error: directory not found: {directory}"
    matches = sorted(glob.glob(os.path.join(directory, pattern), recursive=True))
    if len(matches) > 500:
        return "\n".join(matches[:500]) + f"\n... [{len(matches) - 500} more matches]"
    return "\n".join(matches) if matches else "No files matched."


def list_directory(path: str = ".") -> str:
    """List the entries of a local directory."""
    path, err = _resolve(path)
    if err:
        return err
    if not os.path.isdir(path):
        return f"Error: directory not found: {path}"
    try:
        entries = sorted(os.listdir(path))
        lines = []
        for e in entries[:1000]:
            full = os.path.join(path, e)
            kind = "d" if os.path.isdir(full) else "-"
            lines.append(f"{kind} {e}")
        if len(entries) > 1000:
            lines.append(f"... [{len(entries) - 1000} more entries]")
        return "\n".join(lines) if lines else "(empty directory)"
    except OSError as e:
        return f"Error listing {path}: {e}"


def grep_search(
    pattern: str,
    directory: str = ".",
    file_pattern: str = "*",
    max_results: int = 100,
) -> str:
    """Search file *contents* for a regex pattern. Returns file:line: match
    lines. Uses ripgrep if available, otherwise a Python fallback."""
    directory, err = _resolve(directory)
    if err:
        return err
    if not os.path.isdir(directory):
        return f"Error: directory not found: {directory}"
    try:
        max_results = max(1, min(int(max_results), 500))
    except (TypeError, ValueError):
        max_results = 100

    rg = shutil.which("rg")
    if rg:
        try:
            proc = subprocess.run(
                [
                    rg, "-n", "--no-heading", "--color=never",
                    "--max-filesize", "1M",
                    "-g", file_pattern,
                    "-m", "20",
                    pattern, directory,
                ],
                capture_output=True, text=True, timeout=30,
            )
            lines = proc.stdout.splitlines()
            if not lines:
                return "No matches found."
            if len(lines) > max_results:
                lines = lines[:max_results]
                suffix = f"\n... [truncated at {max_results} matches]"
            else:
                suffix = ""
            return "\n".join(lines) + suffix
        except (subprocess.TimeoutExpired, OSError) as e:
            return f"Error searching: {e}"

    # Fallback: pure-Python recursive search
    try:
        rx = re.compile(pattern)
    except re.error as e:
        return f"Error: invalid regex: {e}"
    matches = []
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for fn in files:
            if file_pattern != "*" and not fnmatch.fnmatch(fn, file_pattern):
                continue
            fp = os.path.join(root, fn)
            try:
                if os.path.getsize(fp) > 1_000_000:
                    continue
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    for i, line in enumerate(f, 1):
                        if rx.search(line):
                            matches.append(f"{fp}:{i}:{line.rstrip()}")
                            if len(matches) >= max_results:
                                return "\n".join(matches) + f"\n... [truncated at {max_results} matches]"
            except OSError:
                continue
    return "\n".join(matches) if matches else "No matches found."


def web_fetch(url: str, max_chars: int = 20000) -> str:
    """Fetch a web page and return its text content (HTML stripped)."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    req = urllib.request.Request(
        url, headers={"User-Agent": "OrionAgent/1.0"}
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read(2_000_000)
            ctype = resp.headers.get("Content-Type", "")
    except Exception as e:
        return f"Error fetching {url}: {e}"

    if "html" in ctype or raw[:200].lstrip().lower().startswith(b"<!"):
        text = raw.decode("utf-8", errors="replace")
        text = _re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", text)
        text = _re.sub(r"(?s)<[^>]+>", " ", text)
        text = html.unescape(text)
        text = _re.sub(r"[ \t]+", " ", text)
        text = _re.sub(r"\n\s*\n+", "\n\n", text)
    else:
        text = raw.decode("utf-8", errors="replace")

    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... [truncated at {max_chars} chars]"
    return text


TODO_PATH = os.path.expanduser("~/.ia_todos.json")


def _load_todos() -> List[str]:
    try:
        with open(TODO_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _save_todos(todos: List[str]) -> None:
    try:
        with open(TODO_PATH, "w", encoding="utf-8") as f:
            json.dump(todos, f)
    except OSError:
        pass


def todo_add(text: str) -> str:
    """Add an item to the persistent todo list."""
    todos = _load_todos()
    todos.append(text)
    _save_todos(todos)
    return f"Added todo #{len(todos)}: {text}"


def todo_list() -> str:
    """List all todo items."""
    todos = _load_todos()
    if not todos:
        return "Todo list is empty."
    return "\n".join(f"{i + 1}. {t}" for i, t in enumerate(todos))


def todo_done(index: int) -> str:
    """Remove a completed todo item by its 1-based number."""
    todos = _load_todos()
    try:
        idx = int(index) - 1
        if idx < 0 or idx >= len(todos):
            return f"Error: no todo #{index} (have {len(todos)} items)"
        removed = todos.pop(idx)
        _save_todos(todos)
        return f"Completed: {removed}"
    except (TypeError, ValueError):
        return f"Error: invalid index '{index}'"


def run_command(command: str, timeout: int = 30) -> str:
    """Run a shell command and return stdout+stderr (truncated)."""
    try:
        timeout = max(1, min(int(timeout), 300))
    except (TypeError, ValueError):
        timeout = 30
    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=sandbox_root(),
        )
        out = proc.stdout + proc.stderr
        status = f"[exit code {proc.returncode}]"
        if len(out) > 8000:
            out = out[:8000] + f"\n... [truncated, {len(out)} chars total]"
        return f"{status}\n{out}" if out.strip() else status
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s"
    except OSError as e:
        return f"Error running command: {e}"


def get_current_time() -> str:
    """Return the current local date and time."""
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOL_FUNCTIONS: Dict[str, Any] = {
    "read_file": read_file,
    "write_file": write_file,
    "append_file": append_file,
    "edit_file": edit_file,
    "calculate": calculate,
    "search_files": search_files,
    "list_directory": list_directory,
    "get_current_time": get_current_time,
    "run_command": run_command,
    "grep_search": grep_search,
    "web_fetch": web_fetch,
    "todo_add": todo_add,
    "todo_list": todo_list,
    "todo_done": todo_done,
}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a local text file. Use this when the user asks about a file's content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                    "max_chars": {
                        "type": "integer",
                        "description": "Max characters to return (default 20000)",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line to read (1-based, optional)",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line to read (1-based, optional)",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a local file, creating directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write"},
                    "content": {"type": "string", "description": "Text content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "append_file",
            "description": "Append text to the end of a file, creating it if needed. Prefer this over write_file for adding to existing files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                    "content": {"type": "string", "description": "Text to append"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact string in a file with new text. old_string must appear exactly once — include surrounding context if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file"},
                    "old_string": {"type": "string", "description": "Exact text to replace"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression (arithmetic, sqrt, sin, cos, log, exp, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression, e.g. '2**10 + sqrt(144)'",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for files matching a glob pattern inside a directory. Use '**' for recursive search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Directory to search in (default '.')",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern, e.g. '*.py' or '**/*.md'",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and subdirectories in a local directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path (default '.')",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current local date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command on the local machine and return its output. Use for system tasks, git, package managers, etc. Dangerous commands can damage the system — use carefully.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 30, max 300)",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search file contents for a regex pattern across a directory. Returns file:line: matches. Use this to find where code or text is defined/used.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for"},
                    "directory": {"type": "string", "description": "Directory to search (default '.')"},
                    "file_pattern": {"type": "string", "description": "Glob filter, e.g. '*.py' (default '*')"},
                    "max_results": {"type": "integer", "description": "Max matches (default 100)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch a web page by URL and return its text content with HTML stripped.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch (http/https)"},
                    "max_chars": {"type": "integer", "description": "Max chars to return (default 20000)"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo_add",
            "description": "Add an item to the persistent todo list for multi-step tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Todo item description"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo_list",
            "description": "List all items in the todo list.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo_done",
            "description": "Mark a todo item as completed by its 1-based number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer", "description": "1-based todo number"},
                },
                "required": ["index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "description": "Delegate a self-contained subtask to a sub-agent with its own fresh context. The sub-agent has the same tools (except delegate_task) and returns a final answer. Use for independent research or multi-step subtasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Complete description of the subtask to perform",
                    },
                },
                "required": ["task"],
            },
        },
    },
]


def run_tool(name: str, arguments: Dict[str, Any]) -> str:
    """Execute a tool by name. Returns a string result (never raises).
    Read-only tool results are memoized with a TTL."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOL_FUNCTIONS)}"
    if not isinstance(arguments, dict):
        arguments = {}

    # Check cache for read-only tools.
    cached = _cache_get(name, arguments)
    if cached is not None:
        return cached

    try:
        result = str(func(**arguments))
    except TypeError as e:
        return f"Error calling {name}: bad arguments {arguments} ({e})"
    except Exception as e:
        return f"Error in {name}: {e}"

    _cache_set(name, arguments, result)
    return result
