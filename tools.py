"""Local tools available to the agent.

Each tool is a plain Python function that takes JSON-serialisable arguments
and returns a string. `TOOL_SCHEMAS` describes the tools to the model using
the OpenAI-style function-calling format that Qwen2.5's chat template
expects (a list of {"type": "function", "function": {...}} objects).
"""

import ast
import glob
import math
import operator
import os
import subprocess
from datetime import datetime
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def read_file(path: str, max_chars: int = 20000) -> str:
    """Read a text file and return its contents (truncated if very long)."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        return f"Error: file not found: {path}"
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(max_chars)
        if os.path.getsize(path) > max_chars:
            content += f"\n... [truncated at {max_chars} chars]"
        return content
    except OSError as e:
        return f"Error reading {path}: {e}"


def write_file(path: str, content: str) -> str:
    """Write text content to a file, creating parent directories if needed."""
    path = os.path.abspath(os.path.expanduser(path))
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {len(content)} chars to {path}"
    except OSError as e:
        return f"Error writing {path}: {e}"


def append_file(path: str, content: str) -> str:
    """Append text to a file, creating it (and parent dirs) if needed."""
    path = os.path.abspath(os.path.expanduser(path))
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(content)
        return f"Appended {len(content)} chars to {path}"
    except OSError as e:
        return f"Error appending to {path}: {e}"


def edit_file(path: str, old_string: str, new_string: str) -> str:
    """Replace an exact string in a file. Fails if old_string is not found
    or appears more than once (unless new_string disambiguates)."""
    path = os.path.abspath(os.path.expanduser(path))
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
        return f"Replaced 1 occurrence in {path}"
    except OSError as e:
        return f"Error editing {path}: {e}"


def calculate(expression: str) -> str:
    """Evaluate a math expression safely (no function calls, no names)."""
    allowed = {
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
    funcs = {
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
    consts = {"pi": math.pi, "e": math.e}

    def evaluate(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in consts:
            return consts[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in allowed:
            return allowed[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed:
            return allowed[type(node.op)](evaluate(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in funcs
            and not node.keywords
        ):
            return funcs[node.func.id](*[evaluate(a) for a in node.args])
        raise ValueError("unsupported expression")

    try:
        result = evaluate(ast.parse(expression, mode="eval"))
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


def search_files(directory: str = ".", pattern: str = "*") -> str:
    """Search for files by glob pattern inside a directory (non-recursive by
    default; use '**' in the pattern for recursion)."""
    directory = os.path.abspath(os.path.expanduser(directory))
    if not os.path.isdir(directory):
        return f"Error: directory not found: {directory}"
    matches = sorted(glob.glob(os.path.join(directory, pattern), recursive=True))
    if len(matches) > 500:
        return "\n".join(matches[:500]) + f"\n... [{len(matches) - 500} more matches]"
    return "\n".join(matches) if matches else "No files matched."


def list_directory(path: str = ".") -> str:
    """List the entries of a local directory."""
    path = os.path.abspath(os.path.expanduser(path))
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
            cwd=os.path.expanduser("."),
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
]


def run_tool(name: str, arguments: Dict[str, Any]) -> str:
    """Execute a tool by name. Returns a string result (never raises)."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOL_FUNCTIONS)}"
    if not isinstance(arguments, dict):
        arguments = {}
    try:
        return str(func(**arguments))
    except TypeError as e:
        return f"Error calling {name}: bad arguments {arguments} ({e})"
    except Exception as e:
        return f"Error in {name}: {e}"
