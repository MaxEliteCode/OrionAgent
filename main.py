"""OrionAgent — Fully local conversational AI agent powered by Ollama.

Uses a local Ollama server (llama.cpp backend, Vulkan-accelerated on Intel
iGPUs) instead of Hugging Face Transformers — PyTorch cannot use integrated
GPUs, but llama.cpp's Vulkan backend can offload the whole model to them.

Requirements:
    - Ollama installed and running (`ollama serve`)
    - A model pulled, e.g. `ollama pull qwen2.5:3b`

Usage:
    python main.py                     # default model qwen2.5:3b
    python main.py --model qwen3.5:2b
    python main.py --host http://localhost:11434
"""

import argparse
import base64
from contextlib import nullcontext
import glob as _glob
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import urllib.error
import urllib.request
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from commands import COMMANDS, CommandContext, dispatch_command
from tools import (
    TOOL_FUNCTIONS,
    TOOL_SCHEMAS,
    resolve_path,
    run_tool,
    set_sandbox_root,
)
from ui import (
    ThinkingSpinner,
    get_user_input,
    init_prompt_session,
    print_assistant_header,
    print_banner,
    print_notice,
    print_file_diff,
    print_subagent_end,
    print_subagent_start,
    print_tool_call,
    print_tool_result,
    run_bottom_prompt,
)

# Thread pool for blocking I/O (Ollama HTTP, shell commands, web fetch).
# Keeps the chat loop responsive and gives us clean per-call timeouts.
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ia-tool")

# Cumulative token usage for the session, filled from Ollama's reported
# eval_count / prompt_eval_count on each completed request. Powers /usage.
_SESSION_TOKENS: Dict[str, int] = {"prompt": 0, "completion": 0}


@lru_cache(maxsize=2)
def effective_schemas(enable_shell: bool) -> List[Dict[str, Any]]:
    """Tool schemas visible to the model. run_command is hidden unless
    the user explicitly opts in with --enable-shell. Results are cached
    since the schema list only depends on the enable_shell flag."""
    if enable_shell:
        return TOOL_SCHEMAS
    return [
        s for s in TOOL_SCHEMAS if s["function"]["name"] != "run_command"
    ]


@lru_cache(maxsize=2)
def subagent_schemas(enable_shell: bool) -> List[Dict[str, Any]]:
    """Schemas for sub-agents: same tools but no delegate_task (prevents
    recursive spawning). Results are cached."""
    return [
        s
        for s in effective_schemas(enable_shell)
        if s["function"]["name"] != "delegate_task"
    ]


SUBAGENT_SYSTEM = (
    "You are a sub-agent assisting a primary assistant. Complete the given "
    "task using the available tools, then return a concise final answer "
    "with the key results. Do not ask questions; make reasonable "
    "assumptions and state them."
)

DEFAULT_MODEL = "qwen3.5:2b"
DEFAULT_HOST = "http://localhost:11434"


def _get_base_dir() -> str:
    home = os.path.expanduser("~")
    try:
        test_file = os.path.join(home, ".ia_test_write")
        with open(test_file, "a"):
            pass
        os.remove(test_file)
        return home
    except OSError:
        return os.path.abspath(".")


BASE_DATA_DIR = _get_base_dir()
MEMORY_PATH = os.path.join(BASE_DATA_DIR, ".ia_memory")
SESSIONS_DIR = os.path.join(BASE_DATA_DIR, ".ia_sessions")


def ensure_sessions_dir() -> None:
    try:
        os.makedirs(SESSIONS_DIR, exist_ok=True)
    except OSError:
        pass


def session_path(name: str) -> str:
    return os.path.join(SESSIONS_DIR, name)


def save_session(messages: List[Dict[str, Any]], name: Optional[str] = None) -> str:
    """Save the conversation (minus system prompt) to a dated session file."""
    ensure_sessions_dir()
    if name is None:
        name = "session-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".txt"
    elif not name.endswith(".txt"):
        name = name + ".txt"
    path = session_path(name)
    try:
        with open(path, "w", encoding="utf-8") as f:
            for m in messages[1:]:
                role = m.get("role", "?")
                content = m.get("content") or ""
                f.write(f"{role.upper()}: {content}\n\n")
        return path
    except OSError as e:
        return f"Error saving session: {e}"


# Image magic byte signatures (stdlib-only validation, no PIL needed).
_IMAGE_MAGIC = {
    b"\x89PNG\r\n\x1a\n": "png",
    b"\xff\xd8\xff": "jpeg",
    b"GIF87a": "gif",
    b"GIF89a": "gif",
    b"BM": "bmp",
}
_IMAGE_WEBP_PREFIX = b"RIFF"
_IMAGE_WEBP_MARK = b"WEBP"


def is_valid_image(path: str) -> Tuple[bool, Optional[str]]:
    """Validate that `path` is a supported image by checking magic bytes.
    Returns (is_ok, format_or_None)."""
    try:
        with open(path, "rb") as f:
            header = f.read(32)
    except OSError:
        return False, None
    if len(header) < 4:
        return False, None
    for magic, fmt in _IMAGE_MAGIC.items():
        if header.startswith(magic):
            return True, fmt
    if header.startswith(_IMAGE_WEBP_PREFIX) and _IMAGE_WEBP_MARK in header[8:12]:
        return True, "webp"
    return False, None


SYSTEM_PROMPT = (
    "You are OrionAgent, a helpful local AI assistant with access to tools that can read "
    "and write files, search folders, and compute. Use the provided tools "
    "when they help answer the user's request. After receiving a tool result, "
    "continue the conversation naturally."
)


_memory_cache: Optional[str] = None


def load_memory() -> str:
    global _memory_cache
    if _memory_cache is None:
        try:
            with open(MEMORY_PATH, "r", encoding="utf-8") as f:
                _memory_cache = f.read().strip()
        except OSError:
            _memory_cache = ""
    return _memory_cache


def clear_memory_cache() -> None:
    global _memory_cache
    _memory_cache = None


def build_system_prompt(base: str) -> str:
    mem = load_memory()
    if not mem:
        return base
    return (
        base
        + "\n\nYou have a persistent memory file. The user may ask you to "
        "remember things; use /remember in the chat or just acknowledge. "
        "Facts the user previously asked you to remember:\n" + mem
    )


def check_server(host: str, model: str) -> None:
    req = urllib.request.Request(f"{host}/api/tags")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise SystemExit(
            f"Cannot reach Ollama at {host} ({e}).\n"
            "Start it with `ollama serve`."
        )
    names = [m.get("name", "") for m in tags.get("models", [])]
    if not any(n == model or n.split(":")[0] == model.split(":")[0] for n in names):
        print(
            f"Warning: model '{model}' not found locally. "
            f"Available: {', '.join(names) or '(none)'}",
            file=sys.stderr,
        )
        print(f"Pull it with: ollama pull {model}\n", file=sys.stderr)


def _merge_tool_calls(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge streamed tool_call fragments into complete call dicts.

    Ollama may stream `arguments` as partial JSON strings; concatenate
    fragments for consecutive calls with the same name, then parse.
    """
    merged: List[Dict[str, Any]] = []
    for tc in chunks:
        func = tc.get("function", {})
        name = func.get("name", "")
        args = func.get("arguments", "")
        if (
            merged
            and merged[-1]["function"]["name"] == name
            and isinstance(merged[-1]["function"]["arguments"], str)
            and isinstance(args, str)
        ):
            merged[-1]["function"]["arguments"] += args
        else:
            merged.append({"function": {"name": name, "arguments": args}})

    out = []
    for tc in merged:
        func = tc["function"]
        args = func["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        out.append({"function": {"name": func["name"], "arguments": args}})
    return out


def _generate_blocking(
    host: str,
    model: str,
    messages: List[Dict[str, Any]],
    args: argparse.Namespace,
    stream: bool = True,
    schemas: Optional[List[Dict[str, Any]]] = None,
    spinner: Optional[ThinkingSpinner] = None,
) -> Dict[str, Any]:
    """Blocking Ollama /api/chat call (runs in the thread pool)."""
    options: Dict[str, Any] = {
        "num_predict": args.max_new_tokens,
        "num_ctx": args.num_ctx,
    }
    if not args.greedy:
        options["temperature"] = args.temperature
        options["top_p"] = args.top_p
    else:
        options["temperature"] = 0

    payload = {
        "model": model,
        "messages": messages,
        "tools": schemas if schemas is not None else effective_schemas(args.enable_shell),
        "stream": stream,
        "keep_alive": args.keep_alive,
        "options": options,
        # Ask thinking-capable models (qwen3.x, gpt-oss, ...) to emit
        # reasoning; ignored by models that don't support it.
        "think": bool(getattr(args, "think", True)),
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_error = None
    retries = max(0, int(getattr(args, "retry_attempts", 3)))
    for attempt in range(retries + 1):
        try:
            resp = urllib.request.urlopen(req, timeout=600)
            break
        except urllib.error.URLError as e:
            last_error = e
            if attempt < retries:
                backoff = min(2 ** attempt, 30)
                print(
                    f"  [retry] Ollama unreachable ({e}), retrying in {backoff}s "
                    f"({attempt + 1}/{retries})...",
                    flush=True,
                )
                time.sleep(backoff)
            else:
                if spinner:
                    spinner.stop()
                raise SystemExit(
                    f"Cannot reach Ollama at {host} after {retries} retries ({e}).\n"
                    "Start it with `ollama serve` and pull a model with `ollama pull`."
                )
    else:
        if spinner:
            spinner.stop()
        raise SystemExit(
            f"Cannot reach Ollama at {host} after {retries} retries ({last_error}).\n"
            "Start it with `ollama serve` and pull a model with `ollama pull`."
        )

    if not stream:
        data = json.loads(resp.read().decode("utf-8"))
        msg = data.get("message", {})
        _SESSION_TOKENS["prompt"] += int(data.get("prompt_eval_count") or 0)
        _SESSION_TOKENS["completion"] += int(data.get("eval_count") or 0)
        tcs = []
        for tc in msg.get("tool_calls") or []:
            func = tc.get("function", {})
            cargs = func.get("arguments", {})
            if isinstance(cargs, str):
                try:
                    cargs = json.loads(cargs)
                except json.JSONDecodeError:
                    cargs = {}
            if not isinstance(cargs, dict):
                cargs = {}
            tcs.append({"function": {"name": func.get("name", ""), "arguments": cargs}})
        return {"content": msg.get("content") or "", "tool_calls": tcs}

    content_parts: List[str] = []
    tc_chunks: List[Dict[str, Any]] = []
    first_token = True
    think_started = False
    with resp:
        for line in resp:
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = chunk.get("message") or {}

            # Reasoning tokens (thinking models) stream first, dimmed.
            think_piece = msg.get("thinking")
            if think_piece:
                if not think_started:
                    think_started = True
                    sys.stdout.write("\x1b[2;3m✦ Thinking\n")
                    sys.stdout.flush()
                sys.stdout.write(think_piece)
                sys.stdout.flush()

            piece = msg.get("content")
            if piece:
                if first_token:
                    if spinner:
                        spinner.stop()
                    first_token = False
                    # Close the dim thinking section before the answer.
                    sys.stdout.write("\x1b[0m\n" if think_started else "")
                    sys.stdout.write("\x1b[35m")
                    sys.stdout.flush()
                content_parts.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
            # Accumulate real token counts when the stream finishes.
            if chunk.get("done"):
                _SESSION_TOKENS["prompt"] += int(
                    chunk.get("prompt_eval_count") or 0
                )
                _SESSION_TOKENS["completion"] += int(
                    chunk.get("eval_count") or 0
                )
            tc_chunks.extend(msg.get("tool_calls") or [])

    # Thinking streamed but no answer content followed (e.g. tool-call-only
    # round): close the dim section so later output isn't italicized.
    if think_started and first_token:
        sys.stdout.write("\x1b[0m\n")
        sys.stdout.flush()

    if spinner:
        spinner.stop()

    content = "".join(content_parts)
    if content:
        sys.stdout.write("\x1b[0m\n")
        sys.stdout.flush()
    return {"content": content, "tool_calls": _merge_tool_calls(tc_chunks)}


def generate(
    host: str,
    model: str,
    messages: List[Dict[str, Any]],
    args: argparse.Namespace,
    stream: bool = True,
    schemas: Optional[List[Dict[str, Any]]] = None,
    spinner: Optional[ThinkingSpinner] = None,
) -> Dict[str, Any]:
    """One chat turn. Returns {"content": str, "tool_calls": [...]}
    normalized to {"function": {"name", "arguments": dict}}.

    With stream=True, content tokens print to stdout as they arrive.
    Runs the blocking Ollama HTTP call in the thread pool so it can be
    interrupted cleanly (Ctrl+C) and timed out.
    """
    future = _EXECUTOR.submit(
        _generate_blocking, host, model, messages, args, stream, schemas, spinner
    )
    try:
        return future.result(timeout=600)
    except FuturesTimeoutError:
        if spinner:
            spinner.stop()
        future.cancel()
        raise SystemExit("Ollama request timed out after 600s.")


def estimate_tokens(text: str) -> int:
    """Rough token estimate (stdlib-only): ~4 chars per token."""
    return max(1, len(text) // 4)


def message_tokens(m: Dict[str, Any]) -> int:
    """Estimate tokens for a single message (content + role overhead)."""
    content = m.get("content") or ""
    return estimate_tokens(content) + 8  # small per-message overhead


def trim_history(
    messages: List[Dict[str, Any]],
    max_messages: int,
    max_tokens: Optional[int] = None,
) -> None:
    """Drop oldest complete turns (user message + its replies) so the
    history stays under max_messages and/or max_tokens. Only called at
    user-turn boundaries, so tool-call groups are never split."""
    while len(messages) > max_messages or (
        max_tokens is not None
        and sum(message_tokens(m) for m in messages) > max_tokens
    ):
        i = 1  # keep system prompt at index 0
        while i < len(messages) and messages[i].get("role") != "user":
            i += 1
        if i >= len(messages):
            break
        del messages[1:i]


def trim_tool_result(result: str, max_chars: int = 4000) -> str:
    """Trim a tool result to max_chars, keeping head and tail so the model
    sees both the beginning and end of large outputs."""
    if len(result) <= max_chars:
        return result
    half = max_chars // 2
    return (
        result[:half]
        + f"\n... [trimmed {len(result) - max_chars} chars, showing head + tail] ...\n"
        + result[-half:]
    )


def compact_history(
    host: str,
    model: str,
    messages: List[Dict[str, Any]],
    args: argparse.Namespace,
    keep_recent: int = 10,
) -> List[Dict[str, Any]]:
    """Summarize old turns with the model and replace them with a compact
    summary message, keeping the system prompt and the most recent turns.

    Returns the new message list (does not mutate the input).
    """
    # Find a safe split point: 'recent' must start at a user message so
    # tool-call groups are never severed.
    boundary = max(1, len(messages) - keep_recent)
    while boundary < len(messages) and messages[boundary].get("role") != "user":
        boundary += 1
    if boundary <= 1:
        return messages

    old = messages[1:boundary]
    recent = messages[boundary:]

    transcript = "\n".join(
        f"{m.get('role', '?')}: {m.get('content', '')}" for m in old
    )
    prompt = (
        "Summarize the following conversation history in 5-10 bullet points. "
        "Preserve key facts, decisions, file paths, and tool results the "
        "assistant learned. Be concise.\n\n" + transcript
    )

    print_notice("Summarizing older turns to save context...", "info")
    summary = generate(
        host,
        model,
        [{"role": "user", "content": prompt}],
        args,
        stream=False,
    )["content"].strip()

    if not summary:
        print_notice("Summarization failed; dropping oldest turns instead.", "warning")
        return [messages[0]] + recent

    return [
        messages[0],
        {
            "role": "user",
            "content": (
                "[Summary of earlier conversation — older messages were "
                "compacted to save context]\n" + summary
            ),
        },
        {"role": "assistant", "content": "Understood, I have the context."},
    ] + recent


def run_subagent(
    host: str,
    model: str,
    task: str,
    args: argparse.Namespace,
) -> str:
    """Run a self-contained sub-agent on `task` with a fresh context.
    The sub-agent gets all tools except delegate_task (no recursion)."""
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SUBAGENT_SYSTEM},
        {"role": "user", "content": task},
    ]
    schemas = subagent_schemas(args.enable_shell)
    max_rounds = min(args.max_tool_rounds, 6)

    for _ in range(max_rounds):
        result = generate(
            host, model, messages, args, stream=False, schemas=schemas
        )
        content = result["content"]
        tool_calls = result["tool_calls"]
        if not tool_calls:
            return content.strip() or "(sub-agent returned empty answer)"

        messages.append(
            {"role": "assistant", "content": content, "tool_calls": tool_calls}
        )
        for tc in tool_calls:
            func = tc.get("function", {})
            name = func.get("name", "")
            call_args = func.get("arguments", {})
            if isinstance(call_args, str):
                try:
                    call_args = json.loads(call_args)
                except json.JSONDecodeError:
                    call_args = {}
            if not isinstance(call_args, dict):
                call_args = {}
            if name == "run_command" and not args.enable_shell:
                tool_result = (
                    "Error: run_command is disabled in this session."
                )
            else:
                future = _EXECUTOR.submit(run_tool, name, call_args)
                try:
                    tool_result = future.result(timeout=60)
                except FuturesTimeoutError:
                    future.cancel()
                    tool_result = f"Error: tool '{name}' timed out after 60s."
            tool_result = trim_tool_result(tool_result, args.max_tool_result_chars)
            messages.append({"role": "tool", "name": name, "content": tool_result})

    return "(sub-agent stopped: too many tool calls)"


# Tools that modify files — we snapshot the file before/after to show a diff.
_FILE_WRITE_TOOLS = {"write_file", "edit_file", "append_file"}
_DIFF_SNAPSHOT_LIMIT = 200_000


def _read_snapshot(path: str) -> Optional[str]:
    """Read a file for diffing; None if missing/unreadable."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(_DIFF_SNAPSHOT_LIMIT)
    except OSError:
        return None


def _diff_target(call_args: Dict[str, Any]) -> Optional[str]:
    """Resolve the sandbox path a file-writing tool call targets."""
    raw = call_args.get("path")
    if not raw:
        return None
    resolved, err = resolve_path(str(raw))
    return resolved if not err else None


def _print_file_diff(
    name: str,
    call_args: Dict[str, Any],
    before: Optional[str],
    tool_result: str,
) -> None:
    """Print an inline diff after a successful file-writing tool call."""
    if name not in _FILE_WRITE_TOOLS or not tool_result:
        return
    if tool_result.startswith("Error"):
        return
    path = _diff_target(call_args)
    if not path:
        return
    after = _read_snapshot(path)
    if after is None:
        return
    print_file_diff(path, before or "", after)


def agent_turn(
    host: str,
    model: str,
    messages: List[Dict[str, Any]],
    args: argparse.Namespace,
    stream: bool = True,
) -> str:
    """Run the tool-call loop for one user turn, appending all messages.
    Returns the final assistant text."""
    printed_header = False
    for _ in range(args.max_tool_rounds):
        if stream and not printed_header:
            print_assistant_header()
            printed_header = True

        spinner = ThinkingSpinner("Thinking...") if stream else None
        with spinner or nullcontext():
            result = generate(
                host, model, messages, args, stream=stream, spinner=spinner
            )
        content = result["content"]
        tool_calls = result["tool_calls"]

        if not tool_calls:
            messages.append({"role": "assistant", "content": content})
            return content

        messages.append(
            {"role": "assistant", "content": content, "tool_calls": tool_calls}
        )
        printed_header = False

        for tc in tool_calls:
            func = tc.get("function", {})
            name = func.get("name", "")
            call_args = func.get("arguments", {})
            if isinstance(call_args, str):
                try:
                    call_args = json.loads(call_args)
                except json.JSONDecodeError:
                    call_args = {}
            if not isinstance(call_args, dict):
                call_args = {}

            if stream:
                print_tool_call(name, call_args)

            # Snapshot the file before a write so we can diff it after.
            diff_before: Optional[str] = None
            if name in _FILE_WRITE_TOOLS:
                target = _diff_target(call_args)
                if target:
                    diff_before = _read_snapshot(target)

            t0 = time.time()
            if name == "delegate_task":
                task = str(call_args.get("task", ""))
                if stream:
                    print_subagent_start(task)
                tool_result = run_subagent(host, model, task, args)
                elapsed = time.time() - t0
                if len(tool_result) > 8000:
                    tool_result = tool_result[:8000] + "\n... [truncated]"
                if stream:
                    print_subagent_end(tool_result, elapsed)
            elif name == "run_command" and not args.enable_shell:
                tool_result = (
                    "Error: run_command is disabled. "
                    "Restart with --enable-shell to allow it."
                )
                elapsed = time.time() - t0
                if stream:
                    print_tool_result(name, tool_result, elapsed)
            else:
                # Run blocking tool I/O in the thread pool with a timeout.
                future = _EXECUTOR.submit(run_tool, name, call_args)
                try:
                    tool_result = future.result(timeout=60)
                except FuturesTimeoutError:
                    future.cancel()
                    tool_result = f"Error: tool '{name}' timed out after 60s."
                elapsed = time.time() - t0
                if stream:
                    print_tool_result(name, tool_result, elapsed)
                    _print_file_diff(name, call_args, diff_before, tool_result)

            tool_result = trim_tool_result(tool_result, args.max_tool_result_chars)
            messages.append({"role": "tool", "name": name, "content": tool_result})

    stop = "(stopped: too many consecutive tool calls)"
    messages.append({"role": "assistant", "content": stop})
    if stream:
        print_notice(stop, "warning")
    return stop


def openai_to_ollama(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert OpenAI chat messages to Ollama /api/chat format."""
    out = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        images = []
        if isinstance(content, list):
            texts = []
            for part in content:
                ptype = part.get("type")
                if ptype == "text":
                    texts.append(part.get("text", ""))
                elif ptype == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if ";base64," in url:
                        images.append(url.split(";base64,", 1)[1])
            content = "\n".join(texts)
        msg: Dict[str, Any] = {
            "role": role,
            "content": content if content is not None else "",
        }
        if images:
            msg["images"] = images
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                f = tc.get("function", {})
                a = f.get("arguments", "{}")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except json.JSONDecodeError:
                        a = {}
                if not isinstance(a, dict):
                    a = {}
                tcs.append({"function": {"name": f.get("name", ""), "arguments": a}})
            msg["tool_calls"] = tcs
        if role == "tool":
            msg["name"] = m.get("name") or "tool"
        out.append(msg)
    return out


def ollama_tc_to_openai(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, tc in enumerate(tool_calls):
        f = tc.get("function", {})
        out.append(
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {
                    "name": f.get("name", ""),
                    "arguments": json.dumps(f.get("arguments", {})),
                },
            }
        )
    return out


def run_server(args: argparse.Namespace) -> None:
    """OpenAI-compatible HTTP server wrapping the agent."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": args.model,
                                "object": "model",
                                "created": 0,
                                "owned_by": "ollama",
                            }
                        ],
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._send(400, {"error": "invalid JSON"})
                return

            req_messages = openai_to_ollama(body.get("messages", []))
            if not any(m.get("role") == "system" for m in req_messages):
                req_messages.insert(
                    0, {"role": "system", "content": build_system_prompt(args.system)}
                )
            else:
                for m in req_messages:
                    if m.get("role") == "system":
                        m["content"] = build_system_prompt(str(m.get("content", "")))
                        break

            messages = req_messages
            agent_turn(args.host, args.model, messages, args, stream=False)

            final = messages[-1]
            content = final.get("content") or ""
            had_tools = any(m.get("role") == "tool" for m in messages)

            msg: Dict[str, Any] = {"role": "assistant", "content": content}
            finish = "stop"
            # If the run stopped early due to tool rounds, surface the calls
            # isn't tracked here; tool use is executed internally.
            self._send(
                200,
                {
                    "id": f"chatcmpl-{int(datetime.now().timestamp())}",
                    "object": "chat.completion",
                    "created": int(datetime.now().timestamp()),
                    "model": body.get("model", args.model),
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish,
                        }
                    ],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                },
            )

        def log_message(self, fmt, *a):  # quieter logs
            sys.stderr.write("[serve] " + fmt % a + "\n")

    server = ThreadingHTTPServer(("0.0.0.0", args.serve), Handler)
    print(f"OpenAI-compatible API listening on http://0.0.0.0:{args.serve}")
    print(f"  POST /v1/chat/completions   GET /v1/models   GET /health")
    print("Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description="OrionAgent — Local Ollama agent with tool calling")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    p.add_argument("--host", default=DEFAULT_HOST, help="Ollama server URL")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument(
        "--num-ctx",
        type=int,
        default=8192,
        help="Context window size sent to Ollama (default 8192; "
        "lower = less KV-cache memory on iGPU)",
    )
    p.add_argument(
        "--max-history",
        type=int,
        default=40,
        help="Max messages kept in conversation history (oldest turns "
        "are dropped; default 40)",
    )
    p.add_argument(
        "--max-history-tokens",
        type=int,
        default=None,
        help="Max estimated tokens kept in conversation history "
        "(oldest turns are dropped to stay under this; default None = "
        "no token cap, only --max-history applies)",
    )
    p.add_argument(
        "--max-tool-rounds",
        type=int,
        default=8,
        help="Max consecutive tool-call rounds per user message",
    )
    p.add_argument(
        "--max-tool-result-chars",
        type=int,
        default=4000,
        help="Max characters per tool result kept in conversation history "
        "(larger outputs are head/tail trimmed; default 4000)",
    )
    p.add_argument(
        "--retry-attempts",
        type=int,
        default=3,
        help="Number of retries with exponential backoff for Ollama API "
        "connection errors (default 3; 0 = no retries)",
    )
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--greedy", action="store_true", help="Greedy decoding (deterministic)")
    p.add_argument(
        "--keep-alive",
        default="30m",
        help="How long Ollama keeps the model loaded after last use "
        "(e.g. 30m, 1h, -1 for forever; default 30m)",
    )
    p.add_argument("--system", default=SYSTEM_PROMPT, help="System prompt")
    p.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Request reasoning from thinking-capable models "
        "(default: on; use --no-think to disable)",
    )
    p.add_argument(
        "--enable-shell",
        action="store_true",
        help="Expose the run_command tool (model can execute shell commands "
        "on this machine — use with caution)",
    )
    p.add_argument(
        "--sandbox",
        default=".",
        metavar="DIR",
        help="Directory the agent's file tools are allowed to touch "
        "(default: current directory). The model cannot read or write "
        "files outside this root.",
    )
    p.add_argument(
        "--serve",
        type=int,
        default=None,
        metavar="PORT",
        help="Run as an OpenAI-compatible API server on this port instead "
        "of the interactive chat",
    )
    args = p.parse_args()

    check_server(args.host, args.model)

    # Confine the agent's file tools to the sandbox directory.
    sandbox_dir = set_sandbox_root(args.sandbox)

    if args.serve is not None:
        run_server(args)
        return

    system_prompt = build_system_prompt(args.system)
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    pending_images: List[str] = []

    schemas = effective_schemas(args.enable_shell)
    prompt_session = init_prompt_session(
        SESSIONS_DIR, command_names=[name for name in COMMANDS]
    )

    # Shared state handed to every slash-command handler. Handlers mutate
    # `messages` and `pending_images` in place, so the same list objects are
    # used everywhere (no rebinding).
    cmd_ctx = CommandContext(
        messages,
        args,
        pending_images,
        sessions_dir=SESSIONS_DIR,
        memory_path=MEMORY_PATH,
        save_session=save_session,
        session_path=session_path,
        ensure_sessions_dir=ensure_sessions_dir,
        is_valid_image=is_valid_image,
        load_memory=load_memory,
        clear_memory_cache=clear_memory_cache,
        build_system_prompt=build_system_prompt,
        compact_history=compact_history,
        effective_schemas=effective_schemas,
        message_tokens=message_tokens,
        session_tokens=_SESSION_TOKENS,
    )

    def handle_input(user_input: str) -> bool:
        if not user_input:
            return True
        # Anything starting with "/" is a command — it is dispatched to the
        # registry in commands.py and NEVER forwarded to the model.
        if user_input.startswith("/"):
            return dispatch_command(user_input, cmd_ctx)

        user_msg: Dict[str, Any] = {"role": "user", "content": user_input}
        if pending_images:
            # Copy the list: the message keeps its own snapshot of the images.
            user_msg["images"] = list(pending_images)
            pending_images.clear()
        messages.append(user_msg)
        max_tokens = getattr(args, "max_history_tokens", None)
        trim_history(messages, args.max_history, max_tokens)
        agent_turn(args.host, args.model, messages, args)
        return True

    if prompt_session is not None:
        try:
            run_bottom_prompt(
                handle_input,
                title=f"OrionAgent — {args.model}",
                preamble=lambda: (
                    print_banner(
                        args.model,
                        args.host,
                        args.num_ctx,
                        len(schemas),
                        args.enable_shell,
                    ),
                    print_notice(f"File tools sandboxed to: {sandbox_dir}", "info"),
                ),
            )
        except KeyboardInterrupt:
            print_notice("Goodbye!", "info")
    else:
        print_banner(
            args.model,
            args.host,
            args.num_ctx,
            len(schemas),
            args.enable_shell,
        )
        print_notice(f"File tools sandboxed to: {sandbox_dir}", "info")
        while True:
            try:
                user_input = get_user_input(prompt_session)
            except (EOFError, KeyboardInterrupt):
                print_notice("Goodbye!", "info")
                break
            if not handle_input(user_input):
                break


if __name__ == "__main__":
    main()