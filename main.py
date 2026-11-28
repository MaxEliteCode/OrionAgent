"""Fully local conversational AI agent powered by Ollama.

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
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Dict, List, Optional

from tools import TOOL_FUNCTIONS, TOOL_SCHEMAS, run_tool


def effective_schemas(enable_shell: bool) -> List[Dict[str, Any]]:
    """Tool schemas visible to the model. run_command is hidden unless
    the user explicitly opts in with --enable-shell."""
    if enable_shell:
        return TOOL_SCHEMAS
    return [
        s for s in TOOL_SCHEMAS if s["function"]["name"] != "run_command"
    ]


def subagent_schemas(enable_shell: bool) -> List[Dict[str, Any]]:
    """Schemas for sub-agents: same tools but no delegate_task (prevents
    recursive spawning)."""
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

DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_HOST = "http://localhost:11434"
MEMORY_PATH = os.path.expanduser("~/.ia_memory")

SYSTEM_PROMPT = (
    "You are a helpful local AI assistant with access to tools that can read "
    "and write files, search folders, and compute. Use the provided tools "
    "when they help answer the user's request. After receiving a tool result, "
    "continue the conversation naturally."
)


def load_memory() -> str:
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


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


def generate(
    host: str,
    model: str,
    messages: List[Dict[str, Any]],
    args: argparse.Namespace,
    stream: bool = True,
    schemas: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """One chat turn. Returns {"content": str, "tool_calls": [...]}
    normalized to {"function": {"name", "arguments": dict}}.

    With stream=True, content tokens print to stdout as they arrive.
    """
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
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.URLError as e:
        raise SystemExit(
            f"Cannot reach Ollama at {host} ({e}).\n"
            "Start it with `ollama serve` and pull a model with `ollama pull`."
        )

    if not stream:
        data = json.loads(resp.read().decode("utf-8"))
        msg = data.get("message", {})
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
            piece = msg.get("content")
            if piece:
                content_parts.append(piece)
                print(piece, end="", flush=True)
            tc_chunks.extend(msg.get("tool_calls") or [])

    content = "".join(content_parts)
    if content:
        print()  # newline after streamed content
    return {"content": content, "tool_calls": _merge_tool_calls(tc_chunks)}


def trim_history(messages: List[Dict[str, Any]], max_messages: int) -> None:
    """Drop oldest complete turns (user message + its replies) so the
    history stays under max_messages. Only called at user-turn boundaries,
    so tool-call groups are never split."""
    while len(messages) > max_messages:
        i = 1  # keep system prompt at index 0
        while i < len(messages) and messages[i].get("role") != "user":
            i += 1
        if i >= len(messages):
            break
        del messages[1:i]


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

    print("  [compact] summarizing older turns...", flush=True)
    summary = generate(
        host,
        model,
        [{"role": "user", "content": prompt}],
        args,
    )["content"].strip()

    if not summary:
        print("  [compact] summarization failed; dropping oldest turns instead")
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
                tool_result = run_tool(name, call_args)
            messages.append({"role": "tool", "name": name, "content": tool_result})

    return "(sub-agent stopped: too many tool calls)"


def agent_turn(
    host: str,
    model: str,
    messages: List[Dict[str, Any]],
    args: argparse.Namespace,
    stream: bool = True,
) -> str:
    """Run the tool-call loop for one user turn, appending all messages.
    Returns the final assistant text."""
    for _ in range(args.max_tool_rounds):
        if stream:
            print("Assistant: ", end="", flush=True)
        result = generate(host, model, messages, args, stream=stream)
        content = result["content"]
        tool_calls = result["tool_calls"]

        if not tool_calls:
            messages.append({"role": "assistant", "content": content})
            if stream:
                print()
            return content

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

            if name == "delegate_task":
                task = str(call_args.get("task", ""))
                if stream:
                    print(f"  [subagent] {task[:100]}", flush=True)
                tool_result = run_subagent(host, model, task, args)
                if len(tool_result) > 8000:
                    tool_result = tool_result[:8000] + "\n... [truncated]"
            elif name == "run_command" and not args.enable_shell:
                tool_result = (
                    "Error: run_command is disabled. "
                    "Restart with --enable-shell to allow it."
                )
            else:
                tool_result = run_tool(name, call_args)
            if stream:
                print(f"  [tool] {name}({json.dumps(call_args)})")
            messages.append({"role": "tool", "name": name, "content": tool_result})

    stop = "(stopped: too many consecutive tool calls)"
    messages.append({"role": "assistant", "content": stop})
    if stream:
        print(f"Assistant: {stop}\n")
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
    p = argparse.ArgumentParser(description="Local Ollama agent with tool calling")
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
        "--max-tool-rounds",
        type=int,
        default=8,
        help="Max consecutive tool-call rounds per user message",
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
        "--enable-shell",
        action="store_true",
        help="Expose the run_command tool (model can execute shell commands "
        "on this machine — use with caution)",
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

    if args.serve is not None:
        run_server(args)
        return

    system_prompt = build_system_prompt(args.system)
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    pending_images: List[str] = []

    print(f"\nAgent ready. Model: {args.model} @ {args.host}")
    print(
        "Commands: /exit or /quit to stop, /clear to reset history, "
        "/compact to summarize old turns, /remember <fact>, /memory, "
        "/forget, /save [file], /load <file>, /new, /sessions, /image <path>, "
        "/remind <min> <text>, /tools\n"
    )

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input == "/clear":
            messages = [{"role": "system", "content": build_system_prompt(args.system)}]
            print("History cleared.\n")
            continue
        if user_input == "/compact":
            old_len = len(messages)
            messages = compact_history(args.host, args.model, messages, args)
            if len(messages) < old_len:
                print(f"Compacted {old_len} -> {len(messages)} messages.\n")
            else:
                print("Nothing to compact (history is short).\n")
            continue
        if user_input.startswith("/remember"):
            fact = user_input[len("/remember"):].strip()
            if not fact:
                print("Usage: /remember <fact to remember>\n")
                continue
            try:
                with open(MEMORY_PATH, "a", encoding="utf-8") as f:
                    f.write(f"- {fact}\n")
            except OSError as e:
                print(f"Error writing memory: {e}\n")
                continue
            messages[0]["content"] = build_system_prompt(args.system)
            print(f"Remembered: {fact}\n")
            continue
        if user_input == "/memory":
            mem = load_memory()
            print(mem if mem else "(memory is empty)")
            print()
            continue
        if user_input == "/forget":
            try:
                os.remove(MEMORY_PATH)
            except OSError:
                pass
            messages[0]["content"] = build_system_prompt(args.system)
            print("Memory cleared.\n")
            continue
        if user_input == "/new":
            messages = [{"role": "system", "content": build_system_prompt(args.system)}]
            print("New session started.\n")
            continue
        if user_input == "/sessions":
            import glob as _glob

            files = sorted(_glob.glob("chat-*.txt"))
            if files:
                for f in files:
                    print(f"  {f}")
            else:
                print("  (no saved sessions in current directory)")
            print()
            continue
        if user_input.startswith("/load"):
            parts = user_input.split(None, 1)
            if len(parts) < 2:
                print("Usage: /load <file>\n")
                continue
            path = os.path.expanduser(parts[1].strip())
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            except OSError as e:
                print(f"Error loading {path}: {e}\n")
                continue
            loaded = [{"role": "system", "content": build_system_prompt(args.system)}]
            cur_role, cur_lines = None, []
            marker = re.compile(r"^(USER|ASSISTANT|TOOL|SYSTEM): ?(.*)$")

            def flush():
                if cur_role:
                    loaded.append(
                        {"role": cur_role.lower(), "content": "\n".join(cur_lines).strip()}
                    )

            for line in text.splitlines():
                m = marker.match(line)
                if m:
                    flush()
                    cur_role, cur_lines = m.group(1), [m.group(2)]
                elif cur_role is not None:
                    cur_lines.append(line)
            flush()
            messages = loaded if len(loaded) > 1 else messages
            print(f"Loaded {len(loaded) - 1} messages from {path}\n")
            continue
        if user_input == "/save" or user_input.startswith("/save "):
            path = user_input[5:].strip() or (
                "chat-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".txt"
            )
            try:
                with open(path, "w", encoding="utf-8") as f:
                    for m in messages[1:]:
                        role = m.get("role", "?")
                        content = m.get("content") or ""
                        f.write(f"{role.upper()}: {content}\n\n")
                print(f"Saved {len(messages) - 1} messages to {path}\n")
            except OSError as e:
                print(f"Error saving: {e}\n")
            continue
        if user_input == "/tools":
            print("Available tools:")
            for name in sorted(TOOL_FUNCTIONS):
                print(f"  - {name}")
            print()
            continue

        if user_input.startswith("/image"):
            parts = user_input.split(None, 1)
            if len(parts) < 2:
                print("Usage: /image <path> — attaches image to your next message\n")
                continue
            path = os.path.expanduser(parts[1].strip())
            try:
                if os.path.getsize(path) > 20 * 1024 * 1024:
                    print("Image too large (max 20 MB)\n")
                    continue
                with open(path, "rb") as f:
                    pending_images.append(base64.b64encode(f.read()).decode("ascii"))
                print(f"Image attached ({len(pending_images)} pending). "
                      "Requires a vision model (e.g. qwen2.5vl:3b).\n")
            except OSError as e:
                print(f"Error reading image: {e}\n")
            continue
        if user_input.startswith("/remind"):
            m = re.match(r"^/remind\s+(\d+(?:\.\d+)?)\s+(.+)$", user_input)
            if not m:
                print("Usage: /remind <minutes> <text>\n")
                continue
            minutes, text = float(m.group(1)), m.group(2)

            def fire(t=text):
                print(f"\n*** Reminder: {t} ***\n", flush=True)

            threading.Timer(minutes * 60, fire).start()
            print(f"Reminder set for {minutes} minute(s).\n")
            continue

        user_msg: Dict[str, Any] = {"role": "user", "content": user_input}
        if pending_images:
            user_msg["images"] = pending_images
            pending_images = []
        messages.append(user_msg)
        trim_history(messages, args.max_history)
        agent_turn(args.host, args.model, messages, args)


if __name__ == "__main__":
    main()
