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
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Dict, List

from tools import TOOL_FUNCTIONS, TOOL_SCHEMAS, run_tool


def effective_schemas(enable_shell: bool) -> List[Dict[str, Any]]:
    """Tool schemas visible to the model. run_command is hidden unless
    the user explicitly opts in with --enable-shell."""
    if enable_shell:
        return TOOL_SCHEMAS
    return [
        s for s in TOOL_SCHEMAS if s["function"]["name"] != "run_command"
    ]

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
) -> Dict[str, Any]:
    """One streamed chat turn. Returns {"content": str, "tool_calls": [...]}.

    Streams content tokens to stdout as they arrive. Tool calls are
    accumulated and normalized to {"function": {"name", "arguments": dict}}.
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
        "tools": effective_schemas(args.enable_shell),
        "stream": True,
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
    args = p.parse_args()

    check_server(args.host, args.model)

    system_prompt = build_system_prompt(args.system)
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    print(f"\nAgent ready. Model: {args.model} @ {args.host}")
    print(
        "Commands: /exit or /quit to stop, /clear to reset history, "
        "/compact to summarize old turns, /remember <fact>, /memory, "
        "/forget, /save [file], /load <file>, /new, /sessions, /tools\n"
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

        messages.append({"role": "user", "content": user_input})
        trim_history(messages, args.max_history)

        for _ in range(args.max_tool_rounds):
            print("Assistant: ", end="", flush=True)
            result = generate(args.host, args.model, messages, args)
            content = result["content"]
            tool_calls = result["tool_calls"]

            if not tool_calls:
                messages.append({"role": "assistant", "content": content})
                print()
                break

            # Append the assistant turn verbatim (Ollama expects the
            # tool_calls field preserved in history).
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                }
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
                    result = (
                        "Error: run_command is disabled. "
                        "Restart with --enable-shell to allow it."
                    )
                else:
                    result = run_tool(name, call_args)
                print(f"  [tool] {name}({json.dumps(call_args)})")
                messages.append({"role": "tool", "name": name, "content": result})
        else:
            print("Assistant: (stopped: too many consecutive tool calls)\n")
            messages.append(
                {"role": "assistant", "content": "(stopped: too many tool calls)"}
            )


if __name__ == "__main__":
    main()
