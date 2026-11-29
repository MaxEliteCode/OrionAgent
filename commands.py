"""Slash-command system for OrionAgent.

Design overview
---------------
* ``COMMANDS`` is a registry: command name -> {"fn", "desc", "example", "hidden"}.
* The ``@command`` decorator registers a handler function in one line, so
  adding a new command later only requires writing the function and
  decorating it — no changes to the dispatch logic.
* ``dispatch_command(text, ctx)`` is the single entry point called by the
  main loop. It returns True to keep the session going, False to exit.
* ``CommandContext`` carries the shared mutable state (message history,
  argparse args, pending images) plus helper functions injected by main.py.
  Handlers MUST mutate ``ctx.messages`` / ``ctx.pending_images`` in place
  (e.g. ``ctx.messages[:] = new_list``) — never rebind them — because the
  rest of the program holds references to the same list objects.

Handlers never see raw "\n"-separated args; they receive the text after the
command name as a single string and parse it themselves.
"""

import base64
import json
import os
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from ui import (
    print_help_table,
    print_memory_panel,
    print_notice,
    print_sessions_table,
    print_status_card,
    print_tools_table,
    set_terminal_title,
)


# ---------------------------------------------------------------------------
# Command registry
# ---------------------------------------------------------------------------

# name -> {"fn": handler, "desc": one-line help, "example": usage example,
#          "hidden": skip in /help (used for aliases)}
COMMANDS: Dict[str, Dict[str, Any]] = {}


def command(name: str, desc: str, example: str = "", hidden: bool = False):
    """Decorator that registers a slash-command handler.

    Usage::

        @command("/model", "Show or switch the model", "/model qwen2.5:7b")
        def cmd_model(ctx, arg):
            ...
            return True   # True = keep chatting, False = exit program
    """

    def decorator(fn: Callable[["CommandContext", str], bool]):
        COMMANDS[name] = {
            "fn": fn,
            "desc": desc,
            "example": example or name,
            "hidden": hidden,
        }
        return fn

    return decorator


def command_help_rows() -> List[tuple]:
    """Return (command, description, example) rows for /help, in
    registration order, skipping hidden aliases."""
    return [
        (name, entry["desc"], entry["example"])
        for name, entry in COMMANDS.items()
        if not entry["hidden"]
    ]


def dispatch_command(user_input: str, ctx: "CommandContext") -> bool:
    """Route a "/..." input line to its registered handler.

    Returns True to continue the session, False to exit.
    Unknown commands print an error instead of reaching the model.
    """
    parts = user_input.split(None, 1)
    name = parts[0]
    arg = parts[1] if len(parts) > 1 else ""

    entry = COMMANDS.get(name)
    if entry is None:
        # Never forward slash input to the LLM.
        print_notice(f"Unknown command: {name}. Type /help for a list.", "warning")
        return True
    return bool(entry["fn"](ctx, arg))


# ---------------------------------------------------------------------------
# Shared context
# ---------------------------------------------------------------------------


class CommandContext:
    """State and helpers shared by all command handlers.

    ``messages`` and ``pending_images`` are the *live* lists owned by the
    main loop — handlers must mutate them in place.

    Every extra keyword argument becomes an attribute, so main.py can inject
    whatever helpers a handler needs without commands.py importing main.py
    (which would be a circular import).
    """

    def __init__(
        self,
        messages: List[Dict[str, Any]],
        args: Any,
        pending_images: List[str],
        **helpers: Any,
    ):
        self.messages = messages
        self.args = args
        self.pending_images = pending_images
        for key, value in helpers.items():
            setattr(self, key, value)

    # -- small conveniences used by several handlers --

    def reset_history(self) -> None:
        """Wipe the conversation but keep a fresh system prompt."""
        system = {
            "role": "system",
            "content": self.build_system_prompt(self.args.system),
        }
        self.messages[:] = [system]


# ---------------------------------------------------------------------------
# Helpers local to commands
# ---------------------------------------------------------------------------


def _list_local_models(host: str) -> Optional[List[str]]:
    """Return names of models installed in the local Ollama server.

    Returns None if the server can't be reached.
    """
    req = urllib.request.Request(f"{host}/api/tags")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return None
    return [m.get("name", "") for m in tags.get("models", []) if m.get("name")]


def _match_model(installed: List[str], wanted: str) -> Optional[str]:
    """Find `wanted` in the installed model list.

    Accepts an exact name ("qwen2.5:3b") or a bare family name
    ("qwen2.5"), mirroring the lenient check used at startup.
    """
    for name in installed:
        if name == wanted:
            return name
    for name in installed:
        if name.split(":")[0] == wanted.split(":")[0]:
            return name
    return None


def _parse_session_text(text: str) -> List[Dict[str, Any]]:
    """Parse a saved session .txt back into message dicts.

    Session files store lines like ``USER: ...`` / ``ASSISTANT: ...``;
    multi-line bodies continue until the next marker.
    """
    messages: List[Dict[str, Any]] = []
    cur_role: Optional[str] = None
    cur_lines: List[str] = []
    marker = re.compile(r"^(USER|ASSISTANT|TOOL|SYSTEM): ?(.*)$")

    def flush() -> None:
        if cur_role:
            messages.append(
                {
                    "role": cur_role.lower(),
                    "content": "\n".join(cur_lines).strip(),
                }
            )

    for line in text.splitlines():
        m = marker.match(line)
        if m:
            flush()
            cur_role, cur_lines = m.group(1), [m.group(2)]
        elif cur_role is not None:
            cur_lines.append(line)
    flush()
    return messages


def _load_session_into(ctx: CommandContext, path: str, label: str) -> bool:
    """Read a session file and replace ctx.messages with its contents."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        print_notice(f"Error loading {path}: {e}", "error")
        return True

    parsed = _parse_session_text(text)
    loaded = [
        {"role": "system", "content": ctx.build_system_prompt(ctx.args.system)}
    ] + parsed
    if len(loaded) > 1:
        ctx.messages[:] = loaded
        print_notice(f"Resumed {len(parsed)} messages from {label}", "success")
    else:
        print_notice(f"Session file was empty: {label}", "warning")
    return True


# ---------------------------------------------------------------------------
# Command handlers
# Each returns True (keep going) or False (exit the program).
# ---------------------------------------------------------------------------


@command("/help", "Show this interactive command guide", "/help")
@command("/?", "Alias for /help", "/?", hidden=True)
def cmd_help(ctx: CommandContext, arg: str) -> bool:
    print_help_table(command_help_rows())
    return True


@command("/status", "Display current session stats, model & context usage", "/status")
def cmd_status(ctx: CommandContext, arg: str) -> bool:
    memory_count = len(
        [x for x in ctx.load_memory().splitlines() if x.strip()]
    )
    print_status_card(
        ctx.args.model,
        ctx.args.host,
        ctx.args.num_ctx,
        ctx.messages,
        memory_count,
        ctx.args.enable_shell,
        len(ctx.pending_images),
    )
    return True


@command("/usage", "Show token usage: context fill and session totals",
         "/usage")
def cmd_usage(ctx: CommandContext, arg: str) -> bool:
    # Estimated tokens currently in the conversation (sent to the model).
    ctx_tokens = sum(ctx.message_tokens(m) for m in ctx.messages)
    max_ctx = int(getattr(ctx.args, "num_ctx", 0) or 0)
    pct = (ctx_tokens / max_ctx * 100) if max_ctx else 0.0

    # Actual tokens reported by Ollama, accumulated over the session.
    totals = ctx.session_tokens
    prompt_tok = int(totals.get("prompt", 0))
    completion_tok = int(totals.get("completion", 0))

    print_notice("Token usage", "info")
    ctx_line = f"  Context: {ctx_tokens:,} / {max_ctx:,} tokens ({pct:.0f}%)"
    if pct >= 90:
        ctx_line += "  — nearly full, consider /compact"
    print(ctx_line)
    print(f"  Messages: {len(ctx.messages)} total "
          f"({len(ctx.messages) - 1} in history)")
    print(f"  Session totals (Ollama-reported): "
          f"{prompt_tok:,} prompt · {completion_tok:,} completion")
    return True


@command("/think", "Toggle model reasoning (thinking) on/off", "/think")
def cmd_think(ctx: CommandContext, arg: str) -> bool:
    ctx.args.think = not bool(getattr(ctx.args, "think", True))
    state = "enabled" if ctx.args.think else "disabled"
    print_notice(f"Thinking {state} for this session.", "info")
    return True


@command("/model", "Show or switch the active model", "/model qwen2.5:7b")
def cmd_model(ctx: CommandContext, arg: str) -> bool:
    wanted = arg.strip()
    if not wanted:
        print_notice(f"Active model: {ctx.args.model}", "info")
        return True

    installed = _list_local_models(ctx.args.host)
    if installed is None:
        print_notice(
            f"Cannot reach Ollama at {ctx.args.host} to list models.", "error"
        )
        return True
    if not installed:
        print_notice("No models installed in Ollama yet.", "warning")
        return True

    match = _match_model(installed, wanted)
    if match is None:
        print_notice(
            f"Unknown model '{wanted}'. Installed: {', '.join(installed)}",
            "error",
        )
        return True

    ctx.args.model = match
    # Refresh the terminal title so it shows the new model name.
    set_terminal_title(f"OrionAgent — {match}")
    print_notice(f"Model switched to {match} for this session.", "success")
    return True


@command("/tools", "List all available agent tools and schemas", "/tools")
def cmd_tools(ctx: CommandContext, arg: str) -> bool:
    print_tools_table(ctx.effective_schemas(ctx.args.enable_shell))
    return True


@command("/clear", "Clear conversation history (asks for confirmation)", "/clear")
def cmd_clear(ctx: CommandContext, arg: str) -> bool:
    choice = arg.strip().lower()
    if not choice:
        # Step 1: warn and explain how to confirm. We can't prompt for
        # y/n here because the input line was already consumed.
        count = max(0, len(ctx.messages) - 1)
        print_notice(
            f"This will wipe {count} message(s). "
            "Type /clear confirm to proceed (session auto-saved).",
            "warning",
        )
        return True
    if choice == "confirm":
        ctx.save_session(
            ctx.messages,
            "cleared-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".txt",
        )
        ctx.reset_history()
        print_notice("History cleared (previous session auto-saved).", "success")
        return True
    print_notice("Usage: /clear  or  /clear confirm", "warning")
    return True


@command("/new", "Start a brand new conversation session", "/new")
def cmd_new(ctx: CommandContext, arg: str) -> bool:
    ctx.save_session(
        ctx.messages,
        "ended-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".txt",
    )
    ctx.reset_history()
    print_notice("New session started (previous session auto-saved).", "success")
    return True


@command("/compact", "Summarize older turns to free up context window", "/compact")
def cmd_compact(ctx: CommandContext, arg: str) -> bool:
    old_len = len(ctx.messages)
    compacted = ctx.compact_history(
        ctx.args.host, ctx.args.model, ctx.messages, ctx.args
    )
    # compact_history returns a new list; adopt it in place.
    ctx.messages[:] = compacted
    if len(ctx.messages) < old_len:
        print_notice(
            f"Compacted {old_len} -> {len(ctx.messages)} messages.", "success"
        )
    else:
        print_notice("Nothing to compact (history is short).", "info")
    return True


@command("/remember", "Save a fact to long-term persistent memory",
         "/remember user prefers dark mode")
def cmd_remember(ctx: CommandContext, arg: str) -> bool:
    fact = arg.strip()
    if not fact:
        print_notice("Usage: /remember <fact to remember>", "warning")
        return True
    try:
        with open(ctx.memory_path, "a", encoding="utf-8") as f:
            f.write(f"- {fact}\n")
    except OSError as e:
        print_notice(f"Error writing memory: {e}", "error")
        return True
    ctx.clear_memory_cache()
    # Rebuild the system prompt so the new fact is included immediately.
    ctx.messages[0]["content"] = ctx.build_system_prompt(ctx.args.system)
    print_notice(f"Remembered: {fact}", "success")
    return True


@command("/memory", "View all remembered facts in persistent memory", "/memory")
def cmd_memory(ctx: CommandContext, arg: str) -> bool:
    print_memory_panel(ctx.load_memory())
    return True


@command("/forget", "Clear long-term persistent memory", "/forget")
def cmd_forget(ctx: CommandContext, arg: str) -> bool:
    try:
        os.remove(ctx.memory_path)
    except OSError:
        pass
    ctx.clear_memory_cache()
    ctx.messages[0]["content"] = ctx.build_system_prompt(ctx.args.system)
    print_notice("Memory cleared.", "success")
    return True


@command("/save", "Save conversation transcript to file", "/save my_notes.txt")
def cmd_save(ctx: CommandContext, arg: str) -> bool:
    given = arg.strip()
    ctx.ensure_sessions_dir()
    if not given:
        name = "session-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".txt"
        path = ctx.session_path(name)
    elif os.path.isabs(given) or os.path.dirname(given):
        path = os.path.expanduser(given)
    else:
        path = ctx.session_path(given)

    try:
        with open(path, "w", encoding="utf-8") as f:
            for m in ctx.messages[1:]:
                role = m.get("role", "?")
                content = m.get("content") or ""
                f.write(f"{role.upper()}: {content}\n\n")
        print_notice(
            f"Saved {len(ctx.messages) - 1} messages to {path}", "success"
        )
    except OSError as e:
        print_notice(f"Error saving: {e}", "error")
    return True


@command("/load", "Load a conversation transcript from file",
         "/load session.txt")
def cmd_load(ctx: CommandContext, arg: str) -> bool:
    path = arg.strip()
    if not path:
        print_notice("Usage: /load <file>", "warning")
        return True
    path = os.path.expanduser(path)
    return _load_session_into(ctx, path, path)


@command("/sessions", "List all saved sessions", "/sessions")
def cmd_sessions(ctx: CommandContext, arg: str) -> bool:
    print_sessions_table(ctx.sessions_dir)
    return True


@command("/resume", "List saved sessions or resume one by number/name",
         "/resume 2")
def cmd_resume(ctx: CommandContext, arg: str) -> bool:
    files = _session_files_for(ctx)
    if not files:
        print_notice("No saved sessions yet. Use /save first.", "info")
        return True

    choice = arg.strip()
    if not choice:
        # No argument: show a numbered picker; user replies /resume <n>.
        print_notice("Saved sessions (newest first):", "info")
        for i, name in enumerate(files, 1):
            print(f"  {i:>3}. {name}")
        print_notice("Resume one with: /resume <number> or /resume <filename>", "info")
        return True

    path = None
    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(files):
            path = ctx.session_path(files[idx - 1])
        else:
            print_notice(f"No session #{idx} (have {len(files)}).", "warning")
            return True
    else:
        name = choice if choice.endswith(".txt") else choice + ".txt"
        candidate = ctx.session_path(name)
        if os.path.isfile(candidate):
            path = candidate
        else:
            print_notice(f"Error: session not found: {candidate}", "error")
            return True

    return _load_session_into(ctx, path, os.path.basename(path))


def _session_files_for(ctx: CommandContext) -> List[str]:
    """Session filenames inside ctx.sessions_dir, newest first."""
    try:
        files = [
            f
            for f in os.listdir(ctx.sessions_dir)
            if f.endswith(".txt")
        ]
    except OSError:
        return []
    return sorted(files, reverse=True)


@command("/image", "Attach an image for vision-capable models",
         "/image screenshot.png")
def cmd_image(ctx: CommandContext, arg: str) -> bool:
    path = arg.strip()
    if not path:
        print_notice(
            "Usage: /image <path> — attaches image to your next message",
            "warning",
        )
        return True
    path = os.path.expanduser(path)
    try:
        if os.path.getsize(path) > 20 * 1024 * 1024:
            print_notice("Image too large (max 20 MB)", "error")
            return True
        ok, fmt = ctx.is_valid_image(path)
        if not ok:
            print_notice(
                f"Error: '{path}' is not a supported image file "
                "(PNG, JPEG, GIF, BMP, WebP).",
                "error",
            )
            return True
        with open(path, "rb") as f:
            ctx.pending_images.append(
                base64.b64encode(f.read()).decode("ascii")
            )
        print_notice(
            f"Image attached ({len(ctx.pending_images)} pending, format={fmt}). "
            "Requires a vision model (e.g. qwen2.5vl:3b).",
            "success",
        )
    except OSError as e:
        print_notice(f"Error reading image: {e}", "error")
    return True


@command("/remind", "Set a timed reminder alert in minutes",
         "/remind 5 Review deployment")
def cmd_remind(ctx: CommandContext, arg: str) -> bool:
    m = re.match(r"^(\d+(?:\.\d+)?)\s+(.+)$", arg.strip())
    if not m:
        print_notice("Usage: /remind <minutes> <text>", "warning")
        return True
    minutes, text = float(m.group(1)), m.group(2)

    def fire(t=text):
        print_notice(f"Reminder Alert: {t}", "warning")

    threading.Timer(minutes * 60, fire).start()
    print_notice(f"Reminder set for {minutes} minute(s).", "info")
    return True


@command("/exit", "Save session and exit agent (or /quit)", "/exit")
@command("/quit", "Alias for /exit", "/quit", hidden=True)
def cmd_exit(ctx: CommandContext, arg: str) -> bool:
    ctx.save_session(ctx.messages)
    print_notice("Session saved. Goodbye!", "info")
    return False
