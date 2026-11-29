"""Rich-enhanced Terminal UI for OrionAgent.

Provides a clean, modern command-line experience inspired by Antigravity / Claude Code:
- Rounded Unicode borders and subtle color palettes
- Intelligent auto-completion (slash commands & file paths) via prompt_toolkit
- Persistent command history (~/.ia_history)
- Rich-formatted tables for /help, /tools, and /sessions
- Status inspection card (/status)
- Visual badges for tool executions (status icons, elapsed time, summaries)
- Graceful fallbacks when rich or prompt_toolkit is not installed or non-interactive.
"""

import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# Detect optional UI enhancements
try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich.markdown import Markdown
    from rich.status import Status
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.completion import Completer, Completion, PathCompleter
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.history import FileHistory, InMemoryHistory
    from prompt_toolkit.styles import Style
    HAS_PROMPT_TOOLKIT = True
except ImportError:
    HAS_PROMPT_TOOLKIT = False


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
HISTORY_PATH = os.path.join(BASE_DATA_DIR, ".ia_history")

# Console singleton
if HAS_RICH:
    console = Console()
else:
    console = None  # type: ignore


# ---------------------------------------------------------------------------
# Slash commands & Auto-completer
# ---------------------------------------------------------------------------

if HAS_PROMPT_TOOLKIT:
    class OrionCompleter(Completer):
        """Intelligent tab-completion for slash commands and arguments."""

        def __init__(self, sessions_dir: str, commands: Optional[List[str]] = None):
            self.sessions_dir = sessions_dir
            self.path_completer = PathCompleter(expanduser=True)
            self.commands = commands or []

        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            stripped = text.lstrip()

            # If user is completing a file path for /image, /load, /save
            for prefix in ("/image ", "/load ", "/save "):
                if stripped.startswith(prefix):
                    # Delegate argument completion to PathCompleter
                    sub_doc = document.__class__(
                        text=stripped[len(prefix):],
                        cursor_position=document.cursor_position - (len(text) - len(stripped[len(prefix):]))
                    )
                    yield from self.path_completer.get_completions(sub_doc, complete_event)
                    return

            # If completing session names for /resume
            if stripped.startswith("/resume "):
                arg = stripped[len("/resume "):]
                if os.path.isdir(self.sessions_dir):
                    try:
                        for fname in sorted(os.listdir(self.sessions_dir)):
                            if fname.endswith(".txt") and fname.startswith(arg):
                                yield Completion(fname, start_position=-len(arg))
                    except OSError:
                        pass
                return

            # Complete slash command
            if stripped.startswith("/"):
                for cmd in self.commands:
                    if cmd.startswith(stripped):
                        yield Completion(cmd, start_position=-len(stripped))


# ---------------------------------------------------------------------------
# UI Functions
# ---------------------------------------------------------------------------

def print_banner(
    model: str,
    host: str,
    num_ctx: int,
    tool_count: int,
    enable_shell: bool,
) -> None:
    """Print the startup hero banner — braille four-pointed star with OrionAgent name in ASCII."""
    # Box is sized to the ASCII text; the braille star is larger and
    # intentionally overflows the box on the left, top and bottom.
    BOX_W = 77
    BOX_LEFT = 6
    STAR_COL = -4
    STAR_AXIS = 12  # absolute column the star's visual center aligns to
    W = BOX_LEFT + BOX_W

    # Color palette
    STAR_COLOR   = "#ffd166"
    FRAME_COLOR  = "#4361ee"
    SHAFT_COLOR  = "#9d4edd"
    TEXT_COLOR   = "#c77dff"
    ACCENT_COLOR = "#00f0ff"
    FRAME_STYLE  = f"bold {FRAME_COLOR}"
    TEXT_STYLE   = f"bold {TEXT_COLOR}"

    ascii_art = [
        r"   ____       _             ___                    __",
        r"  / __ \_____(_)___  ____  /   | ____ ____  ____  / /_",
        r" / / / / ___/ / __ \/ __ \/ /| |/ __ `/ _ \/ __ \/ __/",
        r" / /_/ / /  / / /_/ / / / / ___ / /_/ /  __/ / / / /_",
        r" \____/_/  /_/\____/_/ /_/_/  |_\__, /\___/_/ /_/\__/",
        r"                                /____/",
    ]

    star_art = [
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2847\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#4361ee"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28b8\u28e7\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#5f45ff"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28b8\u28ff\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#7209b7"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28ff\u28ff\u2846\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#8a2be2"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28ff\u28ff\u2847\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#9d4edd"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28b0\u28ff\u28ff\u28f7\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#c77dff"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28be\u28ff\u28b9\u28ff\u2846\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#4361ee"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28bc\u28ff\u2803\u2800\u283b\u28ff\u2884\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#5f45ff"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2840\u2840\u28a0\u28ff\u28ff\u287f\u2801\u2800\u2800\u2800\u283b\u28ff\u28f6\u2824\u2800\u2800\u2800\u2800\u2800\u2800", "#7209b7"),
        ("\u2800\u2800\u2800\u2800\u2800\u2820\u28f4\u28f6\u28be\u28ff\u28ff\u281b\u2801\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2819\u283b\u28ff\u28ff\u28f7\u28f6\u2864\u2824", "#8a2be2"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2809\u2819\u281b\u283f\u28ff\u28f7\u2866\u2800\u2800\u2800\u2800\u2840\u28f6\u28ff\u287f\u280b\u2809\u2809\u2800\u2800", "#9d4edd"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2819\u28ff\u28f7\u2844\u2800\u28b0\u28ff\u287f\u2801\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#c77dff"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2818\u28ff\u28f7\u28b0\u28ff\u287f\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#4361ee"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28b9\u28ff\u28ff\u287f\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#5f45ff"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2818\u28ff\u28ff\u2847\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#7209b7"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28ff\u28ff\u2847\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#8a2be2"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28b9\u28ff\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#9d4edd"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28b8\u280f\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#c77dff"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u28b8\u2847\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#4361ee"),
        ("\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2809\u2803\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800\u2800", "#5f45ff"),
    ]

    STAR_ROWS = len(star_art)
    CONTENT_H = len(ascii_art) + 2
    BOX_H = CONTENT_H + 2
    BOX_TOP = (STAR_ROWS - BOX_H) // 2
    TEXT_ROW0 = BOX_TOP + 1 + (CONTENT_H - len(ascii_art)) // 2
    TEXT_COL = 26

    top_line = "\u256d" + "\u2500" * (BOX_W - 2) + "\u256e"

    # Bottom border cells: [char, style]; info text shrinks if the box is narrow
    info_full = [
        (" Model: ", "dim"),
        (model, f"bold {ACCENT_COLOR}"),
        (" \u00b7 ", "dim"),
        ("/help", f"bold {SHAFT_COLOR}"),
        (" for commands \u00b7 ", "dim"),
        ("/exit", "bold #ff007f"),
        (" to quit ", "dim"),
    ]
    info_compact = [
        (" Model: ", "dim"),
        (model, f"bold {ACCENT_COLOR}"),
        (" \u00b7 ", "dim"),
        ("/help", f"bold {SHAFT_COLOR}"),
        (" \u00b7 ", "dim"),
        ("/exit", "bold #ff007f"),
        (" ", "dim"),
    ]
    info = info_full if sum(len(t) for t, _ in info_full) <= BOX_W - 18 else info_compact
    avail = BOX_W - sum(len(t) for t, _ in info) - 2
    d = min(15, max(1, avail // 2))
    fill = max(0, avail - d)
    bottom_cells = []

    def _seg(text, style):
        bottom_cells.extend([[ch, style] for ch in text])

    _seg("\u2570" + "\u2500" * d, FRAME_STYLE)
    for t, s in info:
        _seg(t, s)
    _seg("\u2500" * fill + "\u256f", FRAME_STYLE)

    # Compose the scene as a character grid. Each cell is [char, style].
    grid = []
    for r in range(STAR_ROWS):
        row = [[" ", ""] for _ in range(W)]
        if r == BOX_TOP:
            for i, ch in enumerate(top_line):
                row[BOX_LEFT + i] = [ch, FRAME_STYLE]
        elif BOX_TOP < r < BOX_TOP + BOX_H - 1:
            row[BOX_LEFT] = ["\u2502", FRAME_STYLE]
            row[BOX_LEFT + BOX_W - 1] = ["\u2502", FRAME_STYLE]
            if TEXT_ROW0 <= r < TEXT_ROW0 + len(ascii_art):
                text = ascii_art[r - TEXT_ROW0]
                for i, ch in enumerate(text):
                    col = TEXT_COL + i
                    if col < BOX_LEFT + BOX_W - 1:
                        row[col] = [ch, TEXT_STYLE]
        elif r == BOX_TOP + BOX_H - 1:
            for i, cell in enumerate(bottom_cells):
                if BOX_LEFT + i < W:
                    row[BOX_LEFT + i] = cell
        star_line, star_color = star_art[r]
        sstyle = f"bold {star_color}"
        # Recenter each row on STAR_AXIS so the star isn't sheared
        vis = [i for i, ch in enumerate(star_line) if ch != "\u2800"]
        shift = round(STAR_AXIS - (STAR_COL + (min(vis) + max(vis)) / 2)) if vis else 0
        for i, ch in enumerate(star_line):
            if ch != "\u2800":
                col = STAR_COL + i + shift
                if 0 <= col < W:
                    row[col] = [ch, sstyle]
        grid.append(row)

    # --- Plain fallback (no Rich) ---
    if not HAS_RICH or not sys.stdout.isatty():
        print()
        for row in grid:
            print("".join(ch for ch, _ in row).rstrip())
        print()
        return

    # --- Rich-styled output ---
    full_text = Text()
    for row in grid:
        i = 0
        while i < len(row):
            style = row[i][1]
            j = i + 1
            while j < len(row) and row[j][1] == style:
                j += 1
            full_text.append("".join(c for c, _ in row[i:j]), style=style)
            i = j
        full_text.append("\n")

    console.print()
    console.print(full_text)

def init_prompt_session(
    sessions_dir: str, command_names: Optional[List[str]] = None
) -> Optional[Any]:
    """Initialize a prompt_toolkit PromptSession with persistent history,
    fish-style auto-suggestions, and intelligent tab completion.

    ``command_names`` is the list of slash commands to autocomplete —
    normally taken from the registry in commands.py.
    """
    if not HAS_PROMPT_TOOLKIT or not sys.stdin.isatty():
        return None
    try:
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        history: Any = FileHistory(HISTORY_PATH)
    except OSError:
        history = InMemoryHistory()
    completer = OrionCompleter(sessions_dir, command_names)
    auto_suggest = AutoSuggestFromHistory()
    style = Style.from_dict({
        "prompt": "bold #00d7af",
        "auto-suggestion": "#606060",
        "completion-menu": "bg:#242424 #e0e0e0",
        "completion-menu.completion.current": "bg:#005f87 #ffffff bold",
        "completion-menu.completion": "bg:#2e2e2e #c0c0c0",
    })
    return PromptSession(
        history=history,
        completer=completer,
        auto_suggest=auto_suggest,
        style=style,
    )


def get_user_input(prompt_session: Optional[Any]) -> str:
    """Prompt the user with clean, styled Antigravity prompt."""
    if prompt_session is not None:
        try:
            return prompt_session.prompt(
                HTML("<prompt>❯</prompt> ")
            ).strip()
        except KeyboardInterrupt:
            raise
        except EOFError:
            raise
    else:
        return input("❯ ").strip()


def print_assistant_header() -> None:
    """Print the assistant response header."""
    if HAS_RICH and sys.stdout.isatty():
        console.print()
        console.print("[bold bright_cyan]✦ Assistant[/bold bright_cyan]")
    else:
        print("\nAssistant: ", end="", flush=True)


class ThinkingSpinner:
    """A clean spinner displayed while awaiting the first response chunk."""

    def __init__(self, message: str = "Thinking..."):
        self.message = message
        self._status: Optional[Any] = None
        self._bottom = False

    def __enter__(self):
        if BOTTOM_INPUT_MODE:
            self._bottom = True
            _APP_STATUS.update(message=self.message, spin=True)
        elif HAS_RICH and sys.stdout.isatty():
            self._status = console.status(
                f"[dim]{self.message}[/dim]",
                spinner="dots",
                spinner_style="cyan",
            )
            self._status.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._bottom:
            _APP_STATUS.update(message="", spin=False)
        if self._status is not None:
            self._status.__exit__(exc_type, exc_val, exc_tb)
            self._status = None

    def stop(self):
        if self._bottom:
            _APP_STATUS.update(message="", spin=False)
        if self._status is not None:
            self._status.stop()
            self._status = None


def print_tool_call(name: str, arguments: Dict[str, Any]) -> None:
    """Display an executing tool call with styled parameters."""
    if not HAS_RICH or not sys.stdout.isatty():
        # Compact plain fallback
        args_str = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
        print(f"  ● {name}({args_str})", flush=True)
        return

    # Format arguments concisely
    formatted_args = []
    for k, v in arguments.items():
        if isinstance(v, str):
            display_v = f'"{v}"' if len(v) <= 40 else f'"{v[:37]}..."'
        else:
            display_v = str(v)
        formatted_args.append(f"[dim]{k}=[/dim][cyan]{display_v}[/cyan]")
    args_repr = ", ".join(formatted_args)

    console.print(f"  [bold cyan]●[/bold cyan] [bold bright_white]{name}[/bold bright_white]({args_repr})")


def print_tool_result(name: str, result: str, elapsed: Optional[float] = None) -> None:
    """Display tool result status badge with concise metrics."""
    is_error = result.startswith("Error:") or "error" in result.lower()[:30]
    elapsed_str = f" [dim]({elapsed:.2f}s)[/dim]" if elapsed is not None else ""

    # Concise summary of output
    lines = result.splitlines()
    line_count = len(lines)
    char_count = len(result)
    
    if is_error:
        first_line = lines[0] if lines else "Operation failed"
        if HAS_RICH and sys.stdout.isatty():
            console.print(f"    [bold red]✖[/bold red] [red]{first_line}[/red]{elapsed_str}")
        else:
            print(f"    ✖ {first_line}{elapsed_str}")
    else:
        # Generate informative summary based on tool type
        if name in ("read_file", "search_files", "grep_search", "list_directory"):
            summary = f"{line_count} line(s) · {char_count:,} chars"
        elif name == "calculate":
            summary = lines[0] if lines else "ok"
        elif name == "run_command":
            summary = f"completed · {line_count} line(s) output"
        else:
            summary = f"ok · {char_count:,} chars"

        if HAS_RICH and sys.stdout.isatty():
            console.print(f"    [bold green]✔[/bold green] [dim]{summary}[/dim]{elapsed_str}")
        else:
            print(f"    ✔ {summary}{elapsed_str}")


def print_subagent_start(task: str) -> None:
    """Display subagent delegation banner."""
    task_preview = task if len(task) <= 80 else task[:77] + "..."
    if HAS_RICH and sys.stdout.isatty():
        console.print(f"  [bold magenta]╭─ ✦ Subagent Task[/bold magenta] [dim]{task_preview}[/dim]")
    else:
        print(f"  ╭─ ✦ Subagent Task: {task_preview}")


def print_subagent_end(result: str, elapsed: Optional[float] = None) -> None:
    """Display subagent completion banner."""
    words = len(result.split())
    elapsed_str = f" in {elapsed:.2f}s" if elapsed is not None else ""
    if HAS_RICH and sys.stdout.isatty():
        console.print(f"  [bold magenta]╰─ ✔ Subagent finished[/bold magenta] [dim]({words} words{elapsed_str})[/dim]")
    else:
        print(f"  ╰─ ✔ Subagent finished ({words} words{elapsed_str})")


def set_terminal_title(title: str) -> None:
    """Set the terminal window title (OSC escape).

    Writes to ``sys.__stdout__`` — the *real* stdout — so it works even in
    bottom-input mode where ``sys.stdout`` is a proxy feeding the UI. An
    OSC sequence sent through the proxy would be swallowed by the ANSI
    renderer instead of reaching the terminal.
    """
    stream = sys.__stdout__
    if stream is None:
        return
    try:
        stream.write(f"\x1b]0;{title}\x1b\\")
        stream.flush()
    except (OSError, ValueError):
        pass


def print_file_diff(path: str, before: str, after: str, max_lines: int = 40) -> None:
    """Show an inline colored diff of a file the agent just modified.

    ``+`` lines green, ``-`` lines red, ``@@`` hunks cyan, context dim.
    Prints nothing when the contents are identical.
    """
    import difflib

    before_lines = before.splitlines()
    after_lines = after.splitlines()
    diff = list(
        difflib.unified_diff(before_lines, after_lines, lineterm="", n=3)
    )
    if not diff:
        return

    shown = diff[:max_lines]
    truncated = len(diff) - len(shown)

    if HAS_RICH and sys.stdout.isatty():
        console.print(f"  [bold yellow]±[/bold yellow] [dim]{path}[/dim]")
        for line in shown:
            if line.startswith("+++") or line.startswith("---"):
                continue  # skip file headers, we already printed the path
            if line.startswith("+"):
                console.print(f"    [green]{line}[/green]")
            elif line.startswith("-"):
                console.print(f"    [red]{line}[/red]")
            elif line.startswith("@@"):
                console.print(f"    [cyan]{line}[/cyan]")
            else:
                console.print(f"    [dim]{line}[/dim]")
        if truncated > 0:
            console.print(f"    [dim]... [{truncated} more diff lines][/dim]")
    else:
        print(f"  ± {path}")
        for line in shown:
            print(f"    {line}")
        if truncated > 0:
            print(f"    ... [{truncated} more diff lines]")


def print_notice(message: str, level: str = "info") -> None:
    """Print a clean status notice badge (success, info, warning, error)."""
    if not HAS_RICH or not sys.stdout.isatty():
        prefix = {
            "success": "✔",
            "info": "ℹ",
            "warning": "⚠",
            "error": "✖",
        }.get(level, "ℹ")
        print(f"[{prefix}] {message}\n")
        return

    badges = {
        "success": ("[bold green]✔[/bold green]", "green"),
        "info": ("[bold cyan]ℹ[/bold cyan]", "cyan"),
        "warning": ("[bold yellow]⚠[/bold yellow]", "yellow"),
        "error": ("[bold red]✖[/bold red]", "red"),
    }
    icon, color = badges.get(level, ("[bold cyan]ℹ[/bold cyan]", "cyan"))
    console.print(f"{icon} [{color}]{message}[/{color}]")
    console.print()


def print_help_table(rows: Optional[List[tuple]] = None) -> None:
    """Display the interactive command help guide.

    ``rows`` is a list of (command, description, example) tuples — normally
    generated from the registry in commands.py so /help never goes stale.
    """
    rows = rows or []
    if not HAS_RICH or not sys.stdout.isatty():
        print("\nAvailable Commands:")
        for cmd, desc, ex in rows:
            print(f"  {cmd:<12} {desc:<45} Ex: {ex}")
        print()
        return

    table = Table(
        box=box.ROUNDED,
        border_style="cyan",
        title="[bold bright_cyan]✦ Interactive Commands[/bold bright_cyan]",
        show_header=True,
        header_style="bold cyan",
        padding=(0, 1),
    )
    table.add_column("Command", style="bold bright_white", width=14)
    table.add_column("Description", style="white")
    table.add_column("Example", style="dim cyan")

    for cmd, desc, ex in rows:
        table.add_row(cmd, desc, ex)

    console.print()
    console.print(table)
    console.print()


def print_tools_table(schemas: List[Dict[str, Any]]) -> None:
    """Display the available tool schemas in a styled table."""
    if not HAS_RICH or not sys.stdout.isatty():
        print("\nAvailable Tools:")
        for s in schemas:
            fn = s.get("function", {})
            print(f"  - {fn.get('name')}: {fn.get('description')}")
        print()
        return

    table = Table(
        box=box.ROUNDED,
        border_style="cyan",
        title="[bold bright_cyan]✦ Active Agent Tools[/bold bright_cyan]",
        show_header=True,
        header_style="bold cyan",
        padding=(0, 1),
    )
    table.add_column("Tool", style="bold bright_white", width=18)
    table.add_column("Description", style="white", ratio=2)
    table.add_column("Parameters", style="dim cyan", ratio=1)

    for s in schemas:
        fn = s.get("function", {})
        name = fn.get("name", "")
        desc = fn.get("description", "")
        params = fn.get("parameters", {}).get("properties", {})
        param_names = ", ".join(params.keys()) if params else "(none)"
        table.add_row(name, desc, param_names)

    console.print()
    console.print(table)
    console.print()


def print_status_card(
    model: str,
    host: str,
    num_ctx: int,
    messages: List[Dict[str, Any]],
    memory_count: int,
    enable_shell: bool,
    pending_images_count: int = 0,
) -> None:
    """Display current session diagnostic and memory metrics."""
    # Compute message stats
    user_turns = sum(1 for m in messages if m.get("role") == "user")
    assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")
    tool_turns = sum(1 for m in messages if m.get("role") == "tool")
    
    # Rough token estimate
    total_chars = sum(len(m.get("content") or "") for m in messages)
    est_tokens = max(1, total_chars // 4)
    pct_ctx = min(100.0, (est_tokens / num_ctx) * 100)

    if not HAS_RICH or not sys.stdout.isatty():
        print(f"\nSession Status:")
        print(f"  Model:       {model} @ {host}")
        print(f"  Turns:       {user_turns} user / {assistant_turns} assistant / {tool_turns} tool")
        print(f"  Est Tokens:  ~{est_tokens:,} / {num_ctx:,} ({pct_ctx:.1f}%)")
        print(f"  Memory:      {memory_count} facts remembered")
        print(f"  Images:      {pending_images_count} pending")
        print(f"  Shell:       {'Enabled' if enable_shell else 'Disabled'}\n")
        return

    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", justify="right")
    table.add_column(style="white")

    table.add_row("Model", f"[bold bright_white]{model}[/bold bright_white]")
    table.add_row("Host", f"{host}")
    table.add_row(
        "History",
        f"[bright_white]{len(messages)}[/bright_white] messages "
        f"[dim]({user_turns} user, {assistant_turns} assistant, {tool_turns} tool)[/dim]",
    )
    
    # Context usage bar
    color = "green" if pct_ctx < 60 else ("yellow" if pct_ctx < 85 else "red")
    table.add_row(
        "Context Window",
        f"~[bold bright_white]{est_tokens:,}[/bold bright_white] / {num_ctx:,} tokens "
        f"([{color}]{pct_ctx:.1f}%[/{color}])",
    )
    table.add_row("Persistent Memory", f"[bright_white]{memory_count}[/bright_white] facts recorded")
    if pending_images_count > 0:
        table.add_row("Attached Images", f"[bold bright_yellow]{pending_images_count}[/bold bright_yellow] pending")
    table.add_row(
        "Shell Execution",
        "[bold green]✔ Allowed[/bold green]" if enable_shell else "[dim yellow]✖ Disabled[/dim yellow]",
    )

    panel = Panel(
        table,
        title="[bold bright_cyan]✦ Session Status & Diagnostics[/bold bright_cyan]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(1, 2),
    )
    console.print()
    console.print(panel)
    console.print()


def print_memory_panel(memory_text: str) -> None:
    """Display persistent memory contents cleanly."""
    if not memory_text:
        print_notice("Persistent memory is currently empty. Use /remember <fact> to add notes.", "info")
        return

    if not HAS_RICH or not sys.stdout.isatty():
        print(f"\nPersistent Memory (~/.ia_memory):\n{memory_text}\n")
        return

    lines = [line.strip() for line in memory_text.splitlines() if line.strip()]
    content = "\n".join(f"[bold cyan]•[/bold cyan] {line.lstrip('-* ')}" for line in lines)

    panel = Panel(
        content,
        title="[bold bright_cyan]✦ Persistent Memory (~/.ia_memory)[/bold bright_cyan]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(1, 2),
    )
    console.print()
    console.print(panel)
    console.print()


def print_sessions_table(sessions_dir: str) -> None:
    """Display all saved sessions in a clean table."""
    if not os.path.isdir(sessions_dir):
        print_notice(f"No sessions directory found at {sessions_dir}", "info")
        return

    try:
        filenames = sorted(os.listdir(sessions_dir))
        txt_files = [f for f in filenames if f.endswith(".txt")]
    except OSError as e:
        print_notice(f"Error reading sessions directory: {e}", "error")
        return

    if not txt_files:
        print_notice(f"No saved sessions in {sessions_dir}. Use /save to store one.", "info")
        return

    if not HAS_RICH or not sys.stdout.isatty():
        print(f"\nSaved Sessions ({sessions_dir}):")
        for f in txt_files:
            print(f"  - {f}")
        print()
        return

    table = Table(
        box=box.ROUNDED,
        border_style="cyan",
        title=f"[bold bright_cyan]✦ Saved Sessions ({sessions_dir})[/bold bright_cyan]",
        show_header=True,
        header_style="bold cyan",
        padding=(0, 1),
    )
    table.add_column("Session File", style="bold bright_white")
    table.add_column("Size", style="dim", justify="right")
    table.add_column("Modified", style="dim cyan")

    for fname in txt_files:
        fpath = os.path.join(sessions_dir, fname)
        try:
            stat = os.stat(fpath)
            size_kb = f"{stat.st_size / 1024:.1f} KB"
            mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        except OSError:
            size_kb = "?"
            mtime = "?"
        table.add_row(fname, size_kb, mtime)

    console.print()
    console.print(table)
    console.print("[dim]Use[/dim] [bold cyan]/resume <session-file>[/bold cyan] [dim]to continue a session.[/dim]\n")


BOTTOM_INPUT_MODE = False

# Shared status state for the bottom-input UI (used by ThinkingSpinner).
_APP_STATUS: Dict[str, Any] = {"message": "", "spin": False}
_STATUS_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"



def run_bottom_prompt(on_submit, title: str = "OrionAgent", preamble=None) -> None:
    """Run the REPL full-screen: scrolling output above, input at the bottom.

    ``on_submit(text)`` is invoked on a worker thread for each submitted
    line; return False from it to leave the session. Everything written to
    stdout/stderr while the app runs is appended to the output region.
    ``preamble`` is an optional callable invoked once the UI is running
    (e.g. to print the startup banner into the output region).
    """
    import asyncio
    import queue as _queue
    import threading
    import traceback

    if not HAS_PROMPT_TOOLKIT:
        raise RuntimeError("prompt_toolkit is required for bottom input mode")

    from prompt_toolkit.application import Application
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.formatted_text import ANSI, FormattedText
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import BufferControl, HSplit, Layout, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.layout.dimension import Dimension
    from prompt_toolkit.layout.processors import BeforeInput
    from prompt_toolkit.layout.screen import Point
    from prompt_toolkit.output import create_output
    from prompt_toolkit.styles import Style

    global BOTTOM_INPUT_MODE
    BOTTOM_INPUT_MODE = True

    out_q: "_queue.Queue[str]" = _queue.Queue()
    submit_q: "_queue.Queue" = _queue.Queue()
    state: Dict[str, Any] = {"loop": None, "app": None}
    drain_started = {"v": False}
    preamble_done = {"v": False}
    output_text = ""
    real_stdout, real_stderr = sys.stdout, sys.stderr

    class _StreamProxy:
        encoding = "utf-8"
        errors = "replace"
        mode = "w"

        def __init__(self, q):
            self._q = q

        def write(self, s):
            if s:
                self._q.put(str(s))
            return len(s) if s else 0

        def writelines(self, lines):
            for line in lines:
                self.write(line)

        def flush(self):
            pass

        def isatty(self):
            return True

        def writable(self):
            return True

        def fileno(self):
            try:
                return real_stdout.fileno()
            except Exception:
                return 1

    def _request_exit():
        loop = state.get("loop")
        app = state.get("app")
        if loop is not None and app is not None:
            loop.call_soon_threadsafe(app.exit)

    def _dispatch():
        while True:
            item = submit_q.get()
            if item is None:
                return
            try:
                cont = on_submit(item)
            except SystemExit as e:
                if str(e):
                    out_q.put(str(e) + "\n")
                cont = False
            except BaseException:
                out_q.put(traceback.format_exc())
                cont = True
            if not cont:
                time.sleep(0.15)  # let queued output drain before exiting
                _request_exit()

    async def _drain():
        nonlocal output_text
        state["loop"] = asyncio.get_event_loop()
        while True:
            await asyncio.sleep(0.016)
            chunks = []
            while True:
                try:
                    chunks.append(out_q.get_nowait())
                except _queue.Empty:
                    break
            if not chunks:
                continue
            output_text += "".join(chunks)
            if output_text.count("\n") > 1500:
                output_text = "\n".join(output_text.split("\n")[-1200:])
            loop = state.get("loop")
            app = state.get("app")
            if loop is not None and app is not None:
                loop.call_soon_threadsafe(app.invalidate)

    async def _status_tick():
        # Animate the spinner as a live tail line inside output_text, so it
        # appears in the output flow (e.g. under the "Assistant" header) and
        # is removed in place when streaming starts.
        nonlocal output_text
        frame_i = 0
        seg_start = -1
        seg_len = 0
        was_spinning = False
        while True:
            await asyncio.sleep(0.08)
            spin = bool(_APP_STATUS["spin"])
            app = state.get("app")
            if spin != was_spinning:
                was_spinning = spin
                if spin:
                    # Flush queued output so the spinner lands after it
                    # (e.g. after the "Assistant" header).
                    while True:
                        try:
                            output_text += out_q.get_nowait()
                        except _queue.Empty:
                            break
                    seg_start = len(output_text)
                    seg_len = 0
                elif seg_start >= 0:
                    output_text = (
                        output_text[:seg_start]
                        + output_text[seg_start + seg_len:]
                    )
                    seg_start = -1
                    seg_len = 0
                    if app is not None:
                        app.invalidate()
                continue
            if spin and seg_start >= 0:
                # The drain may have trimmed output_text; re-anchor if the
                # segment is no longer where we left it.
                if seg_len and not output_text.startswith("\x1b[2;36m", seg_start):
                    seg_start = len(output_text)
                    seg_len = 0
                frame = _STATUS_FRAMES[frame_i % len(_STATUS_FRAMES)]
                frame_i += 1
                seg = f"\x1b[2;36m{frame} {_APP_STATUS['message']}\x1b[0m\n"
                output_text = (
                    output_text[:seg_start]
                    + seg
                    + output_text[seg_start + seg_len:]
                )
                seg_len = len(seg)
                if app is not None:
                    app.invalidate()

    input_buffer = Buffer()
    kb = KeyBindings()

    @kb.add("enter")
    def _(event):
        text = event.app.current_buffer.text.strip()
        event.app.current_buffer.reset()
        event.app.invalidate()
        if text:
            submit_q.put(text)

    @kb.add("c-c")
    def _(event):
        event.app.exit(exception=KeyboardInterrupt)

    def _cursor_pos():
        # Pin the "cursor" to the last output line so the window auto-scrolls
        # to the bottom (wrapped-line scrolling follows the cursor position).
        return Point(x=0, y=max(0, output_text.count("\n")))

    out_control = FormattedTextControl(
        lambda: ANSI(output_text),
        focusable=False,
        show_cursor=False,
        get_cursor_position=_cursor_pos,
    )

    layout = Layout(
        HSplit(
            [
                Window(
                    content=out_control,
                    wrap_lines=True,
                    always_hide_cursor=True,
                    height=Dimension(weight=1),
                ),
                Window(
                    BufferControl(
                        buffer=input_buffer,
                        input_processors=[
                            BeforeInput(FormattedText([("class:prompt", "❯ ")]))
                        ],
                        focusable=True,
                    ),
                    height=Dimension(min=1, max=6),
                    wrap_lines=True,
                ),
            ]
        )
    )

    style = Style.from_dict({"prompt": "bold #00d7af"})

    def _on_render(app):
        if not drain_started["v"]:
            drain_started["v"] = True
            app.create_background_task(_drain())
            app.create_background_task(_status_tick())
        if preamble is not None and not preamble_done["v"]:
            preamble_done["v"] = True
            preamble()

    app = Application(
        layout=layout,
        key_bindings=kb,
        style=style,
        full_screen=True,
        mouse_support=False,
        output=create_output(stdout=real_stdout),
        before_render=_on_render,
    )
    state["app"] = app

    threading.Thread(target=_dispatch, daemon=True).start()

    real_stdout.write(f"\x1b]0;{title}\x1b\\")
    real_stdout.flush()
    sys.stdout = _StreamProxy(out_q)
    sys.stderr = _StreamProxy(out_q)
    try:
        app.run()
    finally:
        BOTTOM_INPUT_MODE = False
        _APP_STATUS.update(message="", spin=False)
        sys.stdout = real_stdout
        sys.stderr = real_stderr
        real_stdout.write("\x1b]0;\x1b\\")
        real_stdout.flush()
        submit_q.put(None)
