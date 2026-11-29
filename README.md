# OrionAgent — Local Conversational AI Agent

A fully local AI agent in Python, powered by **Ollama** (llama.cpp backend).
No cloud APIs — after the model is pulled, everything runs offline.

On machines with an Intel iGPU, llama.cpp's Vulkan backend offloads the model
to the iGPU automatically (PyTorch/Hugging Face cannot use iGPUs — that's why
this uses Ollama instead).

## Features

- **Modern Terminal UI**: Clean, beautiful CLI inspired by Antigravity / Claude Code with rounded Unicode boxes, subtle color palettes, and spinners.
- **Intelligent Auto-Completion & History**: Tab-completion for all slash commands and file paths, persistent arrow-key history across sessions (`~/.ia_history`).
- **Real-Time Tool Visualizers**: Tool executions show status icons (`●`, `✔`, `✖`), formatted parameters, elapsed execution times, and output metrics.
- **Diagnostics Dashboard (`/status`)**: View real-time message turn counts, context window fill percentage, memory items, and active settings.
- **Interactive Command & Tool Guides**: Rich tables for `/help`, `/tools`, and `/sessions`.
- **Tool/function calling**: Native Ollama `/api/chat` tools support with file read/write/edit, content grep, math evaluation, file search, web fetch, todo list, sub-agent delegation, and optional shell execution (`--enable-shell`).
- **Memory & Session Persistence**: Save/resume sessions (`~/.ia_sessions`), persistent facts (`~/.ia_memory`), image attachments for vision models, and reminders.
- **GPU-accelerated**: Zero cloud dependencies via Ollama/llama.cpp (Vulkan on Intel iGPU, CUDA on NVIDIA).

## Install

```bash
# 1. Install Ollama: https://ollama.com/download
# 2. Pull a model (3-4 GB works well on iGPUs with shared memory):
ollama pull qwen2.5:3b

# 3. Optional: install recommended CLI UI enhancements
pip install -r requirements.txt

# 4. Run the agent
cd IA
python3 main.py
```

## Run

```bash
python main.py                          # default: qwen2.5:3b
python main.py --model qwen3.5:2b       # any pulled Ollama model
python main.py --host http://localhost:11434
```

Check GPU offload with `ollama ps` while the agent is running — the model
should show `100% GPU`.

### Options

| Flag | Description |
|---|---|
| `--model NAME` | Ollama model name (default `qwen2.5:3b`) |
| `--host URL` | Ollama server URL (default `http://localhost:11434`) |
| `--max-new-tokens N` | Max tokens generated per reply (default 1024) |
| `--max-tool-rounds N` | Max consecutive tool calls per message (default 8) |
| `--greedy` | Deterministic decoding |
| `--keep-alive DUR` | How long Ollama keeps the model loaded (default `30m`; `-1` = forever) |
| `--num-ctx N` | Context window size (default 8192 — keeps KV cache small on iGPU) |
| `--max-history N` | Max messages in history before oldest turns are dropped (default 40) |
| `--system "..."` | Custom system prompt |
| `--serve PORT` | Run as an OpenAI-compatible API server (`POST /v1/chat/completions`) instead of the chat REPL |
| `--enable-shell` | Expose `run_command` tool (model can execute shell commands — use with caution) |

### Chat commands

- `/help` — display interactive command table guide
- `/status` — display session metrics, message stats, and context usage
- `/exit` or `/quit` — save session and exit
- `/clear` — reset conversation history (previous session auto-saved)
- `/compact` — summarize older turns with the model to save context
- `/remember <fact>` — save a fact to persistent memory (`~/.ia_memory`)
- `/memory` — show remembered facts · `/forget` — clear memory
- `/save [file]` — export the conversation to a text file
- `/load <file>` — resume a saved transcript · `/sessions` — list saved chats
- `/resume <file>` — resume a session from `~/.ia_sessions`
- `/new` — start a fresh session without exiting
- `/image <path>` — attach an image to your next message (needs a vision model, e.g. `ollama pull qwen2.5vl:3b`)
- `/remind <minutes> <text>` — set a reminder that fires while chatting
- `/tools` — list available tools and schemas

## API server mode

```bash
python3 main.py --serve 8399
```

Exposes an OpenAI-compatible endpoint so other apps can use the agent:

- `POST /v1/chat/completions` — chat with full tool-calling support
- `GET /v1/models`, `GET /health`

Point any OpenAI-compatible client at `http://localhost:8399/v1` with any
API key value.

## How tool calling works

1. `tools.py` defines plain Python functions plus JSON schemas describing them.
2. `main.py` sends the schemas to Ollama's `/api/chat` `tools` field.
3. The model replies with structured `tool_calls`; the agent runs the matching
   function, appends the result as a `tool` message, and lets the model
   continue — all inside the same turn, up to `--max-tool-rounds` rounds.

## Adding a new tool

1. Write a function in `tools.py` that takes JSON-serialisable arguments and
   returns a string:

   ```python
   def word_count(path: str) -> str:
       with open(path, encoding="utf-8") as f:
           return str(len(f.read().split()))
   ```

2. Register it in `TOOL_FUNCTIONS`:

   ```python
   TOOL_FUNCTIONS = {
       ...,
       "word_count": word_count,
   }
   ```

3. Add a schema to `TOOL_SCHEMAS` (OpenAI-style `function` format) — see the
   existing entries in `tools.py` for the exact shape.

That's it — the model will see the new tool on the next run and can decide to
call it.

## Notes

- **iGPU / shared memory:** the iGPU uses system RAM. With 15 GB total, a
  ~2 GB Q4 model plus KV cache fits comfortably; 7B+ models will be tight.
- **Model choice:** Qwen2.5 models are good at tool calling. Larger models
  (`qwen2.5:7b`) are more capable but slower on iGPU.
- Model files live in `~/.ollama/models` — delete that folder to re-download.
