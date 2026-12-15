# Multi-Agent Chatbot

[![Tests](https://github.com/manohar904/multi-agent-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/manohar904/multi-agent-chatbot/actions/workflows/tests.yml)

A chatbot built with Python and LangGraph. A router agent reads each message and hands it to a coding, research, math, travel or writing specialist. Specialists can call tools, and the conversation is remembered between messages.

![Web chat showing the agent, its tool call and the answer](docs/screenshot.png)

## Features

- **Routing with structured output:** the router returns a Pydantic object, so it can only choose an agent that exists. It answers small talk itself.
- **Tool calling:** free web search, a safe calculator and list statistics. Tool errors go back to the model, so it can correct its input.
- **Conversation memory:** each conversation has a thread ID and is kept in memory or in SQLite.
- **Five model providers:** Gemini, Ollama, Anthropic, OpenAI and Azure OpenAI, chosen in `.env`.
- **Two interfaces:** a Streamlit web chat with streaming replies, and a command-line chat.
- **Clear errors:** temporary failures are retried, and the rest are explained in plain words.

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI or CLI"] --> Router
    Router["Router<br/>(structured output)"] -->|small talk| Done([Reply])
    Router --> Coding["Coding agent"]
    Router --> Research["Research agent"]
    Router --> Math["Math agent"]
    Router --> Travel["Travel agent"]
    Router --> Writing["Writing agent"]
    Research <--> Search["web_search"]
    Travel <--> Search
    Math <--> Calc["calculate<br/>summarize_numbers"]
    Coding --> Done
    Research --> Done
    Math --> Done
    Travel --> Done
    Writing --> Done
    Memory[("Checkpointer<br/>memory or SQLite")] -.->|saves state after each step| Router
```

| File | Purpose |
|---|---|
| `app/graph.py` | Connects the router, agents and tools |
| `app/agents/` | The router, the specialists and the registry that lists them |
| `app/tools/` | Web search and the calculator |
| `app/llm.py` | `get_llm()`, the only place that knows the provider |
| `app/errors.py` | Turns provider errors into plain messages |
| `app/history.py` | Chooses which past messages the models see |
| `app/memory.py` | Chooses where conversations are stored |
| `app/chat.py` | Turns the graph's stream into simple events for user interfaces |
| `evals/` | Measures how often the router chooses the right agent |

## Setup

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv
uv pip install -r requirements.txt
cp .env.example .env
```

Create a free Gemini key at https://aistudio.google.com/apikey and paste it after `GOOGLE_API_KEY=` in `.env`. Google may use free-tier messages to improve its products, so don't send confidential data.

## Run

```bash
uv run streamlit run ui/streamlit_app.py    # web chat, at http://localhost:8501
uv run cli.py                               # command line
```

Try these in order:

1. `What is 15% of 840?`
2. `now double that`
3. `Write a Java method that reverses a string`
4. `What is the latest stable version of Python?`
5. `Plan a 2-day trip to Hampi from Bengaluru`

## Configuration

Set these in `.env`, then restart the app.

| Setting | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `ollama`, `anthropic`, `openai` or `azure_openai` |
| `LLM_MODEL` | depends on the provider | Required for `openai`. Not used by `azure_openai`, which uses its deployment name |
| `MEMORY_BACKEND` | `memory` | `sqlite` keeps conversations after a restart |
| `SEARCH_BACKEND` | `duckduckgo,yahoo` | Search engines to use |
| `LLM_TIMEOUT_SECONDS` | `60` | Time limit for each attempt |
| `LLM_MAX_RETRIES` | `2` | Retries after a temporary failure. Not used by Ollama |
| `LOG_LEVEL` | `INFO` | `DEBUG` shows full error details |

`.env.example` lists the keys each provider needs. With SQLite, continue a command-line conversation using `uv run cli.py --thread <id>`.

## Add an agent

1. Create `app/agents/movies_agent.py`:

   ```python
   from app.agents.base import Agent

   movies_agent = Agent(
       name="movies",
       description="Recommending and comparing films and series.",
       system_prompt="You recommend films and series without spoilers.",
       tools=(),  # see travel_agent.py for an agent with a tool
   )
   ```

2. Import it in `app/agents/registry.py` and add it to the tuple.

The router prompt and the graph are built from the registry, so nothing else changes.

## Tests

```bash
uv pip install -r requirements-dev.txt
uv run pytest
```

The tests use a scripted fake model, so they need no API key or network. GitHub Actions runs them on Python 3.11 and 3.12 for every push and pull request.

## Routing evaluation

```bash
uv run python -m evals.routing
```

This sends 53 labelled messages to the real router and compares its choices with the expected agents. The messages include tricky ones ("Write a program that calculates the EMI for a loan" is coding, not math) and follow-ups ("make it cheaper"). It uses your API quota and takes several minutes.

Latest result: **53 of 53 correct** with `gemini-flash-lite-latest` on 16 December 2026. See the [full report](evals/routing_results.md).

This is a small set written by the project's author, so it catches regressions but doesn't prove that routing is perfect. It checks only the choice of agent, not the quality of the answers. To extend it, add lines to `evals/routing_cases.jsonl`, ideally real messages that were routed wrongly.

## Design decisions

- **The calculator never uses `eval()`.** It parses the expression and allows only listed arithmetic operations, with size limits so an input like `9**9**9` can't freeze the app.
- **Models see a shorter history than the one stored.** They get the last 10 answered turns as plain text. This limits cost, and no agent receives another agent's tool calls.
- **Retries are left to the provider libraries.** They already retry with backoff, and a second loop would multiply the attempts.

## Limitations

- Free search engines often block automated requests. The app then uses Wikipedia, which may be less current. A production app should use a search API.
- The web app has no login, so it only accepts connections from your own computer.
- SQLite conversations are stored unencrypted in `data/`.
- Answers can be wrong, and the research agent sometimes leaves out its sources.
