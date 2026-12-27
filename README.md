# Multi-Agent Chatbot

[![Tests](https://github.com/manohar904/multi-agent-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/manohar904/multi-agent-chatbot/actions/workflows/tests.yml)

A chatbot built with Python and LangGraph. A router agent reads each message and hands it to a coding, research, math, travel, writing or document specialist. Specialists can call tools, and the conversation is remembered between messages.

![Web chat: the document agent quotes a contract, then the math agent uses its terms in a calculation](docs/screenshot.png)

## Features

- **Routing with structured output:** the router returns a Pydantic object, so it can only choose an agent that exists. It answers small talk itself, and common greetings need no model call.
- **Tool calling:** web search (free, with Tavily as an optional backup), reading a web page, a safe calculator and list statistics. Tool errors go back to the model, so it can correct its input.
- **Questions about your files:** upload PDF, Word, text, Markdown, Excel (.xlsx) or CSV files and ask about them, including scanned PDFs and, as an option, other languages. Answers cite the file, and the page for PDFs. Search combines meaning and keywords, and its index stays on your computer. Summaries cover long files too: the model takes notes on each part, then writes the summary from the notes. For spreadsheets, totals, averages, counts and lists of rows are worked out by code over every row.
- **Conversation memory:** each conversation has a thread ID and is kept in memory or in SQLite. Both interfaces list the 20 most recent ones, so you can reopen, rename, download as Markdown or delete them. Deleting a conversation also deletes its uploaded documents.
- **Memory across conversations:** tell the chatbot about yourself, such as your name or home city, and later conversations know it. Each reply says what was saved, and you can list and delete what it keeps.
- **Five model providers:** Gemini, Ollama, Anthropic, OpenAI and Azure OpenAI, chosen in `.env`.
- **Two interfaces:** a Streamlit web chat with streaming replies, and a command-line chat. Each reply shows which agent answered and how many tokens it used.
- **Backup model:** it takes over when the main model fails, and races it when routing is slow. It can come from another provider, in case the whole main one is down.
- **Source links:** if an answer used a web search or a page it read but cites none of them, the code adds links to the pages that share the most numbers and names with the answer. If no page matches, it says so.
- **Clear errors:** temporary failures are retried, and the rest are explained in plain words.
- **Optional logins, encryption and HTTPS:** add users to give each one their own conversations, set a key to encrypt the saved data, and use HTTPS with Docker to open the chat to other devices on your network.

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
    Router --> Documents["Document agent"]
    Research <--> Search["web_search<br/>read_page"]
    Travel <--> Search
    Math <--> Calc["calculate<br/>summarize_numbers"]
    Documents <--> Files["search_documents<br/>read_document<br/>summarize_document"]
    Files <--> Store[("Document store<br/>memory or SQLite")]
    Coding --> Done
    Research --> Done
    Math --> Done
    Travel --> Done
    Writing --> Done
    Documents --> Done
    Memory[("Checkpointer<br/>memory or SQLite")] -.->|saves state after each step| Router
```

| File | Purpose |
|---|---|
| `app/graph.py` | Connects the router, agents and tools |
| `app/agents/` | The router, the specialists and the registry that lists them |
| `app/tools/` | Web search, page reading, the calculator, document search and spreadsheet calculations |
| `app/documents/` | Reads uploaded files, splits them into passages and searches them |
| `app/llm.py` | `get_llm()`, the only place that knows the provider |
| `app/errors.py` | Turns provider errors into plain messages |
| `app/history.py` | Chooses which past messages the models see |
| `app/memory.py` | Chooses where conversations are stored |
| `app/chat.py` | Turns the graph's stream into simple events for user interfaces |
| `app/race.py` | Starts the backup model when the main one is slow or fails |
| `app/sources.py` | Adds the best matching search links to answers that don't cite any |
| `app/user_facts.py` | Keeps facts about the user across conversations |
| `app/usage.py` | Counts the tokens of every model call made for a reply |
| `evals/` | Measures routing, answers and document search |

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

On the command line, Ctrl+C stops a reply that is taking too long, and `exit` quits. Each reply ends with the tokens its model calls used. These commands manage your conversations and memory. In the web chat, use the sidebar: the ⋮ menu next to a conversation renames it, downloads it or deletes it.

| Command | Purpose |
|---|---|
| `/new` | Start a new conversation |
| `/list` | List recent conversations with their IDs |
| `/open <ID>` | Continue a conversation |
| `/delete <ID>` | Delete a conversation and its documents, after asking |
| `/rename <title>` | Rename this conversation. Its first question is the title until then |
| `/export [file]` | Save this conversation as a Markdown file, named after its title unless you give a name |
| `/memory` | List the facts kept about you, with their numbers |
| `/forget <number>` | Delete one of those facts |

Try these in order:

1. `What is 15% of 840?`
2. `now double that`
3. `Write a Java method that reverses a string`
4. `What is the latest stable version of Python?`
5. `Plan a 2-day trip to Hampi from Bengaluru`

## Run with Docker

Instead of installing Python, you can run the web chat with [Docker](https://docs.docker.com/get-docker/). Create `.env` as in Setup, then:

```bash
docker compose up --build
```

Open http://localhost:8501. The port is only open to your own computer, because the app has no login. If 8501 is in use, start it with `PORT=8502` set. Conversations and uploaded documents are kept in the `chatbot-data` volume, so they survive restarts. `docker compose down -v` deletes them.

For the command line, run `docker compose run --rm chatbot python cli.py`. To add a login user, run `docker compose run --rm chatbot python -m app.users add alice`. To use Ollama on your computer, set `OLLAMA_BASE_URL=http://host.docker.internal:11434`, because `localhost` inside the container is the container itself.

### Use it from other devices (HTTPS)

To open the web chat from your phone or another computer on your network, start it with [Caddy](https://caddyserver.com) in front of it, which adds HTTPS. Set `HTTPS_HOST` in `.env` to this computer's address on your network, such as `192.168.1.20` (`ipconfig` on Windows or `ip addr` on Linux shows it), then:

```bash
docker compose -f compose.yaml -f compose.https.yaml up --build -d
docker compose exec chatbot python -m app.users add alice    # logins are required in this setup
```

Open `https://<HTTPS_HOST>:8543` on the other device. Set `HTTPS_PORT` to use another port.

- **Logins are required.** Anyone on your network can reach the app this way, so it shows nothing until a user exists.
- **Trust the certificate once on each device.** A home network has no public domain to get a certificate for, so Caddy makes its own. Until a device trusts Caddy's root certificate, browsers show a warning. Copy the root certificate out with `docker compose -f compose.yaml -f compose.https.yaml cp https:/data/caddy/pki/authorities/local/root.crt caddy-root.crt`, then install it: on Windows, open it and choose to place it in "Trusted Root Certification Authorities"; on Android and iPhone, look for "Install a certificate" or "Certificate Trust Settings" in Settings. It stays valid as long as the `caddy-data` volume is kept.
- The app's own port, 8501, stays closed to the network. Only HTTPS is open.
- Your computer's firewall may need to allow the port. Your address on the network can change unless your router gives this computer a fixed one, and the certificate is only for the address in `HTTPS_HOST`.

## Ask about your files

In the web chat, add files in the sidebar. On the command line, use:

| Command | Purpose |
|---|---|
| `/upload <file>` | Add a file, or replace one with the same name |
| `/files` | List this conversation's files |
| `/remove <file name>` | Delete a file from this conversation |

To try it, upload `evals/files/supply_agreement.pdf`, a fictional contract, and ask `What is the penalty for late delivery?`

- Files can be up to 10 MB, and PDFs up to 300 pages.
- Each conversation sees only its own files.
- From Word files, only paragraphs and tables are read, not headers, footers or text boxes.
- **Spreadsheets:** each sheet becomes a table, with the first row that has text as its column names. The `analyze_table` tool works out counts, sums, averages, minimums and maximums, lists rows and distinct values, filters rows and groups them, such as the sum of Amount for each Region or each month. A file can have up to 20,000 rows. Search finds only the first 1,000, which takes about 20 seconds to index, but calculations always cover every row. Excel formulas give the value Excel last calculated, and files written by other programs may have none. Dates typed as text, such as 01/03/2026, 1-3-26 or 1 Mar 2026, are read as dates. Whether 01/03/2026 is 1 March or 3 January is decided from the whole column: a date such as 25/03/2026 shows that the day comes first. Only if every date fits both ways is `DATE_ORDER` used, and the agent is told it was a guess. Old .xls files can't be read, so save them as .xlsx. To try it, upload `evals/files/orders.csv` and ask `Which product has the highest total Amount?`
- **Scanned PDFs:** pages without text are read with text recognition (RapidOCR), on your computer. It takes about 3 seconds a page, so up to 50 scanned pages are read per file. It reads English and Chinese, and can misread small or blurry print.
- **Languages:** search is made for English. For documents or questions in other languages, set `DOCUMENT_LANGUAGES=multilingual`. It uses Google's `embeddinggemma-300m`, which searched best in English, French and Hindi in a test, but downloads about 1.24 GB and makes uploads about 3.5 times slower. Saved documents are re-indexed automatically when you switch.
- The first upload downloads the search model, about 65 MB in English, which then runs on your computer.
- The passages used in an answer are sent to your model provider, so don't upload confidential files if you use Gemini's free tier.

## Configuration

Set these in `.env`, then restart the app.

| Setting | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `ollama`, `anthropic`, `openai` or `azure_openai` |
| `LLM_MODEL` | depends on the provider | Required for `openai`. Not used by `azure_openai`, which uses its deployment name |
| `MEMORY_BACKEND` | `memory` | `sqlite` keeps conversations and uploaded documents after a restart |
| `TAVILY_API_KEY` | none | Searches with Tavily when the free engines return nothing |
| `SEARCH_BACKEND` | `duckduckgo,yahoo` | Free search engines, used first |
| `LLM_BACKUP_PROVIDER` | the same provider | Take the backup from another provider. Its API key must be set too |
| `LLM_BACKUP_MODEL` | `gemini-3.1-flash-lite` for Gemini, none for others. With another provider, that provider's default model | The backup model. `none` turns it off. Required if `LLM_BACKUP_PROVIDER` is `openai`. `azure_openai` uses its deployment name, and can't back itself up |
| `LLM_BACKUP_AFTER_SECONDS` | `6` | How long the router waits before also asking the backup |
| `LLM_TIMEOUT_SECONDS` | `60` | Time limit for each attempt. At most 30 for the main model if there is a backup |
| `LLM_MAX_RETRIES` | `2` | Retries after a temporary failure. With a backup, only the backup retries. Not used by Ollama |
| `DOCUMENT_LANGUAGES` | `english` | `multilingual` searches documents in about 100 languages, with a larger model |
| `DATE_ORDER` | `day_first` | How to read a spreadsheet date such as 01/03/2026 when its column doesn't show it. `month_first` reads it as 3 January |
| `DATA_ENCRYPTION_KEY` | none | With `sqlite`, encrypts the saved conversations, documents and remembered facts. At least 16 characters |
| `USERS_PATH` | `data/users.json` | Where web chat logins are kept |
| `REQUIRE_LOGIN` | `false` | Show nothing in the web chat until a user exists. The HTTPS setup turns it on |
| `REMEMBER_FACTS` | `true` | `false` stops the chatbot from keeping facts about you across conversations |
| `FACTS_PATH` | `data/facts.db` | Where those facts are kept, with `sqlite` |
| `LOG_LEVEL` | `INFO` | `DEBUG` shows full error details |

For more reliable web search, create a free key at https://app.tavily.com and set `TAVILY_API_KEY`. In December 2026, the free plan included 1,000 searches a month and needed no credit card. The app tries the free search engines first, then Tavily, then Wikipedia. Queries go to Tavily only when the free engines return nothing.

### Encrypt saved data

With `MEMORY_BACKEND=sqlite`, set `DATA_ENCRYPTION_KEY` to a long random value, such as the output of `uv run python -c "import secrets; print(secrets.token_urlsafe(32))"`. The files in `data/` are then encrypted with SQLCipher, including the document search index and the remembered facts. Files saved before you set the key are encrypted the next time the app starts. **Keep the key somewhere safe: without it, the saved data can't be read.** Exported conversations are not encrypted.

### Logins

The web chat has no login until you add a user:

```bash
uv run python -m app.users add alice      # asks for a password of at least 10 characters
uv run python -m app.users list
uv run python -m app.users remove alice
```

With at least one user, the web chat asks for a name and password, and each user sees only their own conversations and documents. Passwords are stored only as scrypt hashes. After 5 wrong passwords, a name is locked for 5 minutes. Refreshing the page logs you out. The command line has no login, because whoever runs it can already read `data/`. It lists every user's conversations, and conversations from before logins were added are only listed there. Removing a user also deletes the facts remembered about them.

### Memory across conversations

When you tell the chatbot something lasting about yourself, such as "I live in Pune" or "keep your answers short", it saves it, and every later conversation knows it. The reply says what was saved, such as "Saved to memory: Lives in Pune". To delete a fact, use the delete button under Memory in the sidebar, `/forget` on the command line, or just say "forget where I live". If you say "I've moved to Mumbai", the old city is replaced.

- The router picks the facts out while it chooses an agent, so this costs no extra model call.
- It doesn't save details of a one-off task, facts about other people, or secrets. Facts that look like passwords, PINs or card numbers are refused by the code too, even if the model picks them out.
- Each user has their own facts. Without logins, the web chat and the command line share one list.
- At most 50 facts are kept, and the oldest goes first. They are sent to the model provider with every message. Set `REMEMBER_FACTS=false` to turn this off.

`.env.example` lists the keys each provider needs. With SQLite, both interfaces share the same conversations and keep them after a restart. To start the command line in one of them, use `uv run cli.py --thread <id>`.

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
uv run ruff check .            # code style and likely bugs
uv run ruff format --check .   # formatting; without --check it fixes it
```

The tests use a scripted fake model, so they need no API key or network. GitHub Actions runs them on Python 3.11 and 3.12 for every push and pull request, and checks the code with [ruff](https://docs.astral.sh/ruff/). The rules are in `ruff.toml`.

## Routing evaluation

```bash
uv run python -m evals.routing
```

This sends 63 labelled messages to the real router and compares its choices with the expected agents. The messages include tricky ones ("Write a program that calculates the EMI for a loan" is coding, not math) and follow-ups ("make it cheaper"). It uses your API quota and takes several minutes.

Latest result: **63 of 63 correct** with `gemini-flash-lite-latest` on 16 December 2026. See the [full report](evals/routing_results.md).

This is a small set written by the project's author, so it catches regressions but doesn't prove that routing is perfect. It checks only the choice of agent, not the quality of the answers. To extend it, add lines to `evals/routing_cases.jsonl`, ideally real messages that were routed wrongly.

## Answer evaluation

```bash
uv run python -m evals.answers
```

This asks the whole chatbot 30 questions, 8 of them about uploaded files, 2 of those about a spreadsheet, and checks each answer for the right facts, agent, tool and source links. For the latest versions of Python and Node.js, it compares the answer with python.org and nodejs.org.

Latest full result: **30 of 30 passed** on 27 December 2026, with a median reply time of 5.5 seconds. See the [full report](evals/answer_results.md). The Python and Node.js questions are checked against the latest versions on the official sites. Asked 12 times, the Python question was right 11 times when the agent had only search snippets, and 12 times once it could read python.org with `read_page`. The checks look for key facts, so they don't judge style or every detail.

## Retrieval evaluation

```bash
uv run python -m evals.retrieval
```

This checks whether document search finds the passage that answers each of 20 questions about 3 fictional contracts. It needs no API key. The agent receives the top 5 passages, and the right one was among them for **20 of 20** questions. See the [full report](evals/retrieval_results.md).

On this small set, searching by meaning alone ranked slightly better than the combined search the app uses (mean reciprocal rank 0.83 against 0.79). Both found every answer in the top 5.

## Speed

In a test of 24 messages on Gemini's free tier, the median full reply took 4.2 seconds, the slowest took 21, and none failed. An earlier test, before the backup model and instant greetings, had a median of 10.5 seconds and 2 failures. The two tests ran at different times and Gemini's own speed varies a lot, so the difference can't be credited to the code alone.

## Design decisions

- **The calculator never uses `eval()`.** It parses the expression and allows only listed arithmetic operations, with size limits so an input like `9**9**9` can't freeze the app.
- **Models see a shorter history than the one stored.** They get the last 10 answered turns as plain text. This limits cost, and no agent receives another agent's tool calls.
- **Retries are left to the provider libraries.** They already retry with backoff, and a second loop would multiply the attempts.
- **Providers see each other's tool calls as text.** Gemini, for example, rejects tool calls that it didn't write. If the backup comes from another provider and takes over mid-answer, the results so far are passed on as plain text.
- **Tavily is the second choice for search.** In a comparison of five searches, the free engines returned results for only two, but found official sites. Tavily answered all five, mostly with blogs and small sites.
- **Pages are read only from public addresses.** The model picks which page to read, often from search results, which anyone can write. So `read_page` refuses this computer, private networks and cloud metadata addresses, and checks each redirect too. Otherwise a page could make the app read the web chat or a router's admin page.
- **Spreadsheet arithmetic is done by code.** Search returns only a few rows, so a total added up by the model from search results would usually be wrong. The model chooses the column, filters and grouping, and `analyze_table` calculates over every row.
- **The router keeps the memory.** It reads every message anyway, so asking it to pick out facts about the user adds no model call, unlike a separate step after each reply.
- **Only the router races two models.** Racing the specialists would stream two answers at once, so their backup starts only after a failure.

## Limitations

- Free search engines often block automated requests. The app then uses Wikipedia, which may be less current. Set `TAVILY_API_KEY` to search with Tavily before that.
- The web app accepts connections only from your own computer, unless you use the HTTPS setup with Docker. Without users, anyone who opens it on your computer can see every listed conversation.
- The model decides which facts to remember, so it can miss one or save one wrongly. Check the Memory list now and then.
- Without `DATA_ENCRYPTION_KEY`, conversations and document text are stored unencrypted in `data/`.
- Text recognition reads English and Chinese printed text. Handwriting, and other scripts in scanned pages, are read poorly or not at all.
- A summary of a long document makes one extra model call for every 12,000 characters, and covers at most 25 of those parts, about 100 to 150 pages. In a test, a 65,000-character file took 43 seconds. Details in a summary can be wrong, so check figures against the file. Document answers flag numbers that appear nowhere in the uploaded files, but a number that is in the file and used wrongly, such as a wrong range, isn't flagged.
- `read_page` reads the HTML a site sends, without running JavaScript, so pages that build their text in the browser come back empty. It keeps the first 12,000 characters of a page.
- Answers can be wrong. Links added by the code are chosen by matching words and numbers, so they aren't proof of each statement.
- Token counts include every model call that finished before the reply, but not a racing router call that finishes after it.
- By default, the backup comes from the same provider, so it doesn't help if the whole provider is down. Set `LLM_BACKUP_PROVIDER` to avoid this.
