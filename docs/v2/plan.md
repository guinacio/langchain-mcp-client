# v2 plan

Status: proposal. No v2 code exists yet.
Everything here was checked on 2026-12-24 unless a line says otherwise.
v1 means `main` at commit `60922b8`, version 0.5.0.

How to read the claims:

- **Ran**: I ran it and saw the result.
- **Read**: I read it in the code or on the linked page, but did not run it.
- **Not documented**: I did not find it in the project's own docs. It may still exist.

## 1. Aim

Connect an MCP server, try its tools, resources and prompts by hand, and watch a model of your choice use them, in a small Streamlit app.

The new name is **streamlit-mcp-playground**. The owner renames the repository when v2 is published.

## 2. What v1 does

### 2.1 Keep, drop, new

| Feature | v1 | v2 | Why |
|---|---|---|---|
| Streamlit app | Yes | Keep | It is the concept. |
| OpenAI, Anthropic, Google, Ollama | Yes | Keep | Owner decision. |
| Fetch the model list from the provider | Yes, with hard-coded lists as well | Keep the fetch, drop the lists | The lists go out of date. |
| Several servers at once | Yes, SSE only | Keep, new transports | Core use. |
| Tool form built from the schema | Yes | Keep, rewritten | It sends wrong values today. See 2.2. |
| Streamed chat with tool trace | Yes | Keep, rewritten | The trace loses arguments today. |
| Server URL checks | Yes | Keep the policy, extend it | The rules are good. They have gaps. |
| Chat export | Yes | Keep, one JSON file | Simple history. |
| SSE transport | The only transport | Drop | Deprecated in the spec. See 4.1 and question 2. |
| SQLite conversations, memory modes, history tool | Yes | Drop | Owner decision. |
| Config save, load and export tab | Yes | Drop | A server list file replaces it. |
| Tool presets, statistics, test history | Yes | Drop | The call log covers the useful part. |
| File attachments in chat | Images, PDF, text | Drop from 2.0 | Not about MCP. See question 6. |
| About tab | Yes | Drop | The README does this. |
| stdio transport | No, listed as future work | New | Many servers are local commands. |
| Streamable HTTP | No | New | Current standard HTTP transport. |
| Auth: bearer token, custom header, OAuth | No. `headers` is always `None` | New | Many remote servers need it. |
| Browse resources and prompts | No | New | Owner decision. |
| Elicitation | No | New | A server can ask the person a question. |
| Structured output and schema check | No | New | Part of the current spec. |
| Approval before a tool runs | No | New | Tools can change data. |
| Stop button | No | New | A long run must be stoppable. |

### 2.2 Problems found in v1

I ran these eight against v1 code with a fake model and a small server:

1. **A tool can run twice.** If streaming fails, the whole turn runs again without streaming (`src/tab_components.py:717-738`). In my test `delete_row(7)` ran two times.
2. **The streamed trace has no arguments.** It stores `"input": {}` (`src/tab_components.py:699-704`).
3. **"Persistent" agent memory is not persistent.** `src/database.py:196` awaits a context manager. The error is hidden, and `src/agent_manager.py:125-134` falls back to memory in RAM.
4. **With memory off, the model forgets every turn.** Off is the default (`src/ui_components.py:423-425`). Only the last message is sent (`src/agent_manager.py:56-58`), while the screen shows a conversation.
5. **Some answers disappear.** An answer that ends in `[]` is dropped (`src/agent_manager.py:363-367`).
6. **An untouched form sends invented values.** Examples: `limit: 0`, `note: ""` (`src/tab_components.py:1225-1282`). Enum, object and nullable fields become text boxes.
7. **"Apply preset" raises an exception** (`src/tab_components.py:1320-1326`). It changes a widget value after the widget exists.
8. **All browser sessions share one connection manager** (`src/mcp_client.py:23`, `50-60`). When one person connects with another config, the previous connection closes (`100-103`).

I found these by reading:

- The URL check resolves the name first and connects later. Nothing pins the address or checks redirects (`src/mcp_client.py:368-412`).
- Importing a conversation runs the agent on the imported messages (`src/agent_manager.py:515-522`).
- Tools with some schemas are removed for Gemini without a message (`src/agent_manager.py:147-151`).
- The app patches the event loop with `nest_asyncio` (`app.py:13`).
- Tracebacks are shown in the page (`src/tab_components.py:733`). A font is loaded from Google (`src/tab_components.py:316`).
- The container listens on all interfaces (`Dockerfile:29`), and the app has no login. The compose file does publish it on `127.0.0.1` only (`docker-compose.yml:9`).

v1 has about 7,000 lines in `src/`. The two test files cover URL validation and database isolation only.

## 3. What already exists

| Project | What it is | Overlap |
|---|---|---|
| [MCP Inspector](https://github.com/modelcontextprotocol/inspector) ([docs](https://modelcontextprotocol.io/docs/2026-07-28/tools/inspector)) | The official tool. Web, command line and terminal. Needs Node. Tools, resources, prompts, apps, protocol log, OAuth. | Covers the tool tester and goes much deeper. Chat with a model is not documented in its list of web tabs. |
| [MCPJam Inspector](https://github.com/MCPJam/inspector) | Open source, run with `npx` or hosted. Chat with real models, traces, manual calls, OAuth debugger, evals, MCP Apps. | Covers almost all of this idea, and more. |
| [mcp-use](https://github.com/mcp-use/mcp-use) | TypeScript framework with a built-in inspector. | Partial. |
| [langgraph-mcp-agents](https://github.com/teddynote-lab/langgraph-mcp-agents) | Streamlit and LangGraph agent with MCP tools. | The closest in stack. It uses `langchain-mcp-adapters`, which is no longer maintained. |

A web search also showed small Streamlit projects such as `Elkhn/mcp-playground` and `Homin0321/mcp-chat`. I did not open them.

**Is v2 different enough?**

- For people who build MCP servers for a living: no. MCP Inspector or MCPJam serves them better. The README should say so and link to both.
- For Python people: yes, in a narrow way. It runs with `pip` or `uv` and no Node. It works with a local Ollama model. The code is small enough to read, fork and change.
- It can also be a working example of current LangChain and current MCP together. The Streamlit example above uses the retired adapter.

So v2 should stay small and readable. It should not chase the feature list of MCPJam.

## 4. Research

### 4.1 MCP

The latest revision is [2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/). See its [changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog) and [deprecated list](https://modelcontextprotocol.io/specification/2026-07-28/deprecated).

| Topic | What the spec says | v2 |
|---|---|---|
| Sessions | No `initialize` and no `Mcp-Session-Id`. Each request carries its version and capabilities. | Support both this ("modern") and older ("legacy") servers. The client library detects which. |
| Transports | stdio and Streamable HTTP are standard. | Both. |
| HTTP+SSE | Deprecated. | Not in v2. |
| Authorization | Optional, for HTTP. Clients must use Protected Resource Metadata. Dynamic Client Registration is deprecated in favor of Client ID Metadata Documents. Pre-registered clients should be supported. | Bearer, custom header, OAuth on a local app. |
| Elicitation | Form mode and URL mode. A server must not ask for secrets in a form. The client should show which server asks and offer decline and cancel. It must not open a URL by itself. | Both modes. |
| How a server asks | It returns an "input required" result. The client sends the request again with the answers. | Handled by the client library, shown in our page. |
| Sampling, roots, logging | Deprecated. New implementations should not add them. | Not in v2. |
| Structured output | `structuredContent` may be any JSON value. Schemas may use any JSON Schema 2020-12 keyword. | Show it and check it against the output schema. |
| UI extension | [MCP Apps](https://modelcontextprotocol.io/extensions/overview) is a stable extension. The host shows server HTML in a sandboxed frame and talks to it. | Not in 2.0. The tool page says that a tool has a UI. |

### 4.2 LangChain and the MCP client

- `langchain-mcp-adapters` is [no longer actively maintained](https://github.com/langchain-ai/langchain-mcp-adapters). Release 0.3.2 requires `mcp<2.0.0`.
- The replacement is [`langchain.mcp`](https://docs.langchain.com/oss/python/langchain/mcp), in `langchain[mcp]`. It is built on FastMCP. The docs say it is **in beta** and the API may change.
- Its docs list prompts and resources as **not supported**. This is a stated limit, not a gap in the docs.
- Tools, errors, annotations and structured content are [documented](https://docs.langchain.com/oss/python/langchain/mcp/tools). In the source, audio content raises `NotImplementedError`.
- The [FastMCP client](https://gofastmcp.com/clients/client) covers tools, resources, prompts, [elicitation](https://gofastmcp.com/clients/elicitation) and [OAuth](https://gofastmcp.com/clients/auth/oauth), for modern and legacy servers.
- The FastMCP OAuth helper opens a browser on the machine that runs the app. It fits a local app. It does not fit a hosted one.
- FastMCP gives a stdio server only a short list of environment variables, plus the ones we name. **Ran**: `OPENAI_API_KEY` did not reach the server.

**Choice:** use the FastMCP client for everything. Use only `as_langchain_tool` from the beta module, in one file. If the beta API changes, one file changes.

### 4.3 Streamlit

v1 pins 1.54.0. The current version is 1.69.0. These features help ([2026 release notes](https://docs.streamlit.io/develop/quick-reference/release-notes/2026)):

- `st.expander(type="step")` for tool calls in a chat.
- `st.chat_input(submit_mode="stop")` for a stop button.
- `st.fragment(run_every=...)` to update one part of the page.
- `st.bottom`, `st.navigation(position="top")` and `st.dialog(position=...)` for layout.
- `st.App`, which accepts Starlette middleware.
- `streamlit.testing` (AppTest) for page tests without a browser.

Two defaults matter for safety. With no `server.address`, Streamlit listens on all interfaces. With no `server.allowedHosts`, it accepts any host name.

## 5. Scope

**In v2.0**

- Servers over stdio and Streamable HTTP, several at once.
- Auth: none, bearer token, custom header, OAuth when the app runs locally.
- Tools: list, filter, form from the schema, JSON editor, result, output check, raw view.
- Resources: list, templates, read. Prompts: list, fill in, preview, send to chat.
- Chat with four providers, streamed text, tool trace, approval, stop.
- Elicitation in chat and in the tool tester.
- History for the open session, with clear and export to JSON.
- A bundled example server that works on first start.

**Not in v2.0**

- SSE, sampling, roots, protocol logging.
- MCP Apps rendering, tasks, skills and other extensions.
- A database, accounts, saved conversations.
- Evals, load tests, comparing models side by side.
- File attachments and audio.
- OAuth on a hosted copy.

## 6. Stack

Checked against PyPI on 2026-12-24. **Ran**: they install together on Python 3.13.

| Package | Version | Use |
|---|---|---|
| `streamlit` | 1.69.0 | App |
| `fastmcp` | 4.2.11 | MCP client and example server |
| `mcp` | 2.4.1 | Pulled in by `fastmcp` |
| `langchain[mcp]` | 1.7.1 | Agent and tool wrapper |
| `langchain-core` | 1.9.6 | Pulled in by `langchain` |
| `langgraph` | 1.3.6 | Agent runtime |
| `langchain-openai` | 1.8.11 | Provider |
| `langchain-anthropic` | 1.9.3 | Provider |
| `langchain-google-genai` | 4.6.1 | Provider |
| `langchain-ollama` | 1.2.0 | Provider |
| `jsonschema` | 4.26.0 | Checks of inputs and outputs |
| `pytest` | 9.2.0 | Tests |
| `ruff` | 0.17.8 | Lint |
| `playwright` | 1.66.1 | A few browser tests |

Python: 3.11 or newer. The ten packages from `streamlit` to `langchain-ollama` allow it. I tested on 3.13 only.
Exact versions go in `uv.lock`. `pyproject.toml` gets lower bounds, and upper bounds for `fastmcp` and `langchain`.

## 7. Architecture

### 7.1 Modules

One package, `streamlit_mcp_playground/`. Only `app.py` and `pages/` import Streamlit widgets.

| Module | Job |
|---|---|
| `app.py` | Page setup, navigation, heartbeat. |
| `pages/` | `chat`, `tools`, `resources`, `prompts`, `add_server`. Draw state and send commands. |
| `types.py` | The shared types in 7.2. No logic. |
| `loop.py` | One background thread with one asyncio loop. `submit(coroutine)` returns a future. |
| `connections.py` | One owner task for each server. Connect, list, call, read, close. |
| `workspaces.py` | Connections and history of one browser session. Lease and cleanup. |
| `asks.py` | Questions that wait for a person: approvals and elicitation. |
| `runs.py` | One chat turn as a task on the loop. Adds events to a list. |
| `models.py` | Four providers: build a model, list models. |
| `forms.py` | JSON Schema to widgets, and widgets to arguments. |
| `security.py` | Rules for commands and URLs. |
| `render.py` | The only place that shows server or model output. |
| `example_server.py` | The bundled server. |
| `testing/fake_model.py` | A scripted model for tests. |

### 7.2 Types to freeze first

These are agreed before any page is written. Chat and the tool tester use the same `ToolCall`, so the trace is the same in both.

```python
@dataclass(frozen=True)
class StdioServer:
    name: str
    command: str
    args: tuple[str, ...]
    env_names: tuple[str, ...]      # names only, values are read at start
    cwd: str | None

@dataclass(frozen=True)
class HttpServer:
    name: str
    url: str
    auth: Literal["none", "bearer", "header", "oauth"]
    header_name: str | None         # the secret itself is never stored here

ConnectionStatus = Literal["connecting", "ready", "needs_sign_in", "failed", "closed"]

@dataclass(frozen=True)
class ServerView:                   # a copy that pages may read
    server: StdioServer | HttpServer
    status: ConnectionStatus
    error: str | None
    protocol: str | None
    tools: tuple[ToolInfo, ...]
    resources: tuple[ResourceInfo, ...]
    prompts: tuple[PromptInfo, ...]

@dataclass(frozen=True)
class ToolCall:
    id: str
    server: str
    tool: str
    arguments: dict[str, Any]
    caller: Literal["model", "person"]
    status: Literal["waiting", "running", "done", "error", "declined", "cancelled"]
    started_at: datetime
    duration_ms: int | None
    content: tuple[ContentBlock, ...]
    structured: Any | None          # any JSON value
    schema_ok: bool | None          # None when there is no output schema
    error: str | None

@dataclass(frozen=True)
class Ask:
    id: str
    kind: Literal["approval", "form", "url"]
    server: str
    call_id: str | None
    message: str
    schema: dict | None
    url: str | None

@dataclass(frozen=True)
class Answer:
    ask_id: str
    action: Literal["accept", "decline", "cancel"]
    content: dict | None

RunEvent = TextDelta | ToolCallChanged | AskOpened | AskClosed | RunFinished | RunFailed
```

`ToolInfo`, `ResourceInfo` and `PromptInfo` hold the name, description and schema from the server. `ToolInfo` also holds the server's annotations.

### 7.3 How a connection survives reruns

Streamlit runs the script again on every click. An MCP client is an async context. It must be opened and closed by the same task, and a stdio server lives only as long as that context. So the connection cannot live in the script.

**The parts**

1. `st.cache_resource` holds one `Runtime` for the process. It owns the background loop and a table of workspaces.
2. `st.session_state` holds only a random workspace id. It is never in the URL.
3. Each server has one owner task on the loop. That task opens the client, waits for a stop signal, and closes the client.
4. A page asks for a `ServerView` and draws it. It never touches the client.
5. A command from a page, such as "call this tool", goes to the loop with `submit`. The page does not wait. A fragment reads the state again about twice a second while something is running.

**When a connection closes**

- A small fragment runs every 30 seconds and renews the lease of the workspace.
- A cleanup task on the loop closes a workspace when its lease is older than 150 seconds.
- "Disconnect", and process exit, close it at once.

I tried the simpler way first: `st.cache_resource(scope="session", on_release=...)`. It is not suitable. Streamlit clears the session cache on every disconnect, even a short one. In my test, a tab closed while connecting also left its server process behind.

**What I ran with a throwaway version of this design**

| Check | Result |
|---|---|
| Same stdio process and state after reruns | Pass |
| A running call survives a rerun and finishes | Pass |
| Dropped browser connection, then back | Pass. Same workspace, same process. |
| Tab open and idle for longer than the lease | Pass |
| All tabs closed, one of them while connecting | Pass. 0 processes left after 9.2 s with an 8 s test lease. |
| Stop during a tool call, then call again | Pass. Same process answered. |

Not tested: the real 30 and 150 second values, a browser that slows timers in a background tab, and Windows.

**A chat turn**

- `runs.py` starts one task for each turn. It streams the LangChain agent and adds `RunEvent` items to a list.
- The page only reads the list. A rerun cannot start the turn again.
- A failed turn stays failed and says so. There is no silent second try. This removes v1 problem 1.
- The full message list of the session is sent on each turn. This removes v1 problem 4.
- Stop cancels the task.

**Questions for the person**

- An approval or an elicitation creates an `Ask` and waits for an `Answer`. The page draws the `Ask`. This survives reruns.
- **Ran**: the same handler works for modern and legacy servers.
- **Ran**: on legacy connections, the time a person needs to answer counts against the client timeout. So we set no client timeout. We use our own clock, and it pauses while an `Ask` is open. That clock is not built or tested yet.

## 8. Security

This app starts programs and sends requests for the person who uses it. The safe default is one person on their own computer.

### Network defaults

- The app listens on `localhost` only, and `server.allowedHosts` is set.
- **Ran**: Streamlit alone still answered a normal page request with a wrong host name. `st.App` with `TrustedHostMiddleware` refused it, for HTTP and WebSocket. Use that.
- Error details are not shown in the page.

### stdio servers

A stdio server is a command that runs on the host with the rights of the app. There is no sandbox.

- Allowed when the app listens on `localhost` only.
- Otherwise off. The operator can turn it on with `MCP_PLAYGROUND_ALLOW_STDIO=1`. The README explains that every visitor can then run commands.
- The command and its arguments are a list. No shell is used.
- Before the first start, the page shows the exact command, folder and variable names, and asks. It asks again when any of these change.
- A command never comes from a URL parameter, a model or a server. A command from an imported file needs the same confirmation.
- Only variables that the person names are passed on.
- The bundled example is the one exception. Its command is fixed in the code, so it starts without the question, also where stdio is off.

### API keys and tokens

- They come from the environment or from a password field.
- They stay in memory for the session. They are not written to disk, logs or exports.
- The page shows where a key came from, never its value.
- They are never passed to an MCP server. A server's own token goes only to that server's origin.
- On a shared copy, keys from the environment would be spent by every visitor. When the app does not listen on `localhost`, environment keys are off unless the operator turns them on.

### URLs the server fetches

- Only `http` and `https`, with no user name or password in the URL.
- Plain `http` only for loopback, and for private addresses that the operator allowed. A shared copy does not allow loopback.
- Link-local and cloud metadata addresses are always blocked. Private addresses need an opt-in by the operator.
- The same rules apply to every redirect and to every OAuth discovery URL.
- The connection uses the address that was checked. This closes the gap in v1. It needs a custom HTTP transport, which is not tested yet.
- The app does not fetch the URL of an elicitation. It shows the full address, marks the domain, and lets the person open it.

### Output from servers and models

- Tool output, names and descriptions are untrusted. They are shown with `st.text`, `st.code`, `st.json` or `st.dataframe`.
- Never `unsafe_allow_html`.
- The design in section 13 draws some of this in our own component. The rules for that are in 13.3.
- **Ran**: `st.markdown` loaded a remote image from model text. A server could use this to leak data through a model answer. So images in model markdown are turned into plain links.
- Images from tools are shown from their bytes, after a type and size check. Long output is cut, with a download button.
- Tool output can also contain instructions for the model. The app cannot prevent that. Approval limits the harm.

### Approval

- Default: ask, unless the server marks the tool as read only.
- The spec says that clients [must treat these marks as untrusted](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) unless the server is trusted. A bad server can lie. So "Always" is one of the choices, and the page explains this.
- The question shows the server, the tool and the full arguments.
- A tool that a person starts from the tool page does not ask, except when it is marked destructive.

## 9. Tests without an API key

**Example server.** A small library desk, started over stdio or HTTP. It has a read-only tool with structured output, a tool that changes data, a destructive tool, an elicitation, an image, an error, a slow tool with progress, two resources, one template and two prompts. It is also the first thing a new user sees.
**Ran**: a server must ask in a different way on modern and legacy connections. The example must support both.

**Fake model.** It plays a script: text, tool calls, or an error in the middle of a stream. `GenericFakeChatModel` in `langchain-core` 1.9.6 has no `bind_tools`, so we write a small class. **Ran**: this works with `create_agent`.

**The demo.** The fake model is also offered in the app as "Scripted demo, no model". A person can then see a full trace with no key and no Ollama.

| Level | What it covers |
|---|---|
| Unit | Forms, URL rules, command rules, rendering, export. |
| In memory | Tools, resources, prompts and elicitation against the example server. |
| Integration | The same over real stdio and real HTTP. Lease, cleanup, stop, auth headers. |
| Page | AppTest for each page with the fake model. See 9.1 for its limits. |
| Browser | A few Playwright tests: reconnect, approval, elicitation, stop. |

Each v1 problem in 2.2 that still applies gets a test. The most important ones: a tool runs once when streaming fails, the trace has the arguments, an unset field is not sent, and two sessions do not share a connection.

CI runs all of this on Linux, plus the unit and stdio tests on Windows and macOS.

**What I already ran:** the agent with approval, decline, elicitation and a full trace, on modern and legacy servers, with a fake model.
**What nobody has run yet:** real provider calls, a real OAuth sign-in, Docker, Windows.

### 9.1 AppTest and the design scripts

On the owner's machine (Windows 11, Streamlit 1.69.0) AppTest timed out after 40 s on directions 1, 2 and 3. They worked in a browser there.

**Ran**, on Linux with Python 3.12 and 3.13:

- All four directions finish without an exception. A first run took 0.4 to 1.1 s, and 4.4 s in a new environment.
- Another working folder, a second run, a page change, the dialog, the first-run state and pytest made no difference.
- Turning on Streamlit's own Windows branches, or a cp1252 console, made no difference. That is not the same as a test on Windows.
- **The cause is not found.** It does not happen here, and I have no Windows machine.

What narrows it down:

- **Ran**: after the timeout, AppTest asks the script to stop and waits for its thread. A script that slept for 7 s with a timeout of 2 s gave the timeout error after 7 s. A script that is blocked for good never gives the error. So if the error came from AppTest itself, the script was slow or ran again and again. It was not stuck.
- **Ran**: on the first run, the script thread also imports pandas, NumPy and pyarrow, about 530 imports. That time counts against the timeout. A slow first import, for example with a virus scanner, would fit. This is a guess.

To find out, run this on the Windows machine. After 10 seconds it prints where each thread is:

```
cd docs/v2/design
uv run --no-project --with streamlit==1.69.0 python apptest.py 4
```

What it means for the page tests:

- Import pandas in `conftest.py`, before the first AppTest, so that the import is not part of the timeout. Set a timeout of 30 s.
- Run one AppTest on Windows in CI from the first step of the work. If it still times out, page tests stay on Linux, and Windows uses the browser tests.
- **Ran**: AppTest sees our component as an unknown element. It cannot click "Allow once", "Use in chat" or a page link. Page tests set the state or call the command function, then check the state. Real clicks belong in the browser tests.

## 10. Keeping v1

1. Tag the last v1 commit on `main` as `v1`. Today that commit is `60922b8`. The repository has no tags now.
2. Do not create a branch with the same name. Git would then have two meanings for `v1`. A branch can be made from the tag if v1 ever needs a fix.
3. Build v2 on its own branch. Replace the content of `main` only when v2 is ready, with a normal merge. The history stays.
4. The README links to the tag and lists what v2 no longer does.

I have not created a tag or changed `main`.

## 11. Order of work

1. Types, loop, connections and workspaces, with the example server and tests.
2. Tools page and forms.
3. Models, runs and chat with trace, approval and stop.
4. Resources, prompts and elicitation.
5. HTTP auth and OAuth.
6. README, Docker, CI, and a check with each real provider.

## 12. The three looks

Each one is a small script with fake data. See [`looks/`](looks/). To run one:

```
cd docs/v2/looks
uvx --from streamlit==1.69.0 streamlit run a.py
```

They share the same colors, so only the layout differs.

| | A, "Pages" | B, "Bench" | C, "Log" |
|---|---|---|---|
| Idea | Servers in a sidebar. One page for each job. | Catalogue, work area and inspector side by side. | One numbered log for chat and manual calls. |
| Chat | [a.png](looks/a.png) | [b.png](looks/b.png) | [c.png](looks/c.png) |
| Tool tester | [a-tools.png](looks/a-tools.png) | [b-tools.png](looks/b-tools.png) | [c-tools.png](looks/c-tools.png) |
| Good | Uses Streamlit's own layout. All servers and their state are always visible. The chat box stays visible in a 1024x768 window. | Chat and call details are visible together. | Shows exactly what happened, in order. |
| Weak | Details of a call open inside the chat, so long results push the text down. | Needs fixed pane heights. In a 1024x768 window the chat box is below the visible area. | Long sessions become long pages. Large tool forms do not fit at the bottom. |

The owner chose A, with a new design. See section 13.

Why I recommended A: it is the easiest to understand on first use and the easiest to maintain. Two ideas can move into it: a side panel with the full call details from B, and "Use in chat" for a manual result from C.

## 13. The design of A

Four directions, each a script with fake data. They keep the structure of A: servers in the sidebar, one page for each job. All of them have a side panel with the full details of a call, and "Use in chat" on a manual result.

To run one:

```
cd docs/v2/design/4
uvx --from streamlit==1.69.0 streamlit run app.py
```

Add `?state=empty` to the address to see the first run. The scripts need Python 3.12 or newer. On 3.11 they stop with a syntax error, because they reuse quotes inside f-strings. The v2 code must avoid that, or section 6 must ask for 3.12.
[`design/review.md`](design/review.md) lists what each review round found.

### 13.1 The first three directions

| | 1, "Instrument" | 2, "Studio" | 3, "Folio" |
|---|---|---|---|
| Type | IBM Plex Sans and Mono | Figtree, JetBrains Mono | Source Serif 4, Instrument Sans, JetBrains Mono |
| Color | White and cool grey, cobalt. Amber only for approval and warnings. | Sage canvas, evergreen. One color for each server. | Plum and pink. |
| Density | High | Medium | Low |
| Surface | Thin lines, 4px corners, no shadows on the page | Raised rounded cards | Solid blocks, no lines around them |
| Page links | Tabs at the top, with counts | Switcher at the top | In the sidebar |
| Tool calls in chat | Rows on a shared time axis | One card for each call | A block with the result table in it |
| Chat | [light](design/1/chat.png), [dark](design/1/chat-dark.png), [small](design/1/chat-small.png) | [light](design/2/chat.png), [dark](design/2/chat-dark.png), [small](design/2/chat-small.png) | [light](design/3/chat.png), [dark](design/3/chat-dark.png), [small](design/3/chat-small.png) |
| Other pages | [tools](design/1/tools.png), [add server](design/1/add-server.png), [first run](design/1/first-run.png) | [tools](design/2/tools.png), [add server](design/2/add-server.png), [first run](design/2/first-run.png) | [tools](design/3/tools.png), [add server](design/3/add-server.png), [first run](design/3/first-run.png) |
| Weak | The least warm of the three. | Cards use space. Many servers make the sidebar scroll early. It has the most custom CSS on Streamlit's own layout. | Large text and result tables make a long chat long. The colors are a strong choice that not everyone will like. |

The owner's verdict: "I liked 1 precision and info density with 2 design. could we have a mix of the 2?" Direction 4 is the answer.

**Direction 4, "Workbench".** [Chat](design/4/chat.png), [dark](design/4/chat-dark.png), [small](design/4/chat-small.png), [tools](design/4/tools.png), [add server](design/4/add-server.png), [first run](design/4/first-run.png).

| From 1 | From 2 | New, or a choice between them |
|---|---|---|
| One row for each model and tool step, on one time axis for the turn, with durations in one column | Figtree and JetBrains Mono, sage and evergreen, light and dark | The time axis has a scale in seconds, and a row for the model's last step. |
| Exact tool names in monospace. The friendly title is only in the approval question. | Raised cards and round buttons | One card for a whole list, not one for each row. Corners are 12px, not 16 to 24px. |
| Transport and tool count in the server list | A color and an icon for each server | The color is also the color of the time bars. The connection state is a dot on the icon. |
| Counts on the page links | The page switcher | It starts at the left edge of the content, so it does not move when the panel opens. |
| Facts, arguments, result, request and response in the side panel, all visible together | The floating panel and its segment buttons | The four facts are in one row. |
| Row height in the tool list, and one line for the result status | Question bubbles, and an approval card with a gold edge | Arguments are small labels that wrap. "Changes data" and "Destructive" are written out. Read only tools have no mark in the list. |

At 1440x900 with the panel open, the chat shows both turns, both traces and the whole approval card. In 1 the approval card ends at 679px from the top. In 4 it ends at 728px, and the two time scales (44px) and the extra model row (24px) account for that. The chat box starts at 820px in both.

What it gives up:

- The larger type and wide spacing of 2.
- The arguments below each call in the chat. They are in the panel and in the approval.
- The kind of a read only call in the trace. 1 shows an icon for it.
- The pill shape of the chat box. It uses the corners from the theme, so that no selector names a Streamlit internal.
- Room for long names. In the trace and the server list they are cut, with the full name in a tooltip.

**Recommendation: 4.**

Directions 1 and 4 need one addition to the types in 7.2: a `ModelStep` event with a start time and a duration, so that the time axis can show the model as well as the tools.

### 13.2 How it is built

- Colors, fonts, corners and borders of Streamlit widgets come from `.streamlit/config.toml`, for light and dark separately.
- Text fields, selects, the chat box, the dialog and form buttons are Streamlit widgets.
- The sidebar list, the page links, tool calls, approval, tables and the side panel are drawn by one small component, `view()` in [`design/shared/kit.py`](design/shared/kit.py). It uses `st.components.v2`, a public API.
- Each direction has one CSS file, `style.css`.
- Fonts and icons are in the folder. Nothing is loaded from another site. `LICENSES.txt` in each folder names the sources. The fonts use the OFL. The icons are Lucide (ISC) and Phosphor (MIT).

### 13.3 Safety of our own component

The component puts HTML in the page. The mock-ups escape every value with `html.escape`, but their data is fixed. In v2:

- Server and model text goes in as text nodes, never as HTML.
- Only `render.py` may call the component with such text.
- A test sends HTML and script in each name, description, argument and result, and checks that it is shown as text.
- Model answers stay in `st.markdown`, with the image rule from section 8.

### 13.4 What depends on Streamlit internals

Our own class names (`.mcp ...`) and the `st-key-...` classes, which Streamlit documents, are not in this list.

**Selectors that name a Streamlit internal: none in 4, one in 2.**

| Selector | Where | Why | If it breaks |
|---|---|---|---|
| `[data-testid="stChatInput"] > div` | 2 | Round, raised chat box | The chat box uses the shape from the theme. |

**Rules on our own keys that assume something about Streamlit's layout.**

| Rule | Where | It assumes | If it breaks |
|---|---|---|---|
| `.mcp .brand` negative top margin | 1, 2, 3, 4 | The height of the empty sidebar header | The app name moves up or down. It could be cut off. |
| `.mcp .top` margin and padding of `5rem` | 1 | The side padding of the main area | The line under the tabs is too short or too long. |
| `.st-key-v-nav` `position: sticky` | 1, 2, 4 | No scrolling box between the element and the main area | The page links scroll away. |
| `.st-key-v-nav` negative margin and `calc(100% + 4rem)` | 2 | The top padding from our theme, and an element that may be wider than its column | Cards show at the edges when they scroll under the links. |
| `.st-key-thread-open`, `.st-key-composer-open` and, in 2, `.mcp .top.beside`: `calc()` with the panel width | 1, 2, 3, 4 | The side padding of the main area. In 4 it is one variable, `--side-pad`. | The gap between chat and panel changes. |
| `.st-key-composer`, `.st-key-composer-open` negative bottom margin | 1, 2, 3, 4 | The bottom padding of `st.bottom` | The chat box sits higher, or is cut off. |
| `.st-key-session` `position: absolute` with a fixed width | 1, 2, 3, 4 | The sidebar content is the positioned parent, and the sidebar has its default width | The two selects move, or no longer line up with the list. |
| `.st-key-panel` `position: fixed` and `z-index: 100` | 1, 2, 3, 4 | No parent with a transform, and lower layers below 100 | The panel is placed wrong or is covered. |
| `.st-key-form-actions button p`, `.st-key-dialog-actions button p` | 1, 2, 3 | A button label is a `p` | Labels are less bold. |
| `.st-key-form-actions *`, `.st-key-dialog-actions *` | 4 | The weight is set by a normal rule, not inline | Labels are less bold. |
| `.st-key-say-... p` | 3 | Markdown text is a `p` | Answers use the sans font. |
| `light-dark()` | 1, 2, 3, 4 | Streamlit sets `color-scheme` on the app | Dark mode shows light colors in our parts. This is the worst case. |
| `--st-background-color` read as a hex value, in `kit.py` | Dialogs in 1, 2, 3, 4 | The format of this theme variable | The dialog text can get the wrong colors, or the script stops. |

**In the built app** (`streamlit_mcp_playground/assets/style.css`) no selector names a Streamlit internal. Compared with design 4:

- The two worst rows are gone: `style.css` gets the theme type from `st.context.theme.type`, and nothing reads `--st-background-color`.
- New: `.st-key-list` is `sticky` and scrolls by itself. It assumes no scrolling box around the columns. If it breaks, the list scrolls away with the page.
- New: `.st-key-chat-actions` is `fixed` at the top right. It assumes the same as `.st-key-panel`. If it breaks, Export and Clear move or are covered.
- New: `[class*="st-key-v-turn-"]` has a negative top margin. It assumes the gap of 1 rem between elements. If it breaks, turns are closer or further apart.
- Changed: the message box and the chat keep one key. The room for the panel comes from `:root:has(.st-key-panel)`, because a key that changes makes a new, empty message box.
- `connections.py` uses two parts of FastMCP and the MCP library that are not documented: it reads `transport._is_session_dead` and replaces `client.session.validate_tool_result`. Tests cover both.

**On a Streamlit upgrade:** pin the version, run [`design/shoot.py`](design/shoot.py) and compare the screenshots before the pin moves. In v2, two of these should go away: pass the theme type from Python with `st.context.theme.type` in place of the last two rows, and keep all spacing numbers as variables at the top of `style.css`.

## 14. Questions for the owner

1. **Is direction 4 the design for v2?** Recommendation: yes.
2. **Drop SSE?** Recommendation: yes. It is deprecated, and FastMCP still has an SSE transport if users ask for it later. People with SSE-only servers can use the v1 tag.
3. **Is the beta `langchain.mcp` acceptable?** Recommendation: yes, one function in one file, with a tested version range. The old adapter is not maintained and does not allow `mcp` 2.
4. **Will there be a public hosted demo?** Recommendation: not at first. If yes later, only the example server and the scripted model, with stdio off.
5. **What is the default for approval?** Recommendation: ask unless the tool is marked read only.
6. **Drop file attachments?** Recommendation: yes for 2.0. They are not part of MCP.
7. **Is history in memory with JSON export enough?** Recommendation: yes. A page reload starts a new session.
8. **Keep Docker?** Recommendation: yes, one simple image, published on `127.0.0.1` in the compose file. Inside a container the app must listen on all interfaces, so the rules in section 8 turn off stdio and environment keys. The compose file can turn on environment keys, because its port is local.
9. **MCP Apps later?** Recommendation: decide after 2.0. It needs a sandbox and a message bridge.
10. **May I create the `v1` tag when the build starts?** Recommendation: yes, on the last v1 commit of `main`.
