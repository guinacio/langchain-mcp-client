# MCP Playground

An app to try out servers that use the [Model Context Protocol](https://modelcontextprotocol.io) (MCP). It runs on your computer and is written in Python with Streamlit, FastMCP and LangChain.

- Connect to a server: a command on your computer (stdio) or an address (Streamable HTTP).
- Run its tools by hand, read its resources, fill in its prompts.
- Let a model use the tools, and see each step: what was called, with which arguments, how long it took and what came back.
- Follow a slow tool that the server runs as a task, answer its questions and stop it.
- See the skills that a server offers, read them, and let a model load one after you allowed it.
- Decide which calls may run. In the chat, the app asks by default before each tool that the server does not mark as read only.

![A chat turn. The trace shows each step, a card asks before a loan is renewed, and a panel shows the details of one call.](docs/screenshots/chat.png)

## Start

You need [uv](https://docs.astral.sh/uv/). It also gets Python for you.

```
git clone https://github.com/guinacio/streamlit-mcp-playground.git
cd streamlit-mcp-playground
uv run streamlit run app.py
```

Open http://localhost:8501 and choose **Start example**. The example server and the scripted model are included. They need no key and no account.

The scripted model is not a language model. It follows fixed rules and knows a few questions about the example server.

### With Docker

```
docker compose up --build
```

In a container the app cannot run commands on your computer, so it connects to addresses only. The example server works. See the comments in [`docker-compose.yml`](docker-compose.yml) to reach servers on your own computer.

## Models

Choose a model at the bottom left.

| Provider | Key |
|---|---|
| Anthropic | `ANTHROPIC_API_KEY`, or type it in the app |
| OpenAI | `OPENAI_API_KEY`, or type it in the app |
| Google | `GOOGLE_API_KEY`, or type it in the app |
| Ollama | None. It uses `OLLAMA_HOST`, or `http://localhost:11434` |

A key that you type stays in memory until the session ends.

Anthropic and OpenAI were tried with real keys on Windows on 2026-12-25: full turns with tool calls and approvals, with `claude-haiku-4-5`, `claude-haiku-5-5` and `gpt-4.1-mini`. Google and Ollama have not been tried yet. The tests use a scripted model and a small stand-in for the provider addresses.

## Servers

**Run a command.** The app shows the exact command and starts it only after you allow it. The program runs with your permissions and without a sandbox. It gets a few basic variables such as `PATH`, and only those other variables that you name.

**Give the model a browser.** This button on the first page fills in the command for [Playwright MCP](https://github.com/microsoft/playwright-mcp). You check it, and only then it starts. It needs [Node.js](https://nodejs.org) and Google Chrome. To use Microsoft Edge instead, add `--browser msedge` to the arguments. Add `--headless` if you do not want to see the window. The browser starts without your own profile, so you are not signed in anywhere. Copies of pages and pictures go to a new temporary folder, not to the folder of the app.

**Connect to a URL.** Sign in with nothing, a bearer token, a header of your choice, or OAuth.

**Save list** writes your servers to a JSON file with an `mcpServers` list. The file has no token that you typed in a token field. It has addresses and arguments as you typed them, so do not put a secret there. **Import a list** reads such a file. Imported servers do not start by themselves.

![The dialog to add a server shows the exact command before it runs.](docs/screenshots/add-server.png)

## Tools, resources and prompts

The form for a tool comes from its input schema. A field that you leave empty is not sent. You can also write the arguments as JSON. The app checks the result against the output schema, if there is one, and shows a result that does not match.

![The Tools page with a form and a result table.](docs/screenshots/tools.png)

A server can ask you something while a tool runs (elicitation). The question appears as a form, or as an address that you can open.

## Tasks

A server can run a slow tool as a task ([MCP Tasks](https://modelcontextprotocol.io/extensions/tasks/overview)). It answers at once with an ID, and the app asks for the state until the task ends. The server decides which calls become a task. In the example server, `check_shelves` does. The scripted model runs it when you ask "Check the shelves."

![A task in the chat asks a question. The panel shows its ID and each message about it.](docs/screenshots/task-chat.png)

- The call shows the status message of the server. The **Task** tab in its details shows the ID and each message about the task.
- A task can ask you something on the way. The question looks like any other question of a server.
- **Stop** asks the server to stop the task. The app then says whether the server did. A server does not have to stop.
- On a server with tasks, **Stop** in the first second of a call takes effect at the end of that second. The app has to know first whether the call became a task. A quick tool can finish in that time. A task whose ID comes later than that cannot be stopped.
- The app waits at most 30 minutes, or for as long as the server keeps the task when that is shorter. Time in which a question waits for you does not count. After that the app asks the server to stop the task.
- When you disconnect a server, the app first asks it to stop the tasks that it started for you. After a reload of the page this happens about three minutes later. If the app itself is ended, the server is not told.
- The app keeps no tasks. You cannot come back to a task after a reload.
- A question before a tool runs comes before the task starts, as for every tool.

Tasks work only on a connection with protocol version `2026-07-28`. The extension is in beta, so this part can change. Tasks were tried with the example server and the scripted model only.

## Skills

A server can offer skills ([SEP-2640](https://modelcontextprotocol.io/seps/2640-skills-extension)). A skill is a folder with a `SKILL.md` and other files. It tells a model how to do one kind of task. The example server has one, `late-return`.

![The Skills page with the files of a skill and the text of one file.](docs/screenshots/skills.png)

- The **Skills** page lists the skills of each connected server. Select a file to read it. The app shows it as plain text, with hidden characters made visible.
- The app checks each file against the size and the SHA-256 that the server lists. A file that differs is not used, and the page says so.
- The model is told the name and the description of each skill. Turn off **The model may use it** to leave a skill out.
- To use a skill, the model calls `read_skill`. This is a tool of the app, not of the server. A card asks you first. **Allow in this chat** holds until you choose **Clear**, disconnect the server, or the server changes the skill.
- After that the model can read the other files of that skill with `read_skill_file`. It cannot read anything else this way.
- The question for a skill comes also when you chose **Never ask**. That setting is about tools.
- The app ignores `allowed-tools` in a skill. A skill never changes when a tool call is asked for.
- The app runs nothing from a skill. A script in a skill is a file that the model can read.
- **Look up a skill by its address** asks the server for a skill that it does not list.

![A card asks before the model loads a skill.](docs/screenshots/skill-ask.png)

Skills work only on a connection with protocol version `2026-07-28`. A skill whose files the server makes on demand is listed but cannot be loaded. The extension is in beta, so this part can change.

Skills were tried with the example server and the scripted model only, not with a model of a provider.

## Security

Read this before you let other people use your copy.

- The app has no login. By default it listens on `localhost` only and refuses other host names.
- If you change the address so that others can reach the app, it turns off commands, OAuth, keys from the environment and addresses on its own computer. `MCP_PLAYGROUND_ALLOW_STDIO=1` and `MCP_PLAYGROUND_ALLOW_ENV_KEYS=1` turn two of these on again. With the first one, everybody who can open the app can run programs on that computer.
- A reverse proxy in front of the app must pass on the `Host` header. The app compares it with the address of the page.
- Addresses on a private network are refused until you set `MCP_PLAYGROUND_ALLOW_PRIVATE_URLS=1`.
- "Read only" is what the server says about its own tool. The app cannot check it, and it does not mean "stays on this computer". Some read only tools reach the internet, such as `fetch`, which reads web pages. Choose **Always ask** for a server that you do not trust. On the Tools page you run each tool yourself, so there the app asks only before a destructive one.
- Text from a server can try to steer the model. The model may then ask for calls that you did not want. The question before a call protects you only where there is one. With **Ask unless read only**, which is the default, a tool marked read only runs without a question.
- Take care when one server reads your files and another one reaches the internet. A web page can hold hidden text that tells the model to read a file and then to open an address with the content of that file in it. If both tools are marked read only, this happens without a question. Choose **Always ask** when you connect servers like these together. Then you see every call, with the full address, before it runs.
- A skill is text from a server that the model follows. Read a skill before you allow it. The card names the server, and the Skills page shows every file. After you allowed a skill, what the model does next can come from that text.
- Texts from servers are shown as text, never as HTML. Images in answers of a model become links, so that they do not load by themselves.

## What it does not do

- It keeps no history. A chat ends with the page. A reload starts a new session. **Export** saves the chat as JSON.
- It does not show the user interfaces that some tools bring (MCP Apps). It tells you when a tool has one. This is planned, see the [v3 plan](docs/v3/plan.md).
- It does not answer requests for model output from a server (sampling).
- It does not connect with the old HTTP+SSE transport.

If you need more than this, look at the official [MCP Inspector](https://github.com/modelcontextprotocol/inspector).

### Not in version 2 any more

Version 1 had more features: the SSE transport, chats in a SQLite database, memory modes, a tool to search the history, saved configurations, presets and statistics for tools, and files in the chat. They are gone. The last code of version 1 is at the tag [`v1`](https://github.com/guinacio/streamlit-mcp-playground/tree/v1).

## Development

```
uv run ruff check . && uv run ruff format --check .
uv run pytest -n 4 -m "not browser"
uv run playwright install chromium
uv run pytest -n 2 -m browser
```

No test needs a key. The [plan](docs/v2/plan.md) says how the app is built and why. [PROGRESS.md](docs/v2/PROGRESS.md) lists what changed on the way. The [v3 plan](docs/v3/plan.md) is about Skills, Tasks and MCP Apps. `uv run python docs/screenshots/shoot.py` makes the screenshots again.

## License

MIT, see [LICENSE](LICENSE). The fonts and icons have their own licenses, see [LICENSES.txt](streamlit_mcp_playground/static/LICENSES.txt).
