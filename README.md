# MCP Playground

An app to try out servers that use the [Model Context Protocol](https://modelcontextprotocol.io) (MCP). It runs on your computer and is written in Python with Streamlit, FastMCP and LangChain.

- Connect to a server: a command on your computer (stdio) or an address (Streamable HTTP).
- Run its tools by hand, read its resources, fill in its prompts.
- Let a model use the tools, and see each step: what was called, with which arguments, how long it took and what came back.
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

## Security

Read this before you let other people use your copy.

- The app has no login. By default it listens on `localhost` only and refuses other host names.
- If you change the address so that others can reach the app, it turns off commands, OAuth, keys from the environment and addresses on its own computer. `MCP_PLAYGROUND_ALLOW_STDIO=1` and `MCP_PLAYGROUND_ALLOW_ENV_KEYS=1` turn two of these on again. With the first one, everybody who can open the app can run programs on that computer.
- A reverse proxy in front of the app must pass on the `Host` header. The app compares it with the address of the page.
- Addresses on a private network are refused until you set `MCP_PLAYGROUND_ALLOW_PRIVATE_URLS=1`.
- "Read only" is what the server says about its own tool. The app cannot check it, and it does not mean "stays on this computer". Some read only tools reach the internet, such as `fetch`, which reads web pages. Choose **Always ask** for a server that you do not trust. On the Tools page you run each tool yourself, so there the app asks only before a destructive one.
- Text from a server can try to steer the model. The model may then ask for calls that you did not want. The question before a call protects you only where there is one. With **Ask unless read only**, which is the default, a tool marked read only runs without a question.
- Take care when one server reads your files and another one reaches the internet. A web page can hold hidden text that tells the model to read a file and then to open an address with the content of that file in it. If both tools are marked read only, this happens without a question. Choose **Always ask** when you connect servers like these together. Then you see every call, with the full address, before it runs.
- Texts from servers are shown as text, never as HTML. Images in answers of a model become links, so that they do not load by themselves.

## What it does not do

- It keeps no history. A chat ends with the page. A reload starts a new session. **Export** saves the chat as JSON.
- It does not show the user interfaces that some tools bring (MCP Apps). It tells you when a tool has one.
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

No test needs a key. The [plan](docs/v2/plan.md) says how the app is built and why. [PROGRESS.md](docs/v2/PROGRESS.md) lists what changed on the way. `uv run python docs/screenshots/shoot.py` makes the screenshots again.

## License

MIT, see [LICENSE](LICENSE). The fonts and icons have their own licenses, see [LICENSES.txt](streamlit_mcp_playground/static/LICENSES.txt).
