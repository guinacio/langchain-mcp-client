# Progress of v2

Branch `v2`. The specification is [`plan.md`](plan.md), the design is [`design/4`](design/4/).

## Done

- Shared types, background loop, connections, workspaces, example server.
- Rules for commands, URLs, secrets and approval. The HTTP transport that connects to the checked address.
- OAuth sign-in on a local copy.
- Chat turns with trace, approval, stop. The scripted model. The four providers.
- Form fields from a schema. The server list file.
- The pages in the look of design 4, the component, the dialogs.
- Page tests with AppTest, tests in a real browser, the workflow.
- Docker, README, screenshots from the real app.

## In progress

- The review by separate agents.

## Left

- Fix what the review confirms.

## Decided during the build

What the plan did not say, or what changed.

| What | Why |
|---|---|
| The v1 files are removed on this branch. They stay in `main` and in the tag `v1`. | v2 replaces them. |
| More types than section 7.2: `ModelStep`, `Fetch`, `ContentBlock`, `TurnView`, `Attachment`, `ModelChoice`. `ToolCall` has its offset on the time axis. | The trace of design 4 needs the model steps. Reads and prompts need a result too. |
| `agent.py`, `scripted.py`, `convert.py`, `clock.py`, `oauth.py` and `server_list.py` are extra modules. The scripted model is not in `testing/`. | Each has one job. The app itself offers the scripted model. |
| `as_langchain_tool` gets a small stand-in for the client. | Its own path drops the raw result and fails on audio. The trace needs both. |
| The output check of the MCP library is turned off. The app does its own check. | The library throws away a result that does not match its schema. The app shows it and says so. |
| Regular expressions in a server's schema are not run. | A bad one can block the whole app. |
| A tool without any mark from the server is shown as "Not marked", and it asks. | "Changes data" would be a claim that the server did not make. |
| Times and limits do not count while a question is open. | Plan 7.3 asked for this clock. It is built and tested. |
| Tool names are made unique and safe for the model. Two servers can have a tool with the same name. | Providers accept only some characters. |
| Links and files from a tool reach the model as text. | A provider could fetch the link. |
| Proxy settings of the environment are not used for MCP servers. | A proxy would look up the name again, so the checked address would mean nothing. |
| OAuth has an optional client ID, and no client secret. | A secret would go to any sign-in server that the MCP server names. |
| On a shared copy, only `OLLAMA_HOST` sets the Ollama address. | The app itself connects to it, so a visitor must not choose it. |
| A session closes after it is late in two checks in a row. | A computer that wakes up needs a moment before the page reports. |
| The component gets a tree of elements as JSON. The browser builds it with `createElement` and `createTextNode`. | No HTML from Python reaches the page, so there is nothing to escape and nothing to forget. |
| `gc` after each run is turned off (`runner.postScriptGC`). | Streamlit does a full collection after each run. Here it took 0.2 s and stopped all threads. A few open pages with a waiting question blocked the server. Python's normal collection stays on. |
| The chat has its own Stop button. | The one in Streamlit's chat box stops the page script, not the turn, which runs in the background. |
| Export and Clear are at the top right of the chat. Save list is under the servers. The dialog has Folder and Import a list. | The design had no place for them. |
| A step takes a row in the trace while it runs. The time axis picks steps of 1, 2, 5, 10 seconds and more. | The design only had short turns. |
| `st.Page` runs functions of the package, not files. | One place for the setup. The static folder is next to `app.py` in the package. |
| `localhost` in the browser address of the container. | Streamlit asks a server on the internet for the public address otherwise. |
