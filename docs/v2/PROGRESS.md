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

- Four reviews by separate agents (security, correctness, reruns and sessions, design), and the fixes. See below.

## Left

- The owner looks at it. Then it can replace `main`.
- Tried by the owner on Windows: the tests, and one full turn with Anthropic (`claude-haiku-4-5`, a tool call and an approval, 2026-12-25).
- Tried on Windows on the same day, with `claude-haiku-5-5` and `gpt-4.1-mini`: the example server, the filesystem, time, fetch and Playwright servers over stdio, and DeepWiki over HTTP.
- Not tried by anyone: Google and Ollama with a real key or model, OAuth with a real provider, and macOS by hand.
- Decided by the owner on 2026-12-25: **Ask unless read only** stays the default. A read only tool runs without a question and can still send data out. The README and the help text say so.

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
| The app refuses a WebSocket and any change from a page of another origin. It also forbids frames, and images from other addresses. | Streamlit accepts every port of `localhost`. A page of another local program could have controlled the app. |
| A check against a schema has one second. After that the result is shown as not checked. | A small schema can need hours. |
| A tool whose schema LangChain cannot read is left out of a turn, and the trace says so. | One bad tool stopped every turn. |
| An approval counts only for the same connection and the same tool definition that the person saw. | A server could be replaced, or change its tool, while the question was open. |
| A list that cannot be read again keeps the old one, and the server stays connected. | One failed refresh ended the connection. |
| One HTTP answer can have 64 MB, and must not be compressed. | An answer without end filled the memory. A small compressed one could do the same. |
| Log messages of a server (`notifications/message`) are dropped. The error output of a command is shown. | The library prints each one, and a flood of them stopped all sessions. |
| Checks against a schema run in two threads of their own. A tool whose input schema is very large when its references are written out is left out of a turn. | Both blocked the loop that all sessions share. |
| A shared copy has one example server for each visitor. | Each one is a process. |
| The page does not draw again by itself while a dialog is open. | It took the focus and the text from the field. |
| **Edit as form** stays in JSON when a value does not fit the form. | It dropped what the person had written. |
| `ui/view.py` puts back an empty state when Streamlit has a click but lost the element. | A click in the middle of a run ended in an error page. This uses public functions, but it depends on how Streamlit keeps its state. A browser test covers it. |
| Buttons go through `pressed()` in `ui/session.py`, not `if st.button(...)`. | When another click stopped the run, the first click did nothing. It happened under load, also in the workflow. |
| A watchdog in `view.js` asks for a new run when the marks of the repeating part stop. | Streamlit can lose the timer of a fragment when a click arrives at a bad moment. The page then stood still, and the session would have ended. |
| Windows: an argument with one of `& \| < > ^ % " !` or a line break is refused when the command is a `.cmd` or `.bat` file, such as `npx`. | Windows runs these through `cmd.exe`, which can read a part of the argument as another command. Quoting for it is not reliable. |
| An approval has no box that scrolls. It names runs of 3 or more empty lines and of 40 or more spaces, and says when the text is long. | Text could hide below the edge of the box, right above **Allow once**. |
| Questions have a fourth kind, `sign_in`, next to the three of plan 7.2. Only the app makes it. | Any server could get a sign-in button. |
| `Home` decides from the lookup of the first request to the server, one for each connection and its sign-in. A name that later changes between this computer and another place is refused. | Two lookups could give two answers. |
| The 100,000 characters that a model gets count for the whole result, also for an error. Pictures have 20 million characters of base64. | The limit was for each block. |
| A typed key is refused when `OPENAI_CUSTOM_HEADERS` or `ANTHROPIC_CUSTOM_HEADERS` has a key. Google never uses Vertex AI. | These variables replaced the typed key with the key of the operator. |
| Calls of one step to the same server run in the order of the model. Only calls that just read run at the same time. The questions for them can still be open together. | A picture of the browser was taken while the person still thought about the call that opened the page. The model then got the old page. |
| After "Decline", the model is told that the call did not run and that nothing was changed. | With only "declined", `gpt-4.1-mini` said in 19 of 20 tries that it had created the file. With this text, in 0 of 20. |
| The first page has an entry for Playwright MCP. It only fills in the dialog, with a new temporary folder. | The owner asked for it. It shows a server that keeps its state. The folder keeps its files, and what its tools can read, away from the folder of the app. |
| `minCachedMessageSize` in `.streamlit/config.toml` is so large that Streamlit sends every part of the page in full. | Else it can refer to a part that the browser just threw away. Then the page stops with a connection error, and the click looks lost. One browser test failed in 8 of 40 tries because of this, and in 0 of 60 with the setting. |
| The tests on macOS run only on a pull request to `main`. | Machines with macOS are scarce. One run got none and failed. |

## Reviews

Each review had its own agent, which ran the app or the code and gave steps for each finding. The agent for security lost its written report. Its scripts were still there, so they were run again, and the results were judged from them.

| Review | Confirmed | Examples |
|---|---|---|
| Security | 17 | A page on another local port could control the app. A line break hid a part of a command in the review. A saved token went to another server after a rename. |
| Correctness | 17 | A session hung after a disconnect during an approval. A broken tool call repeated the history. |
| Reruns and sessions | 10 | A dialog lost its text while a tool ran. Opening the side panel deleted the draft of a question. |
| Design and text | 22 | Export covered the page switch in narrow windows. Long names ran out of their cards. |

The regression tests are in `tests/test_review.py`, `tests/test_pages.py` and `tests/test_browser.py`. Changes of color, spacing and wording have no test of their own.

Then other agents tried each fix again. They found places where a fix held only in part, and one new fault: a broken tool call without an ID stopped the chat for good. In the page, a second click on a card could end in an error, and Export covered the tabs at some widths. These are fixed too, with tests.

After that, the owner and another reviewer found seven more points and a test that failed on Windows. Six points are fixed with tests. The seventh is the decision about the default above.

## Known limits

- A question that you did not send is lost when you go to another page. Streamlit does not tell the app what is in the message box.
- Once in many test runs, a click on a row of the trace did nothing while an answer was arriving. In 576 more clicks under load it did not happen again, so the cause is not known. A second click works.
- With `OPENAI_ORG_ID` or `OPENAI_PROJECT_ID` set, the OpenAI library sends them also with a typed key. OpenAI may then refuse the key.
- Behind a reverse proxy, the proxy must pass on the `Host` header, or the app refuses the page.
- An older server can ask a question without saying for which call. With two calls at once, that question stays open until both end.
- When an HTTP server stops, its status stays "Connected" until the next call. The call then shows the error.
