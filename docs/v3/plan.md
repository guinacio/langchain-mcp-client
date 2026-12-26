# v3 plan: Skills, Tasks and MCP Apps

Status: Section 5 (Skills) is built and merged. Section 6 (Tasks) is built on the branch `feature/mcp-tasks`. MCP Apps has no code yet.
Everything here was checked on 2026-12-25 unless a line says otherwise.
v2 means `main` at commit `892d5c1`.

How to read the claims, as in the [v2 plan](../v2/plan.md):

- **Ran**: I ran it and saw the result.
- **Read**: I read it in the code or on the linked page, but did not run it.
- **Not found**: I looked for it and did not find it. It may still exist.

## 1. Aim

The owner wants the playground to support three newer parts of MCP: "a playground is the perfect place to test all these new stuff".

| Order | Feature | Extension | Pull request |
|---|---|---|---|
| 1 | Skills served over MCP | `io.modelcontextprotocol/skills` | `feature/mcp-skills` |
| 2 | Tasks | `io.modelcontextprotocol/tasks` | `feature/mcp-tasks`, after Skills is reviewed |
| 3 | MCP Apps | `io.modelcontextprotocol/ui` | `feature/mcp-apps`, after Tasks is reviewed |

Rules from the owner:

- One pull request for each feature, in this order. He tries each one.
- The example server shows each feature, with the scripted model, so it works without a key.
- MCP Apps gets a written sandbox design before any code. It is section 7.
- A button click inside an app goes through the same approval as a tool call from the model.
- No release until all three are in.

The app stays small. v2 said: "It should not chase the feature list of MCPJam." That still holds. Each feature gets what a person needs to try it and to see what happens, and no more.

## 2. Where v2 stands

What matters for the three features. All of it **Read** in the code.

| Part | How it works today | Matters for |
|---|---|---|
| `connections.py` | One owner task for each server. It holds the FastMCP `Client`. `Connection.call` runs one `tools/call` under a clock of 300 s. The clock stops while a question is open. | Tasks: a call that outlives 300 s. Skills, Apps: more to list and read. |
| `Client(...)` | It declares no extensions. | All three. Each is negotiated in the `extensions` capability. |
| `types.py` | `ToolCall` has six states. `caller` is `model` or `person`. `ToolInfo.has_ui` is true when a tool has `_meta.ui`. `Ask.kind` is `approval`, `form`, `url` or `sign_in`. | Tasks: more states. Apps: a third caller. Skills: a new kind of question. |
| `agent.py` | The model gets only tools of servers. `Trace` records each call and asks before it. There is no system prompt. | Skills: the model needs to know the skills and needs a way to load one. |
| `security.py` | `must_ask(tool, policy, caller)` decides about a question. `visible()` in `render.py` shows hidden characters. | Apps: the caller `app`. Skills: the same care for text that the model gets. |
| `render.py` and `ui/view.py` | Server text goes into a JSON tree. The browser builds it with `createElement` and `createTextNode`. No HTML from a server reaches the page. | Apps break this rule on purpose. So they need their own, separate place. |
| `web.py`, `app.py` | Starlette middleware refuses other hosts and other origins. The page sends `frame-ancestors 'none'` and blocks pictures from other addresses. | Apps: the frame for an app needs another origin and its own headers. |
| `example_server.py` | One FastMCP server, the library desk. | It gets one demo for each feature. |
| `scripted.py` | Fixed rules that answer a few questions with real tool calls. | It gets one question for each feature. |

## 3. Sources

One file of notes for each specification, with only what a host must do:

| Feature | Notes | Read from | Status that the pages state |
|---|---|---|---|
| Skills | [reference/skills.md](reference/skills.md) | SEP-2640, the overview page, and `specification/beta/skills.mdx` in `modelcontextprotocol/ext-skills` | SEP Final. The extension is at the Beta stage. |
| Tasks | [reference/tasks.md](reference/tasks.md) | SEP-2663, the overview page, and the extension's own text (listed in the file) | SEP Final. The extension is at the stage "Beta, to Core". |
| MCP Apps | [reference/apps.md](reference/apps.md) | SEP-1865, and `specification/2026-01-26/apps.mdx` and `specification/draft/apps.mdx` in `modelcontextprotocol/ext-apps` | SEP Final. Version `2026-01-26` is Stable. A draft exists. |

All pages were fetched on 2026-12-25. What could not be fetched is named in each file.

The Skills notes are mine. The Tasks and MCP Apps notes were written by two helpers that I gave the task to. I read both files and checked their main claims against the fetched pages.

Not fetched: a folder listing of the three extension repositories (the GitHub API refused it, single files worked), SEP-1724, and the API pages at apps.extensions.modelcontextprotocol.io.

## 4. What the installed libraries offer

Versions in `uv.lock`: fastmcp 4.2.11, mcp 2.4.1, langchain 1.7.1, langgraph 1.3.6, Streamlit 1.69.0.

### 4.1 Skills

| | |
|---|---|
| The library does | **Ran**: A FastMCP server serves skills with `SkillCatalogProvider` and `Skill(name, description, instructions, files)`. It declares `io.modelcontextprotocol/skills`, answers `skills/list` and `skills/get`, and serves each file with `resources/read`. `mcp.extensions.skills.types.Skill` checks one entry against the rules of the SEP. `mcp.extensions.skills.client.verify_file` checks the size, the digest and the frontmatter of a file. |
| The library does not | **Ran**: `client.list_skills()` fails as a whole when one entry is bad, and refuses a connection older than `2026-07-28`. **Read**: there is nothing that puts skills in front of a model. The server side does not support `resources/directory/read`. |
| We write | Our own three requests with a check of each entry (`skills.py`). The list for the model, two tools of the app, the question to the person, the page. |
| Experimental | Both libraries call the skills API provisional. The extension is Beta. |
| Pins | None changes. `pyyaml` becomes a direct dependency, because `verify_file` needs it and it was only installed through LangChain. |

### 4.2 Tasks

| | |
|---|---|
| The library does | **Ran** by the helper, in a separate environment: the package `fastmcp-tasks` 4.2.11 (the extra `fastmcp[tasks]`) runs a tool as a task on a server, in memory and over stdio, without a Redis server. Its client polls `tasks/get` inside a normal `call_tool`. |
| The library does not | **Read**, corrected on 2026-12-26: core `fastmcp` and `mcp` have no loop that follows a task, but `mcp` 2.4.1 has a place for one. A `ClientExtension` with a `ResultClaim` gets the answer of `tools/call` whose `resultType` is `task`. **Ran**: the client of `fastmcp-tasks` shows no progress, and does not send `tasks/cancel` when a call is stopped. It starts at 20 ms between two looks and doubles that up to `pollIntervalMs`, so only its first looks are too fast. After `import fastmcp_tasks`, every client in the process declares the extension, except a client that brings its own extension with the same identifier. |
| We write | Our own small extension for the client, and the loop: poll, send input, cancel. A task demo in the example server. |
| Experimental | The extension is Beta. Tasks exist only on a `2026-07-28` connection. |
| Pins | `fastmcp[tasks]` 4.2.11, chosen by the owner. It is needed only for the example server. **Ran**: it adds 11 packages and about 10 MB: annotated-doc, burner-redis (compiled, 4 MB, an in-memory Redis), cloudpickle, cronsim, fastmcp-tasks, prometheus-client, pydocket, python-json-logger, redis, shellingham and typer. No Redis server is needed. |

### 4.3 MCP Apps

| | |
|---|---|
| The library does | **Ran** by the helper: `Client(extensions=[advertise("io.modelcontextprotocol/ui", {...})])` declares the extension. `_meta.ui` arrives on tools and resources. A FastMCP server marks a tool with `app=AppConfig(resource_uri="ui://...")` and serves the HTML. |
| The library does not | **Read**: there is no host side in Python. No frame, no CSP, no bridge. The client does not hide tools that are for apps only. The JavaScript bridge of the npm package is not one file. It needs a build step. |
| We write | All of the host: the sandbox, the bridge, the checks. About 70 lines of JavaScript ran the handshake in the helper's test, without checks. |
| Experimental | Version `2026-01-26` is Stable. The draft changes the rules for the frame. |
| Pins | None changes. |

LangChain has no part in any of the three. `langchain.mcp` stays in `agent.py` only.

## 5. Skills

### 5.1 What the person sees

- A page **Skills**, after Prompts. It lists the skills of each connected server: name, description, the server, the address.
- A skill opens to its frontmatter and its files. A file opens as text. Markdown is not rendered, so the person sees what the model gets.
- Each file is checked against the list of the server (size and SHA-256). A file that differs is not shown as the skill. The page says that it differs.
- A switch on each skill: "The model may use it". It is on at the start.
- A field to look up a skill by its address, for a skill that the server does not list.
- In the chat, the model loads a skill with a tool of the app. A card asks the person first: the server, the name, the description, the number of files. "Allow in this chat" or "Decline".
- The loaded skill is a step in the trace, like a tool call. It is marked as a step of the app.

### 5.2 What the model gets

1. A system message, only when a skill is on offer. It says what skills are, that a server wrote them, and lists them: server, address, name, description. One JSON object on each line. At most 50.
2. A tool `read_skill(server, uri)`. It returns `SKILL.md`, with a head that names the server and the address, and the list of the other files.
3. A tool `read_skill_file(server, skill, path)`. It returns one file of a loaded skill.

There is no general tool to read any resource. A read goes to the server that listed the skill, and only for an address in the entry that the chat holds.
When no server offers a skill, the model gets no system message and no extra tool. Then a chat is the same as in v2.

### 5.3 How the person knows and controls what reaches the model

A skill is text from a server that a model follows. This is the main risk of the feature.

| What reaches the model | When | Control |
|---|---|---|
| Name and description of each skill | With each question, as soon as the server is connected | The switch on the skill. The Chat page says how many skills the model is told about. Tool names and descriptions already reach the model in the same way in v2. |
| `SKILL.md` | After the person allowed the skill for this chat | The card. "Decline" tells the model that it did not load. |
| Another file of the skill | After the skill was loaded, without a new question | The files are part of what was allowed. The allowed entry lists each file with its digest. |
| A changed skill | Never without a new question | The approval is for one hash of the entry (frontmatter, files, digests). A changed entry asks again. |

More rules:

- The question for a skill does not follow the tool policy. "Never ask" is about tools. A skill is always asked for, once in a chat.
- "Clear" forgets what was allowed and loaded. Disconnecting a server does the same for its skills.
- Every text for the model names its server and says that the server wrote it, not the person.
- Hidden characters (bidi marks, zero width, control) are made visible for the person and for the model, with the same function.
- `allowed-tools` in a skill is ignored. A skill never changes when a tool call is asked for.
- A skill with `"resources": "dynamic"` is listed, but cannot be loaded. There is nothing to check its files against.
- Limits: 512 files and 16 MiB in one skill (the spec asks a host to accept that much), 500 skills of one server, 100,000 characters of one file for the model, 1,000 characters for an address, 262,144 characters for one entry.
- The list for the model has at most 50 skills and 30,000 characters. The servers take turns in it, so one server cannot fill it.
- A skill that is switched off stays off when the server connects again. It ends when the server is removed.
- An error text of the server for a file is shown to the person, on one line. The model gets a fixed sentence.
- The app does not run anything from a skill. It has no tool that runs code. A script in a skill is a file that the model can read.

### 5.4 Where it lives

| Module | Change |
|---|---|
| `types.py` | `SkillFile`, `SkillInfo`. `ServerView` gets `has_skills`, `skills`, `skills_note`. `ToolCall.host`. `Ask.kind` gets `skill`, and `Ask.skill`. |
| `skills.py` (new) | No Streamlit. The check of an entry, the three requests, the check of a file, the texts for the model. |
| `skill_tools.py` (new) | `Shelf`: what the person switched off, allowed, and what the chat holds. `SkillTools`: the two tools for one turn. |
| `security.py` | `visible()` moves here from `render.py`, because the model text needs it too. |
| `connections.py` | The client declares the extension. `_lists` also lists skills. Reads for the person. |
| `agent.py` | `Trace` runs the two tools itself and records them. The agent gets the system message. A name of an MCP tool cannot be `read_skill`. |
| `workspaces.py` | Holds the `Shelf`. Commands for the page. |
| `render_skills.py`, `pages/skills.py` (new) | The page, built from the same parts as Resources and Prompts. |
| `ui/` | The card for the question, the actions, the page in the navigation. |
| `example_server.py`, `example_skills/` | One skill, `late-return`, with one reference file. |
| `scripted.py` | One question that loads the skill, calls `list_loans`, reads the reference file and answers from it. |

It fits the architecture. Nothing had to be bolted on: a skill is one more list of a connection, one more kind of question, and one more kind of step in a turn.

### 5.5 Tests

- Unit: entries (valid, bad, too large, twice, dynamic), `resolve` (paths outside the skill), `check` (size, digest, frontmatter), the texts.
- A hostile server on a real `2026-07-28` connection: wrong digests and sizes, a changed file after approval, addresses of another scheme and of another skill, long lists, hidden characters, HTML in a description, two skills with one name, a tool named `read_skill`.
- Pages with `AppTest`, and the browser with Playwright: list, open a file, the card, a full scripted turn.

### 5.6 Risks and what is left out

| Risk | What the app does |
|---|---|
| Instructions of a server steer the model (prompt injection) | Section 5.3. It cannot be made safe, only visible and under control. The README says so. |
| A server lists a file of another origin | A read uses the connection that listed the skill. The address is never fetched over HTTP. |
| A file changes after the person looked at it | Digest check on every read. A new entry needs a new question. |
| Text that hides its meaning | `visible()`. Text is drawn as text. |
| A description that fills the system message | At most 1,024 characters (checked by the SDK), at most 50 skills. |

Left out, on purpose:

- Skills on a connection older than `2026-07-28`. The normative text is written for that version and later.
- `resources/directory/read`. The entry already lists every file.
- A model cannot load a skill that no list has. A person can add it by its address. Then the model can.
- Subscriptions to a skill. The list is read again when the server says that its resources changed, and on "Refresh".

### 5.7 What the review found

A separate reviewer attacked commit `a4a4a73` with its own hostile server. It reproduced 13 problems. None let the text of a skill reach the model before the person allowed it. I checked each one.

| # | Finding | Result |
|---|---|---|
| 1 | After approval, the error text of `resources/read` reached the model. A server could write anything there. | Fixed. The model gets a fixed sentence. Test. |
| 2 | Paths of files went into messages with line breaks and hidden characters. | Fixed. One line, cut, hidden characters shown. Test. |
| 3 | The result of `read_skill` had no limit: 5.9 million characters with long file addresses. | Fixed. Limits for an address and for an entry. Test. |
| 4 | A server tool named `read_skill` could not be called when no skill was on offer. | Fixed. Test. |
| 5 | A reconnect turned a switched-off skill on again. | Fixed. Test. |
| 6 | Switching a skill off during its read still delivered it. | Fixed. Checked again after the read. Test. |
| 7 | The Chat page read the table of connections while the loop changed it. | Fixed. It reads a copy. |
| 8 | A read of a 16 MiB file by the person held up the loop for 4 s. | Fixed. The page gets at most 100,000 characters. |
| 9 | The content of `resources/read` is held in memory before its size is checked. | Not fixed. The client library reads a whole message. The same holds for every tool result in v2. |
| 10 | One server could fill the list for the model, and the Chat page gave a wrong number. | Fixed. Servers take turns, and the page counts what the model gets. Test. |
| 11 | A loaded skill that left the list could still be read by the model. | Fixed. Test. |
| 12 | A look-up of a listed skill marked it "found by its address". | Fixed. Test. |
| 13 | The Skills page kept showing an old read after the skill changed. | Fixed. Test. |

One point of the spec is open. It asks a host to keep an approval before "code-execution" tool calls while a skill is in use. This app has no tool of its own that runs code. A tool of a connected server follows the setting "Before a tool runs". With "Never ask" it runs without a question, also after a skill was loaded. See decision 10.

## 6. Tasks

Built on the branch `feature/mcp-tasks`. This section says what the code does.

### 6.1 What the person sees

- A tool call that the server runs as a task stays open. It shows "Running as a task" and the status message of the server.
- The panel of the call has a third tab, **Task**, with the task ID and each message about the task. Equal answers in a row are one line.
- When the task needs input, the same question cards appear as for an elicitation outside of a task.
- **Stop** ends the call at once and sends `tasks/cancel`. Then the app looks for up to 10 s what the server did, and says so: stopped, ended before it could be stopped, or not confirmed.
- It works for a call by the person and for a call by the model. The model gets the result of the tool, and nothing about the task.
- The panel of a server says whether it runs tasks. On an older connection it says that tasks need protocol `2026-07-28`.

### 6.2 How it is built

`Connection.call` did not fit, because one call was one awaited request with a limit of 300 s. The refactor came first, as its own commit without a change in behaviour: `calls.py` holds the state of a call and what its answer means, and `Connection.call` first sends the call and then looks at its answer.

| Part | What it does |
|---|---|
| `tasks.py` (new) | The extension that the client declares, the check of each state, the loop, the questions, the cancel. No Streamlit. |
| `Connection.call` | Sends `tools/call`. A plain result ends the call, as before. A task is followed until it ends. |
| `Connection._late` | Stop can come before the task ID. The app then waits until 1 s after the request for the ID, and cancels the task. An ordinary call that is older than that is cancelled at once, as before. On a server without tasks nothing changed. |
| `Connection._settle` | On **Disconnect**, and when a session closes, the tasks are cancelled before the client closes. It takes at most 3 s. |
| `ToolCall.task` | ID, status, message, the log for the Task tab, and what came of Stop. `CallStatus` stays. |

Two things differ from the first plan:

- A task that needs input stays `running`, not `waiting`. In this app `waiting` means that the call was not sent yet. The page shows "Waiting for your answer" from the open question, as for every elicitation.
- `ToolCall` has one field `task` in place of `task_id` and `task_status`.

What the loop does:

- It waits `pollIntervalMs` between two looks, but at least 0.5 s and at most 60 s. Without a usable value it waits 2 s.
- The limit is 30 minutes, or `ttlMs` when that is shorter. The clock starts with the call and stops while a question is open. Then the app sends `tasks/cancel`.
- After a failed look it waits twice as long. It gives up after at least three failed looks in a row over at least 30 s. An unknown ID ends the call at once.
- Each question is shown once. When all open questions have an answer, the app sends them together, because a server does not have to accept a part of them. A question that the server takes back closes.
- It does not use `subscriptions/listen`. The specification says that polling is enough.

No queue, no storage, no list of tasks from earlier sessions. The spec says that a client SHOULD keep task IDs in durable storage. This app does not, on purpose: its sessions end with the page.

### 6.3 Example and tests

- The example server has `check_shelves`, made with `fastmcp[tasks]`. It takes 8 s, sends a message for each shelf and asks one question on the way. The scripted model knows "Check the shelves."
- `tests/servers/tasks.py` is a server that speaks JSON-RPC by hand and does each thing wrong that we could think of. `tests/test_tasks.py` uses it: each way to end, questions, Stop at each moment, two calls at once, disconnect, the end of a session, wrong IDs, wild times, long messages, and a task from a server that did not declare the extension.
- The app itself never imports `fastmcp_tasks`. A test checks this. Another test imports it on purpose and checks that the extension of the app stays in charge.

### 6.4 Risks and what is left out

- A server can keep a task open. The limit and **Stop** end the call here. A server does not have to stop the work.
- When the app itself is killed, no `tasks/cancel` goes out. The task then lives until its `ttlMs`.
- After a reload of the page, the old session closes after about 150 s, and cancels its tasks then.
- Nobody knows before the answer whether a call becomes a task. So Stop in the first second of a call, on a server with tasks, waits until that second is over. An ordinary tool can finish in that time, and the call then says so. A server that needs longer to make the task keeps it: nobody can stop that task.
- Task IDs can work like a password. They are in the Task tab for the person. In status messages and error texts the app replaces them with "(ID)", so they do not reach the export or the model that way. A server can still write one into a result.
- The client library reads a whole message on the loop that all sessions share. A server that sends very large states slows the app at each look. The same holds for each large message in v2.
- An interval above 60 s is not kept: the app looks each 60 s.
- Legacy tasks of protocol `2025-11-25` (SEP-1686) are not supported.

### 6.5 What the review found

A separate reviewer attacked commit `7152a4d` with its own hostile server, over stdio and HTTP. It reproduced 10 problems. It found no way to skip an approval. I checked each one and ran its scripts again after the fixes.

| # | Finding | Result |
|---|---|---|
| 1 | On a server with tasks, Stop in the first 5 s of an ordinary tool did not cancel it at once. A tool that deletes something could still finish. | Fixed as far as possible: 1 s, and the call says when the tool had already finished. Test. See 6.4. |
| 2 | Disconnect before the task ID was known left the task running. | Fixed, within the same second. Test. |
| 3 | Error texts took the task ID to the model and into the export. | Fixed. Test. |
| 4 | An outage of 2 s ended a long task. | Fixed. Longer pauses, and at least 30 s. Test. |
| 5 | With a poll interval above 10 s, the app said "did not confirm" after one look. | Fixed. A last look at the end of the 10 s. Test. |
| 6 | A task that the server does not know was cancelled and reported as perhaps still running. | Fixed. Test. |
| 7 | A second Stop at the wrong moment made each later disconnect 3 s slower. | Fixed. Test. |
| 8 | The export had the state of a chat call from before its Stop was confirmed. | Fixed. Test. |
| 9 | `tasks/get` accepted an answer with `resultType: "task"`. | Fixed. Test. |
| 10 | Very large states slow all sessions. | Partly. Too many questions end the task at the first look. Test. The rest is in the client library, see 6.4. |

## 7. MCP Apps: sandbox design and threat model

Not built. No code before the owner agrees to this section.
An MCP App is HTML and JavaScript from a server that runs in the browser of the person. v2 has one rule that made it safe: no HTML from a server reaches the page. An app breaks that rule on purpose. So it must run in a place that is not the page.

### 7.1 Is a safe host possible inside Streamlit?

Yes, with conditions. Not with what Streamlit offers. With a frame that our own component makes.

| Way | Result | Claim |
|---|---|---|
| `st.iframe`, `st.components.v1.html` | Not safe, and cannot be made safe. The frame always has `allow-same-origin` and the origin of the app. The HTML read the page, the cookie and opened the Streamlit WebSocket. | **Ran** by the helper, Chromium 159 |
| `st.html` | Removes scripts, or runs them in the page itself. | **Ran** |
| A frame made by our component, `sandbox="allow-scripts"`, `srcdoc` | Works. The origin is `null`. The page, cookies, storage, popups, forms and the WebSocket of the app were all refused. Messages pass both ways. | **Ran** |
| A second origin for a proxy page, and the two frames of the spec | Works from our component, the whole handshake. | **Ran** |

The conditions:

1. **A second origin must exist.** The spec demands it. On a computer it is the other loopback name: the app on `localhost`, the sandbox on `127.0.0.1`, or the other way round. Behind one public host name there is none, unless the person who deploys the app sets one up. Without a second origin the app does not show MCP Apps. It shows the text result and says why.
2. **Only Chromium was tested.** Firefox and Safari must be tested in CI before the feature is called supported there.
3. **Streamlit Community Cloud and other hosts** where we do not control the server: no second origin, so no MCP Apps there.

### 7.2 The design

```
page of the app (origin A)                     CSP of A: frame-src <origin B> only
 └─ component mcp_app (our code, trusted)
     └─ frame 1: the proxy                     origin B, sandbox="allow-scripts allow-same-origin"
         │                                     served by our own second listener, one fixed page
         │                                     CSP of B as HTTP header, built by the host
         └─ frame 2: the view (server HTML)    srcdoc, sandbox="allow-scripts" only, origin null
```

**Origin separation**

- Origin B is a second listener of our process. It serves one fixed page and nothing else. It has no session, no cookie, no API.
- Why not a route of the Streamlit server under the other name: then origin B would also serve the whole app. Any script that got origin B could open a fresh session there, and on a local computer a session can start commands. So B must be a server with nothing on it.
- B uses the other loopback name than the page, not only another port. Cookies ignore the port. **Ran**: a proxy on `localhost:<other port>` saw the cookie of the app, one on `127.0.0.1` did not.
- Frame 2 never gets `allow-same-origin`. Its origin is `null`. The stable spec gives no flags for the inner frame, so this conforms. The reference host gives the inner frame `allow-same-origin`. We do not. An app that needs its own storage or cookies will not work. This is a deliberate limit.
- The frame gets no `allow-popups`, `allow-forms`, `allow-top-navigation`, `allow-downloads`, `allow-modals`, and no `allow` attribute. Camera, microphone, location and clipboard are never granted.
- The page gets `frame-src <origin B>`. This also stops a frame from loading any other address. **Ran**: with a `frame-src`, a view that set `location.href` to another server reached nothing. Without it the request arrived, with data in the URL.

**CSP of the view**

- The host builds it, from the default of the spec: `default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; media-src data:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'`.
- It is sent as an HTTP header of the proxy page. **Ran**: the inner `srcdoc` frame inherits it. The same policy is also put in a `<meta>` tag at the start of the HTML, in case a browser does not inherit it.
- Domains that the server declares in `_meta.ui.csp` are not allowed by themselves. The card of the app lists them. The person can allow them for this view. Until then the view runs with the default.
- A domain must match a strict pattern (scheme, host, optional port, optional `*.` in front). Anything else is dropped, so a server cannot write CSP text.
- `frameDomains` and `baseUriDomains` are never allowed.
- The proxy URL carries the policy as a parameter that the listener checks with the same pattern. A wrong parameter gives the default. A view cannot change it: it cannot navigate the proxy.

**What the frame may ask the host to do**

Every message goes from the view to the proxy, to our component, to Python. Python decides. The component and the proxy only pass messages on. The component accepts a message only when `event.source` is the frame it made and `event.origin` is origin B.

| Message from the view | The host |
|---|---|
| `ui/initialize`, `ui/notifications/initialized`, `ping` | Answers. The host context has the theme, the display mode and the size. No locale, time zone or user agent. |
| `ui/notifications/size-changed` | Sets the height, within a fixed range. The width is the column. |
| `notifications/message` | Shown as text in the panel of the app. Cut. |
| `tools/call` | Only a tool of the server that the view came from, and only one whose visibility has `app`. Then **the same rule as a call by the model**: `must_ask(tool, policy)`. The question card is drawn by the page, outside the frame. The call is a step in the trace with the caller `app`. |
| `resources/read` | Only on the same server. Size limit. Recorded. |
| `ui/open-link` | Always a question, with the whole address as text. Only `http` and `https`. Opened with `noopener`. |
| `ui/message` | The text goes into the question field as a draft. The person sends it or not. |
| `ui/request-display-mode` | The answer is always `inline`. |
| `ui/update-model-context`, and all of the draft (`sampling/createMessage`, `ui/download-file`, view state, tools of the app) | Not offered. The host does not declare them. The answer is an error. |
| Anything else, a message that is not valid JSON-RPC, a message over the size limit | Refused. Counted. After too many the view is closed. |

What the view gets: the arguments and the result of the one tool call that made it. Nothing of the chat, of other servers, or of the settings.

**Approval**

- The owner's rule: a click in an app that calls a tool goes through the same approval as a call by the model. So the caller `app` is treated as `model` in `must_ask`. With "Ask unless read-only" a tool that changes something asks. With "Never ask" it does not, for the model and for an app alike.
- A view is not started by itself. The call panel has a button "Show the app". This costs one click and stops a server from running script in the browser because a model called a tool.
- A view cannot press a host button. It cannot reach the page. The question card has a fixed place away from the frame, and its buttons work only a moment after they appear, so a click that was meant for the app does not answer a question.
- Limits for each view: calls in a minute, open questions (one), messages in a second, message size.

**The view of the model**

- A tool whose visibility has no `model` is not offered to the model. Today such a tool would be offered. That changes in this pull request.
- The model gets the text result of the tool, as today. It does not see the view.

### 7.3 What Streamlit can and cannot enforce

| | |
|---|---|
| Streamlit can | Run our component, which makes the frame with our flags. Accept our Starlette middleware, which sets the CSP of the page (`web.py` does this today). |
| Streamlit cannot | Give a safe frame through its own functions. Change the sandbox of `st.iframe`. Serve a second origin by itself. |
| Our component must work around | **Ran**: five quick `setTriggerValue` calls delivered only the last value. The bridge needs a queue with numbers, and Python must drop repeats. Each message costs a rerun, so an app is slower here than in a native host. |
| Reruns | The frame must live in its own component with a fixed key, so a rerun does not make it again. Leaving the page ends the view. The view cannot be asked to tear down first. |
| Not enforceable by anyone | What the HTML shows. A view can draw a fake login form inside its own box. The box has a border and a label of the host: "From the server X. Not part of this app." |

### 7.4 Threat model

The attacker is the MCP server, or whoever controls its answers. The person may have added it by mistake. In a shared deployment other people use the same process.

| Threat | Defence | Left over |
|---|---|---|
| Read or change the page, steal the session, start a command through the app | Origin `null`, no `allow-same-origin`. The WebSocket of the app refuses the origin `null` (**Ran**: 403). | A browser bug in the sandbox. |
| Become origin B and use it | B serves one static page. Nothing to use. | |
| Send data away | CSP `connect-src 'none'`, no images, no forms, no navigation (`frame-src` of the page). | Not tested: WebRTC, DNS prefetch, `<meta refresh>`, link clicks. They are tests to write first. The view only knows what its own server sent it. |
| Call tools the person did not want | Same server only, visibility, the approval rule, limits, every call in the trace. | With "Never ask" there is no question. That is the meaning of the setting. |
| Reach another server's tools or data | The bridge knows one connection. | |
| Phishing inside the frame | Border, label, no popups, no top navigation, fixed size, never full screen. Links always ask and show the address. | A person can still type a password into a fake form in the box. |
| Trick the person into an approval | The card is outside the frame, away from it, with a short delay. | |
| Use up the browser (CPU, memory) | One click to start, a button to close, one view at a time for each call. | A frame cannot be limited in CPU. Closing it is the remedy. |
| Flood the host with messages | Limits in the component (before a rerun) and in Python. | |
| Write CSP or HTML through metadata | Strict pattern for domains. All metadata is shown as text. | |
| A changed app after the person looked | The HTML is read when the person clicks. Its hash is in the trace. | No pinning between sessions. |

Tests that must pass before any other code of the feature: a hostile view in a real browser tries each line of this table, and a logging server checks that nothing arrived.

### 7.5 Open choices

- The stable text demands the two frames. The draft allows one frame on another origin. This design follows the stable text, and also meets the draft, except that the draft wants the header from "a server the Host controls": the header is on the proxy page, and the inner frame inherits it.
- Docker: the compose file must publish the second port.
- A shared deployment needs a second host name or port, set with an environment variable. Without it, no apps.

## 8. Order of work

1. This plan, on `feature/mcp-skills`. Committed first.
2. Skills, on the same branch. One pull request.
3. After the owner's review of Skills: Tasks, on `feature/mcp-tasks`. The refactor of section 6.2 comes first in that branch.
4. After that: MCP Apps, on `feature/mcp-apps`. The hostile-view tests of section 7.4 come first.
5. A release after all three. Not before.

Each pull request: ruff and all tests green, new tests for hostile input, a run in a real browser with screenshots, a review by a separate reviewer that attacks the change, and the README updated to what the code does.

## 9. Decisions for the owner

| # | Question | My proposal |
|---|---|---|
| 1 | Skills: is the switch "The model may use it" on at the start? | On. The names and descriptions reach the model like tool descriptions do. The text of a skill still needs a click. |
| 2 | Skills: ask before a skill is loaded also with "Never ask"? | Yes. That setting is about tools. |
| 3 | Skills: support only `2026-07-28` connections? | Yes, as the normative text says. |
| 4 | Tasks: add `fastmcp[tasks]` (11 packages) for the example server, or write a small task demo by hand? | Decided by the owner: the extra, because it is the real server side. |
| 5 | Tasks: the upper time limit of a task. | Decided by the owner: 30 minutes, and the task's own `ttlMs` when it is shorter. |
| 6 | MCP Apps: accept that there are no apps without a second origin, and none on a host where we cannot open one? | Yes. The other choice is not safe. |
| 7 | MCP Apps: the inner frame has no `allow-same-origin`, so apps that need storage do not work. | Accept. |
| 8 | MCP Apps: one click before a view starts. | Yes. |
| 10 | Skills: with "Never ask", should the app ask again before each tool that is not read only, as soon as a skill is loaded in the chat? | Yes would be the strict reading of the spec. Today it does not. It is a small change. |
| 9 | MCP Apps: with "Never ask", a view calls tools of its server without a question, like the model. | This is the rule as the owner gave it. A stricter rule for apps is possible. |
