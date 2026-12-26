# Tasks extension: notes for a host

Extension identifier: `io.modelcontextprotocol/tasks`. Defined by SEP-2663.
These notes list what a host or client must do, and what it may rely on from a server.
Every line comes from a page that was fetched on 2026-12-25. Nothing is from memory.
S3, S4 and the draft were fetched again on 2026-12-26 and compared with these notes.

## 1. Sources

All fetched on 2026-12-25.

| # | What | URL | Fetched |
|---|---|---|---|
| S1 | SEP-2663, Tasks Extension | https://modelcontextprotocol.io/seps/2663-tasks-extension.md | Yes |
| S2 | Tasks overview page | https://modelcontextprotocol.io/extensions/tasks/overview.md | Yes |
| S3 | Normative text in the `ext-tasks` repository, snapshot `2026-07-28` | https://raw.githubusercontent.com/modelcontextprotocol/ext-tasks/main/specification/2026-07-28/tasks.md | Yes |
| S4 | Schema, snapshot `2026-07-28` | https://raw.githubusercontent.com/modelcontextprotocol/ext-tasks/main/schema/2026-07-28/schema.ts | Yes |
| S5 | `ext-tasks` README | https://raw.githubusercontent.com/modelcontextprotocol/ext-tasks/main/README.md | Yes |
| S6 | Multi Round-Trip Requests (MRTR), core spec `2026-07-28` | https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr.md | Yes |
| S7 | Subscriptions, core spec `2026-07-28` | https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions.md | Yes |
| S8 | Extensions overview (negotiation) | https://modelcontextprotocol.io/extensions/overview.md | Yes |
| S9 | Changelog of core spec `2026-07-28` | https://modelcontextprotocol.io/specification/2026-07-28/changelog.md | Yes |
| S10 | Old tasks, core spec `2025-11-25` (SEP-1686) | https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks.md | Yes |
| S11 | Extension client matrix | https://modelcontextprotocol.io/extensions/client-matrix.md | Yes |

Not fetched:

- The file list of the `ext-tasks` repository. `github.com` and `api.github.com` answered 403 for this repository. I found S3 and S4 by trying paths on `raw.githubusercontent.com`. Other files may exist that I did not see.
- `specification/draft/tasks.md` in the same repository was fetched. It differs from S3 in two lines, both links to the MRTR page.
- The reference implementation that the SEP names (mcpkit, Go) was not read.

## 2. Status

- S1 states: **Status: Final**, type **Extensions Track**, created 2026-04-27.
- S1 carries a note: a Final SEP is a historical record. Later changes are not in it. So S3 and S4 are the text to follow.
- S8 lists MCP Tasks at stage **"Beta, to Core"**.
- S5 lists the schema `2026-07-28` as **Stable** and `draft` as **Development**.
- S9, item 6: the core spec `2026-07-28` removed the old experimental tasks and points to this extension.
- S11: the client matrix has 45 rows. One has an entry in the Tasks column: Microsoft Agent Framework, "Partial". The FastMCP row is empty there.

## 3. What changed since SEP-1686 (core spec `2025-11-25`)

The two are **not wire-compatible** (S1, Backward Compatibility).

| Topic | `2025-11-25` (S10) | Extension (S3) |
|---|---|---|
| Who decides | The client. It adds `task: {"ttl": …}` to `tools/call` params. | The server. The client sends no task flag. |
| Capability | `capabilities.tasks.requests.tools.call`, `tasks.list`, `tasks.cancel` in `initialize`. | `extensions["io.modelcontextprotocol/tasks"]: {}`. |
| Per-tool flag | `execution.taskSupport`: `"required"`, `"optional"`, `"forbidden"` in `tools/list`. | None. |
| Create result | `{"task": {...}}`, nested. | Flat task fields plus `resultType: "task"`. |
| Field names | `ttl`, `pollInterval`. | `ttlMs`, `pollIntervalMs`. |
| Get the result | `tasks/result`, blocks until terminal. | Inlined in `tasks/get` as `result` or `error`. `tasks/result` is removed. |
| List | `tasks/list`. | Removed. |
| Input during a task | Server sends `elicitation/create` with `_meta["io.modelcontextprotocol/related-task"]`. Client calls `tasks/result` early. | `inputRequests` in `tasks/get`, answered with `tasks/update`. |
| Cancel result | Returns the task, already `cancelled`. Cancel of a terminal task is error `-32602`. | Empty acknowledgement. The task may end in another state. |
| Status notification | `notifications/tasks/status`. | `notifications/tasks`, only after `subscriptions/listen`. |
| Tool error (`isError: true`) | Task is `failed`. | Task is `completed`. `failed` is for JSON-RPC errors only. |
| Client-hosted tasks (sampling, elicitation) | Yes. | Removed. |

Rules for mixed peers (S1):

- Under protocol `2025-11-25` this extension is not defined. Servers MUST NOT treat the extension capability as enabling tasks there.
- Under the new protocol version, servers MUST ignore a `task` parameter on `tools/call`.
- Under the new protocol version, a call to `tasks/result` MUST get `-32601` (Method Not Found).
- Servers MUST NOT advertise the old `tasks.*` capabilities under a protocol version that includes this extension.

## 4. Capability negotiation

Protocol `2026-07-28` has no `initialize`. Capabilities travel with each request (S8).

The client declares the extension in **every** request, under `params._meta`:

```json
{
  "params": {
    "_meta": {
      "io.modelcontextprotocol/clientCapabilities": {
        "extensions": { "io.modelcontextprotocol/tasks": {} }
      }
    }
  }
}
```

The server declares it in the result of `server/discover`:

```json
{ "result": { "capabilities": { "extensions": { "io.modelcontextprotocol/tasks": {} } } } }
```

- The settings object is empty. "An empty object indicates support."
- Client MUST be prepared to handle either `CallToolResult` or `CreateTaskResult` for any supported request, once it has declared the extension.
- Client MUST treat a `CreateTaskResult` on an unsupported request type as an invalid response.
- The declaration does not mean that the client wants a task. "Clients do not signal task preference on the request itself."
- Server MAY return `CreateTaskResult` instead of the standard result, per request, at its own discretion.
- Server MUST NOT return `CreateTaskResult` to a client that did not declare the extension **on that request**, "regardless of prior declarations".
- A server that never creates a task is compliant.
- If a server cannot answer without a task and the client did not declare the extension, the server MUST return error `-32021` with `data.requiredCapabilities.extensions["io.modelcontextprotocol/tasks"]`.

Supported request: **`tools/call` only**. Implementations SHOULD be designed so that more request types can follow.

## 5. Methods and shapes

| Method | Direction | Params | Result |
|---|---|---|---|
| `tools/call` | client to server | unchanged | `CallToolResult`, or `CreateTaskResult` with `resultType: "task"` |
| `tasks/get` | client to server | `{ "taskId": string }` | `GetTaskResult` = task fields + `resultType: "complete"` + one of `result`, `error`, `inputRequests` |
| `tasks/update` | client to server | `{ "taskId": string, "inputResponses": {...} }` | `{ "resultType": "complete" }` |
| `tasks/cancel` | client to server | `{ "taskId": string }` | `{ "resultType": "complete" }` |
| `notifications/tasks` | server to client | full task, same as `tasks/get` would return | none |

`resultType` values: `"complete"`, `"input_required"` (MRTR), `"task"` (this extension).

- Server MUST set `resultType` to `"task"` on `CreateTaskResult`, and MUST NOT set it on anything else.
- `resultType` MUST be `"complete"` on the results of `tasks/get`, `tasks/update` and `tasks/cancel`.

### Task fields

| Field | Type | Required | Notes |
|---|---|---|---|
| `taskId` | string | yes | Made by the server. |
| `status` | `"working"`, `"input_required"`, `"completed"`, `"failed"`, `"cancelled"` | yes | |
| `statusMessage` | string | no | For any status. "MAY be exposed to the end-user or model." |
| `createdAt` | string, ISO 8601 | yes | |
| `lastUpdatedAt` | string, ISO 8601 | yes | |
| `ttlMs` | integer or `null` | yes | From creation. `null` means unlimited. MAY change during the task. |
| `pollIntervalMs` | integer | no | Suggested. MAY change during the task. |
| `inputRequests` | map | only with `input_required` | See section 9. |
| `result` | object | only with `completed` | Same shape as the result of the original request, for example `CallToolResult`. |
| `error` | object | only with `failed` | The JSON-RPC error: `code`, `message`. |

`CreateTaskResult` is flat: `Result & Task`. Example from S3:

```json
{
  "resultType": "task",
  "taskId": "786512e2-9e0d-44bd-8f29-789f320fe840",
  "status": "working",
  "createdAt": "2025-11-25T10:30:00Z",
  "lastUpdatedAt": "2025-11-25T10:40:00Z",
  "ttlMs": 60000,
  "pollIntervalMs": 5000
}
```

## 6. States and transitions

| From | To |
|---|---|
| start | `working` (typical) |
| `working` | `input_required`, `completed`, `failed`, `cancelled` |
| `input_required` | `working`, `completed`, `failed`, `cancelled` |
| `completed`, `failed`, `cancelled` | nothing. These are terminal. |

- The table is the state diagram in S3. S3 gives the diagram without a MUST.
- S3: the first status in `CreateTaskResult` "may have any valid Task Status value, including `completed` or `failed`". So a host must not assume `working` at creation.
- `completed` includes a tool result with `isError: true`.
- `failed` MUST NOT be used for errors that are not JSON-RPC errors.
- S2 says of the terminal states: "once reached, the task's state does not change."

## 7. Creation

- The client uses the `taskId` from `CreateTaskResult` for all later calls.
- Server MUST NOT return `CreateTaskResult` until a `tasks/get` for that `taskId` would resolve. So the host may poll at once and need not guess.
- A server that uses MRTR before it creates a task SHOULD finish all MRTR exchanges first. So a host can see `resultType: "input_required"` one or more times, and then `resultType: "task"`, for the same call.
- The MRTR phase and the task phase keep separate `inputRequests` keys. Clients need not deduplicate across the two.

## 8. Polling, TTL, result

- Clients poll with `tasks/get`.
- Client SHOULD respect `pollIntervalMs`. It MAY change, so read it from each response.
- Server MAY rate-limit a client that polls faster.
- Client SHOULD poll until a terminal status, or until it sends `tasks/cancel`.
- Client SHOULD persist task IDs to durable storage, so that polling can resume after a crash or restart.
- With a non-null `ttlMs`, the client MAY treat `createdAt` + `ttlMs` as a backstop and then consider the task no longer usable.
- Server MAY mark a task `failed` after the TTL, and delete it later at any time.
- After deletion, `tasks/get` returns error `-32602`. That is compliant.
- The result is not fetched with a separate call. It is the `result` field of `tasks/get` when `status` is `completed`.
- `result` MUST be what the original request would have returned. `error` MUST be the JSON-RPC error.
- `tasks/get` is a pure read. It can be repeated safely (S1, Rationale).
- No minimum, maximum or default interval is given. No rule says what to do when `pollIntervalMs` is absent.

## 9. Input during a task

`inputRequests` is a map. Keys are made by the server. Values are request objects (S6): `elicitation/create`, `sampling/createMessage` or `roots/list`.

```json
"inputRequests": {
  "name": {
    "method": "elicitation/create",
    "params": { "mode": "form", "message": "Please enter your name.",
                "requestedSchema": { "type": "object", "properties": { "name": { "type": "string" } }, "required": ["name"] } }
  }
}
```

The answer goes in `tasks/update`. Each value is the result that the request would normally get, for example an `ElicitResult`:

```json
{ "method": "tasks/update",
  "params": { "taskId": "…", "inputResponses": { "name": { "action": "accept", "content": { "input": "Luca" } } } } }
```

- `inputRequests` MUST contain all outstanding requests. It is a snapshot. The same request comes again on the next poll until it is answered.
- Client MUST treat each entry as it would the same standalone request. An elicitation here has "the same trust model and user-facing behavior as a direct `elicitation/create` request".
- Client SHOULD send `tasks/update` with `inputResponses` for the outstanding requests. One call or several.
- Client SHOULD deduplicate keys across polls, so that a person sees each question once.
- Client SHOULD track keys so that it answers each request once.
- Each key in `inputResponses` MUST match an outstanding key.
- Client SHOULD keep observing the task after `tasks/update`.
- Server MUST keep each key unique for the life of the task, and MUST NOT reuse a key.
- Server SHOULD ignore answers for unknown or already answered keys.
- Server MAY accept a subset of the answers. The task then stays `input_required`. It is a MAY, so a client that sends all answers together is on the safe side.
- The acknowledgement is eventually consistent. The status MAY still be `input_required` right after the ack.
- S6: a server MUST NOT send an input request that the client did not declare support for. Example: no `elicitation/create` without the `elicitation` capability.
- Sampling and Roots are deprecated in core spec `2026-07-28` (deprecated-features page of the same spec).

## 10. Cancellation

- Client sends `tasks/cancel` with `taskId`.
- `notifications/cancelled` MUST NOT be used to cancel a task.
- Server MUST acknowledge with an empty result. Server SHOULD return an error for an unknown `taskId`.
- Cancellation is cooperative. "A server is not obligated to actually stop the work."
- After the ack the status MAY still be `working`. The task MAY end `completed` or `failed`.
- Client MAY delete all its state for the task as soon as it has sent the cancellation. It does not need to poll again.

## 11. Notifications

- Server MAY push `notifications/tasks`. Polling stays valid. Client MAY do both.
- To get them, the client sends `subscriptions/listen` with `params.notifications.taskIds: string[]`.
- The server answers with `notifications/subscriptions/acknowledged`. Its `params.notifications.taskIds` lists the tasks it agreed to report.
- Each notification carries the full task, with `result`, `error` or `inputRequests`.
- S7: every notification on the stream carries `_meta["io.modelcontextprotocol/subscriptionId"]`. On stdio the client MUST use it to match notifications to subscriptions.
- `notifications/progress` and `notifications/message` MUST NOT be sent on that stream for a task, "and are not supported on tasks in general". Progress text can only come through `statusMessage`.
- A `subscriptions/listen` for tasks from a client that did not declare the extension MUST get error `-32021`.

## 12. Errors

| Case | Code | Level |
|---|---|---|
| Unknown, invalid or expired `taskId` on `tasks/get` | `-32602` | Server MUST |
| Same on `tasks/update`, `tasks/cancel` | `-32602` | Server SHOULD |
| Internal error | `-32603` | Server MUST |
| `tasks/get`, `tasks/update`, `tasks/cancel` or task subscription from a client that did not declare the extension | `-32021` | Server MUST |
| Tool cannot run without a task, client did not declare the extension | `-32021` | Server MUST |
| `tasks/result` under the new protocol version | `-32601` | Server MUST (S1) |

Two kinds of failure, kept apart:

- JSON-RPC error during the work: status `failed`, field `error` MUST be present, `statusMessage` SHOULD explain.
- Tool error: status `completed`, `result.isError` is `true`.

## 13. Streamable HTTP

- For `tasks/get`, `tasks/update` and `tasks/cancel` the client MUST set the header `Mcp-Name` to the value of `params.taskId`.
- `Mcp-Method` is the method name, as for every request.

## 14. Security

- Host MUST apply the same trust model to `inputRequests` as to standard elicitation and sampling requests. "A task is not a higher-trust channel."
- Server MAY use the task ID as a bearer token for its stored state. So a host should treat a `taskId` as a secret: no logs, no URLs, no export. (The "should" is my reading. The spec states only the server side.)
- Server MUST generate IDs with enough entropy that they cannot be guessed.
- Server MUST check authentication and authorization on each task request.
- There is no `tasks/list`. A host cannot ask a server which tasks exist. It must keep the IDs itself.

## 15. Open points

1. **Protocol version name.** S1 says `2026-06-30`. The published spec and S3, S4 say `2026-07-28`. I take S1 to be out of date.
2. **No way to see which tools may become tasks.** `execution.taskSupport` is gone. A host learns it only from the result of the call.
3. **No way to ask for, or refuse, a task per call.** A host that declares the extension must accept a task for any `tools/call`.
4. **Polling without `pollIntervalMs`.** No default is given.
5. **First response.** `CreateTaskResult` is `Result & Task`. The text does not say whether a task that is already `completed` at creation carries `result` there. A host should call `tasks/get` once in any case.
6. **`cancelled` and `inputRequests`.** The spec does not say what a client does with open questions when the task ends by itself. Closing them is the obvious reading.
7. **Declining input.** A person can answer an elicitation with `decline` or `cancel`. The spec does not say whether the task then continues, fails or waits.
8. **Old servers.** On a `2025-11-25` connection the extension does not apply. A host that wants tasks there needs the SEP-1686 flow as a second code path, or goes without.
9. **`Mcp-Name` for task methods.** The core transport page lists `Mcp-Name` only for `tools/call`, `resources/read` and `prompts/get`. The task rule is in S3 only.
10. **Lifecycle move.** SEP-3392 plans to move the `ext-tasks` text to `specification/beta/…`. The URL of S3 may change.
11. **S1 examples.** Two `tasks/get` examples in S1 show `resultType: "task"`. S3 shows `"complete"`, which matches the rule.
