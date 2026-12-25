# MCP Apps: what a host must do

Notes for v3. They cover only the host side of the MCP Apps extension, `io.modelcontextprotocol/ui` (SEP-1865).
Everything was fetched and read on 2026-12-25. Nothing here is from memory.

How to read it:

- **MUST**, **SHOULD**, **MAY** are used as the spec uses them. A sentence without one of these words is a plain statement of the spec, not a requirement level that I added.
- "Stable" means the spec version `2026-01-26`. "Draft" means `specification/draft/apps.mdx` as it was on the fetch date. Names in `code` are exact.

## 1. Sources

| What | URL | Status |
|---|---|---|
| Stable spec, read in full | https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx | "Status: Stable (2026-01-26)" |
| Draft spec, read for host differences | https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/draft/apps.mdx | "Status: Draft" |
| ext-apps README (lists the two versions) | https://raw.githubusercontent.com/modelcontextprotocol/ext-apps/main/README.md | |
| SEP-1865 page | https://modelcontextprotocol.io/seps/1865-mcp-apps-interactive-user-interfaces-for-mcp.md | "Final". Short. It links to the **draft** file as "the full specification". |
| Extensions overview (negotiation) | https://modelcontextprotocol.io/extensions/overview.md | |
| Apps overview and build guide | https://modelcontextprotocol.io/extensions/apps/overview.md, `/build.md` | Not normative |
| Client matrix | https://modelcontextprotocol.io/extensions/client-matrix.md | |
| Reference host (not normative) | `examples/basic-host/src/sandbox.ts`, `implementation.ts`, `serve.ts` in the ext-apps repo | |

The README names two versions only: `2026-01-26` (Stable) and `draft` (Development). There is no newer dated folder in that list.
The GitHub API refused to list the `specification/` folder, so I could not check the folder itself. See Open points.

The stable spec says the extension is defined "per SEP-1724". The docs site describes the mechanism under SEP-2133. I did not fetch SEP-1724.

## 2. Capability negotiation

The host says that it supports MCP Apps. The stable spec gives this `initialize` request (`clientInfo` left out here):

```json
{
  "method": "initialize",
  "params": {
    "protocolVersion": "2024-11-05",
    "capabilities": {
      "extensions": {
        "io.modelcontextprotocol/ui": { "mimeTypes": ["text/html;profile=mcp-app"] }
      }
    }
  }
}
```

- `mimeTypes` is REQUIRED. It is the list of content types that the host supports.
- The spec says future versions may add `features` and `sandboxPolicies`. They do not exist yet.
- The server answers with `"extensions": { "io.modelcontextprotocol/ui": {} }` in its capabilities (extensions overview).
- With protocol version `2026-07-28` and later, the client sends the same object in each request, at `params._meta["io.modelcontextprotocol/clientCapabilities"].extensions` (extensions overview).
- For `2025-11-25` and earlier the `extensions` field "is not part of the published schemas", and supporting it "is not required for conformance" (extensions overview). So an old server may ignore it.
- Servers SHOULD check the client capability before they register tools with a UI, and SHOULD give a text-only fallback. Tools MUST return a meaningful `content` array even when a UI exists. So a host that does not show the UI still gets a usable result.

## 3. How a tool points at a UI

`tool._meta.ui` is a `McpUiToolMeta`: `resourceUri?: string` and `visibility?: Array<"model" | "app">`.

- New form: `tool._meta.ui.resourceUri`.
- Old form: `tool._meta["ui/resourceUri"]`. The spec calls it deprecated: "Will be removed before GA." A host should read both.
- If `ui.resourceUri` is present and the host supports MCP Apps, the host renders the tool result with that resource.
- The resource MUST exist on the server.
- Host MUST use `resources/read` to fetch the URI.
- Host MAY prefetch and cache the UI resource.
- Servers MAY leave UI-only resources out of `resources/list`. So the host cannot rely on the list.

### Visibility

| Value | Meaning |
|---|---|
| `"model"` | The tool is visible to and callable by the agent. |
| `"app"` | The tool is callable by the app, "from the same server connection only". |

- Default when omitted: `["model", "app"]`.
- Host MUST NOT include a tool in the agent's tool list when its visibility does not include `"model"`.
- Host MUST reject `tools/call` requests from apps for tools that do not include `"app"`.
- "Cross-server tool calls are always blocked for app-only tools."

## 4. The UI resource

- The URI MUST start with `ui://`.
- In `resources/read`, `mimeType` MUST be `text/html;profile=mcp-app`. (In the resource declaration the word is SHOULD.) Other types are reserved.
- The content MUST come as `text` (string) or `blob` (base64). It MUST be a valid HTML5 document.
- Stable: the metadata is on the content item of the `resources/read` result, at `contents[]._meta.ui`.

```typescript
interface UIResourceMeta {
  csp?: {
    connectDomains?: string[];   // fetch/XHR/WebSocket  -> connect-src
    resourceDomains?: string[];  // images, scripts, styles, fonts, media -> img-src, script-src, style-src, font-src, media-src
    frameDomains?: string[];     // nested iframes -> frame-src
    baseUriDomains?: string[];   // -> base-uri
  };
  permissions?: { camera?: {}; microphone?: {}; geolocation?: {}; clipboardWrite?: {} };
  domain?: string;
  prefersBorder?: boolean;
}
```

| Field | What the host does |
|---|---|
| `csp.connectDomains` | Empty or omitted = "no external connections (secure default)". |
| `csp.resourceDomains` | Empty or omitted = no external resources. Wildcard subdomains are allowed: `https://*.example.com`. |
| `csp.frameDomains` | Empty or omitted = `frame-src 'none'`. |
| `csp.baseUriDomains` | Empty or omitted = `base-uri 'self'`. |
| `permissions` | Host MAY honor them with the iframe `allow` attribute. Names map to `camera`, `microphone`, `geolocation`, `clipboard-write`. Apps SHOULD NOT assume they are granted. |
| `domain` | A dedicated origin for the view. "Host-dependent": each host defines the format. If omitted, the host uses its default sandbox origin. A host may ignore it. |
| `prefersBorder` | `true` = border and background wanted. `false` = not wanted. Omitted = host decides. |

## 5. Rendering: sandbox, origins, CSP

This is the part that matters most. The stable text and the draft text differ, so both are given.

### 5.1 Stable (2026-01-26): the sandbox proxy

"If the Host is a web page, it MUST wrap the View and communicate with it through an intermediate Sandbox proxy."

1. The Host and the Sandbox MUST have different origins.
2. The Sandbox MUST have the following permissions: `allow-scripts`, `allow-same-origin`.
3. The Sandbox MUST send `ui/notifications/sandbox-proxy-ready` to the host when it is ready.
4. Then the Host MUST send the raw HTML in `ui/notifications/sandbox-resource-ready`.
5. The Sandbox MUST load the raw HTML of the View with CSP settings that:
   - enforce the domains declared in `ui.csp`
   - use `frame-src 'none'` unless `frameDomains` is given
   - use `base-uri 'self'` unless `baseUriDomains` is given
   - block dangerous features (`object-src 'none'`)
   - apply restrictive defaults if there is no CSP metadata
   - if `permissions` is declared, the Sandbox MAY set the inner iframe's `allow` attribute
6. The Sandbox MUST forward messages between Host and View, in both directions, for any method that does not start with `ui/notifications/sandbox-`.
7. The Sandbox SHOULD NOT create requests of its own.
8. The Host MAY forward any message from the View to the MCP server, for any method that does not start with `ui/`. The Host SHOULD ensure the View's MCP connection is spec-compliant. It MAY block some messages or ask the user first.

So there are two iframes: the outer one (the proxy, on another origin than the host) and the inner one (the View).

What the stable spec says about the `sandbox` attribute, exactly:

- The outer frame (the Sandbox proxy): `allow-scripts`, `allow-same-origin`. That is the only list.
- The inner frame (the View): no list is given. `sandbox-resource-ready` has an optional `sandbox` field, "Optional override for inner iframe `sandbox` attribute".
- Security section: "All View content MUST be rendered in sandboxed iframes with restricted permissions."

The reference host is not normative. It sets `allow-scripts allow-same-origin allow-forms` on both frames (`implementation.ts` line 230, `sandbox.ts` line 46). Its proxy also checks `document.referrer` against an allowlist and checks `event.origin` on every message.

### 5.2 CSP

- **CSP Enforcement:** Host MUST construct CSP headers based on declared domains.
- **Restrictive Default:** If `ui.csp` is omitted, Host MUST use:

  ```
  default-src 'none';
  script-src 'self' 'unsafe-inline';
  style-src 'self' 'unsafe-inline';
  img-src 'self' data:;
  media-src 'self' data:;
  connect-src 'none';
  ```

- **No Loosening:** Host MAY further restrict but MUST NOT allow undeclared domains.
- **Audit Trail:** Host SHOULD log CSP configurations for security review.

The security section gives this construction when metadata exists (stable and draft are the same here):

```
default-src 'none';
script-src 'self' 'unsafe-inline' <resourceDomains>;
style-src 'self' 'unsafe-inline' <resourceDomains>;
connect-src 'self' <connectDomains>;
img-src 'self' data: <resourceDomains>;
font-src 'self' <resourceDomains>;
media-src 'self' data: <resourceDomains>;
frame-src <frameDomains, or 'none'>;
object-src 'none';
base-uri <baseUriDomains, or 'self'>;
```

- Host MUST block connections to undeclared domains.
- Host SHOULD warn users when a UI requires external domain access.
- Host MAY implement global domain allowlists and blocklists.
- The `allow` attribute example in the spec lists `camera`, `microphone`, `geolocation` only. `clipboardWrite` is missing from that example.
- The two CSP texts do not agree on one point: the default has `connect-src 'none'`, the construction has `connect-src 'self'`. See Open points.
- The spec does not say how to check a domain string before it goes into the header. The reference host drops entries that contain `;`, a quote, a space or a line break (`serve.ts`, `sanitizeCspDomains`). Its header is also wider than the spec text (`'unsafe-eval'`, `blob:`, `worker-src`).

### 5.3 Draft: what changes for a host

The draft replaces "Sandbox proxy" with "Rendering the MCP App". The double iframe is no longer required: "This specification does not require Hosts to use any one particular framing mechanism". The requirements are:

- If the Host is a web page, it MUST wrap the View in an iframe.
- The Host and the iframe MUST have different origins.
- The iframe MUST have the following sandbox flags: `allow-scripts`, `allow-same-origin`.
- The Host MUST NOT send any request or notification to the View before it receives `ui/notifications/initialized`.
- "The document loaded in the iframe must be served with CSP headers" (lower-case "must") with the same rules as in 5.1 point 5.
- The Host MAY set the `allow` attribute from `permissions`.
- Warning box: the document in the iframe "MUST be served by a server the Host controls, in order to guarantee that the security properties ... (e.g., CSP) are set via HTTP headers properly."

The draft describes two example layouts, both non-normative: a single sandboxed iframe (a shim on another origin that gets the HTML by `postMessage` and navigates itself to a `blob:` URL, or an endpoint on another origin that serves the HTML with the CSP header), and the double iframe of the stable version.

In both versions the frame that the host creates is on another origin and carries `allow-same-origin`. Neither version describes a single `srcdoc` frame with an opaque origin.

Other draft changes that touch a host:

| Draft addition | Host effect |
|---|---|
| "Metadata Location" | `_meta.ui` may also be on the `resources/list` entry. Hosts MUST check both, and prefer the content item. |
| Default CSP | Adds `object-src 'none'` to the default. |
| `entrypoints` on `_meta.ui` of a tool (`"global"`, `"thread"`) | Host MAY offer them. Host MUST NOT open one except on a user action in the host's own UI. Host MUST ignore entries it does not support. |
| `preferredDisplayMode`, `availableDisplayModes` on the resource | A hint only. |
| `ui/download-file` (View to Host) | Host SHOULD show a confirmation dialog and SHOULD sanitize filenames. Capability `downloadFile`. |
| `ui/set-view-state`, `hostContext.viewState` | Only if the host advertises `hostCapabilities.viewState`. Many MUST rules on storage keys and on never sending the state to the model or the server. |
| `ui/notifications/request-teardown` (View to Host) | Host MAY ignore it. If it accepts, it MUST send `ui/resource-teardown`. |
| App-provided tools: `tools/list`, `tools/call` from Host to View, `notifications/tools/list_changed` | Only if the view declares `appCapabilities.tools`. Hosts SHOULD show attribution, ask the user for tools that are not read-only, limit and log them. |
| `sampling/createMessage` from the View | Only if the host advertises `hostCapabilities.sampling`. Host SHOULD apply rate limits, cost controls and user approval. |
| `tools/list` from the View | Listed as "App → Host: List server tools". |
| New host capabilities | `downloadFile`, `updateModelContext`, `message`, `viewState`, `sampling`. |

A host can leave all of these out by not advertising the capability. The exception is "Metadata Location", which is a MUST.

## 6. Messages between host and view

Transport: JSON-RPC 2.0 over `postMessage`. The view acts as an MCP client. The host acts as an MCP server, and may pass requests on to the real server.

### 6.1 Order

1. Host renders the proxy. Proxy sends `ui/notifications/sandbox-proxy-ready`.
2. Host sends `ui/notifications/sandbox-resource-ready` with the HTML.
3. View sends the request `ui/initialize`. Host answers with `McpUiInitializeResult`.
4. View sends `ui/notifications/initialized`.
5. Host sends `ui/notifications/tool-input-partial` zero or more times, then `ui/notifications/tool-input`.
6. Host sends `ui/notifications/tool-result`, or `ui/notifications/tool-cancelled`.
7. Interactive phase.
8. Host sends the request `ui/resource-teardown`, waits for the answer, removes the iframe.

"The Host MUST NOT send any request or notification to the View before it receives an `initialized` notification."

### 6.2 All methods (stable)

| Method | Kind | Direction | Host rule |
|---|---|---|---|
| `ui/notifications/sandbox-proxy-ready` | notification | Proxy to Host | `params: {}`. Wait for it. |
| `ui/notifications/sandbox-resource-ready` | notification | Host to Proxy | `params: { html, sandbox?, csp?, permissions? }`. Host MUST send it once the proxy is ready. |
| `ui/initialize` | request | View to Host | View MUST send `appCapabilities`. Host answers with `protocolVersion`, `hostCapabilities`, `hostInfo`, `hostContext`. Host SHOULD include `hostContext`. |
| `ui/notifications/initialized` | notification | View to Host | Nothing may be sent to the view before it. |
| `ui/notifications/tool-input` | notification | Host to View | `params: { arguments }`. Host MUST send it, with the complete arguments, after initialize. At most once. Required before `tool-result`. |
| `ui/notifications/tool-input-partial` | notification | Host to View | Host MAY send it, zero or more times. MUST stop once `tool-input` is sent. |
| `ui/notifications/tool-result` | notification | Host to View | `params` is a `CallToolResult`. Host MUST send it when the tool completes (if the view is shown during the call). |
| `ui/notifications/tool-cancelled` | notification | Host to View | `params: { reason }`. Host MUST send it if the call was cancelled, for any reason. |
| `ui/notifications/host-context-changed` | notification | Host to View | `params: Partial<HostContext>`. Host MAY send it. |
| `ui/notifications/size-changed` | notification | View to Host | `params: { width, height }`. With flexible dimensions the host MUST listen and resize the iframe. |
| `ui/open-link` | request | View to Host | `params: { url }`. Host SHOULD open it in the default browser or a new tab. Result `{}`. May answer with error `-32000`, for example "Link opening denied by user". |
| `ui/message` | request | View to Host | `params: { role: "user", content: { type: "text", text } }`. Host SHOULD add it to the conversation, with that role. Host MAY request user consent. |
| `ui/update-model-context` | request | View to Host | `params: { content?, structuredContent? }`. Host SHOULD give it to the model in future turns. Each request replaces the last. Host MAY show it to the user. |
| `ui/request-display-mode` | request | View to Host | `params: { mode }`. Host MUST return the resulting mode, changed or not. |
| `ui/resource-teardown` | request | Host to View | `params: { reason }`. Host MUST send it before it removes the view. Host SHOULD wait for the answer. |

The spec lists `ui/resource-teardown` under "Notifications (Host → View)", but it has an `id` and a response. It is a request.

Standard MCP messages that a view may send (stable):

| Method | Note |
|---|---|
| `tools/call` | Runs a tool on the MCP server, through the host. Subject to visibility (section 3). |
| `resources/read` | Reads a resource, through the host. |
| `notifications/message` | A log message to the host. |
| `ping` | Health check. |

The draft adds `tools/list`, `notifications/tools/list_changed` and `sampling/createMessage` (section 5.3).

The stable example of a raw client sends `initialize` with `protocolVersion: "2026-01-26"`. The rest of the spec names `ui/initialize`.
The spec text does not give the full parameters of `ui/initialize`. The JSON schema in the npm package `@modelcontextprotocol/ext-apps` 2.2.0 (`dist/src/generated/schema.json`, `McpUiInitializeRequest`) requires `appInfo`, `appCapabilities` and `protocolVersion`. Its `McpUiInitializeResult` requires `protocolVersion`, `hostInfo`, `hostCapabilities` and `hostContext`. That package follows the draft, not only the stable version.

### 6.3 Host capabilities (in the `ui/initialize` result)

| Field | Meaning |
|---|---|
| `openLinks?: {}` | Host can open external URLs. |
| `serverTools?: { listChanged? }` | Host can proxy tool calls to the server. |
| `serverResources?: { listChanged? }` | Host can proxy resource reads. |
| `logging?: {}` | Host accepts log messages. |
| `sandbox?: { permissions?, csp? }` | What the host granted: the permissions and the approved CSP domains. |
| `experimental?: {}` | |

### 6.4 Host context

`hostContext` fields, all optional:

| Field | Type |
|---|---|
| `toolInfo` | `{ id?: RequestId, tool: Tool }`, the tool call that created the view |
| `theme` | `"light" \| "dark"` |
| `styles` | `{ variables?, css?: { fonts? } }`. Variable names are fixed, for example `--color-background-primary`, `--color-text-primary`, `--font-sans`, `--border-radius-md`. |
| `displayMode` | `"inline" \| "fullscreen" \| "pip"` |
| `availableDisplayModes` | `string[]`, the modes the host supports |
| `containerDimensions` | `{ height } \| { maxHeight? }` and `{ width } \| { maxWidth? }` |
| `locale` | BCP 47 |
| `timeZone` | IANA |
| `userAgent` | Host application identifier |
| `platform` | `"web" \| "desktop" \| "mobile"` |
| `deviceCapabilities` | `{ touch?, hover? }` |
| `safeAreaInsets` | `{ top, right, bottom, left }` |

### 6.5 Display modes

- Modes: `inline` (default, in the content flow), `fullscreen`, `pip` (floating).
- Host MUST NOT switch the view to a mode that is not in its `appCapabilities.availableDisplayModes`, if set.
- Host MUST return the resulting mode in the response to `ui/request-display-mode`.
- If the mode is not available, Host SHOULD return the current mode.
- Host MAY decline requests from views that did not declare the mode.
- Host tells the view about a change with `ui/notifications/host-context-changed` (`displayMode`).

## 7. Security requirements in one list

| # | Requirement | Level | Where |
|---|---|---|---|
| 1 | Render all view content in sandboxed iframes with restricted permissions | MUST | Security, Mitigations 1 |
| 2 | A web host wraps the view and talks to it through a Sandbox proxy | MUST (stable). Draft: an iframe, any layout | Sandbox proxy |
| 3 | Host and Sandbox have different origins | MUST | Sandbox proxy 1 |
| 4 | Sandbox has `allow-scripts`, `allow-same-origin` | MUST | Sandbox proxy 2 |
| 5 | Build the CSP from the declared domains, with the restrictive default when `ui.csp` is omitted | MUST | Host Behavior, Mitigations 4 |
| 6 | Never allow undeclared domains. Block connections to them | MUST NOT / MUST | Host Behavior, Mitigations 4 |
| 7 | Warn the user when a UI needs external domains | SHOULD | Mitigations 4 |
| 8 | Log the CSP configuration | SHOULD | Host Behavior |
| 9 | Fetch the UI only with `resources/read` | MUST | Resource Discovery |
| 10 | Hide tools without `"model"` from the agent | MUST NOT include | Visibility |
| 11 | Reject `tools/call` from an app for a tool without `"app"` | MUST | Visibility |
| 12 | Send nothing to the view before `initialized` | MUST NOT | Sandbox proxy 6 |
| 13 | Messages from the view may be blocked or put to the user for approval | MAY | Sandbox proxy 8 |
| 14 | Consent for `ui/message` | MAY | `ui/message` |
| 15 | Links: open in the default browser or a new tab. The host may deny | SHOULD | `ui/open-link` |
| 16 | Send `ui/resource-teardown` before removing the view, and wait for the answer | MUST, SHOULD | `ui/resource-teardown` |

"Host behavior" lists in the security section that carry no MUST or SHOULD word:

- Auditable communication: "Validate all incoming messages from UI iframes", "Reject malformed message types", "Log View-initiated RPC calls for security review".
- Predeclared resource review: "Review HTML content for obvious malicious patterns", "Generate hash/signature for resources", "Warn users about suspicious content", "Implement allowlists/blocklists based on resource hashes".
- Other risks: "Hosts should clearly indicate sandboxed UI boundaries." "Hosts should implement resource limits."

What the stable spec does not require: user consent before a view is shown, and user consent for a `tools/call` from a view. It leaves both to the host (row 13).

The spec's threat list: harmful HTML from a malicious server, sandbox escape, unauthorized tool calls, sending host data away, phishing.

## 8. Open points

1. **Which text to follow.** The stable version requires the double iframe. The draft drops that and requires CSP as HTTP headers from a server that the host controls. The SEP page links to the draft. The lead must choose one. Both need a second origin.
2. **A single `srcdoc` frame with an opaque origin** (sandbox without `allow-same-origin`) is not described in either version. Both ask for another origin and for `allow-same-origin`. It may be stricter in effect, but it is not what the text says, and views that need their own storage would not work in it.
3. **The `sandbox` attribute of the inner frame** is not given in the stable spec. Only the reference host shows one, and that includes `allow-same-origin` and `allow-forms`.
4. **`connect-src`**: `'none'` in the default, `'self'` in the construction example. With a proxy on its own origin, `'self'` means the proxy's origin.
5. **CSP by header or by `<meta>`**: stable says "construct CSP headers" and "load ... with CSP settings". The draft says HTTP headers. A `<meta>` tag is not named anywhere.
6. **`ui/initialize` parameters** are not fully specified in the spec text. Section 6.2 gives them from the package schema, which is newer than the stable spec.
7. **`initialize` or `ui/initialize`**: the raw example in "Transport Layer" sends `initialize`. The rest of the spec says `ui/initialize`.
8. **Domain strings**: the spec gives no validation rule for the entries of `csp`. A hostile server could try to inject CSP text.
9. **`domain`**: the format is host-defined. This host has to say that it ignores it, or define one.
10. **Old protocol versions**: `capabilities.extensions` is not in the schema for `2025-11-25` and earlier. Servers on those versions may never see the capability.
11. **Not fetched**: SEP-1724; the listing of the `specification/` folder (the GitHub API refused); the API docs at apps.extensions.modelcontextprotocol.io.
12. **Client matrix**: in the Markdown copy, the MCP Apps cell is empty for most hosts and for the MCP Python SDK. The TypeScript SDK row says "Via ext-apps" (`src/app-bridge.ts`, v2.2.0). Marks may have been lost in the Markdown copy, so do not read the empty cells as "no support".
