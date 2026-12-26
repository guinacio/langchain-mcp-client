# Skills extension: what a host must do

Notes for this app. Not a copy of the specification.

| | |
|---|---|
| Extension | `io.modelcontextprotocol/skills` |
| Read on | 2026-12-25 |
| SEP | [SEP-2640](https://modelcontextprotocol.io/seps/2640-skills-extension), status **Final**, Extensions Track, created 2026-04-23 |
| Overview page | [modelcontextprotocol.io/extensions/skills/overview](https://modelcontextprotocol.io/extensions/skills/overview) |
| Skill format | [Agent Skills specification](https://agentskills.io/specification) |
| Repository | [modelcontextprotocol/ext-skills](https://github.com/modelcontextprotocol/ext-skills). I read its `README.md`, `docs/decisions.md` and the normative text, [`specification/beta/skills.mdx`](https://github.com/modelcontextprotocol/ext-skills/blob/main/specification/beta/skills.mdx). I could not list its folders (the GitHub API refused), so I do not know if there are other versions. |

The SEP page says it is a historical record and that later changes are not in it. The overview page is newer. Where they differ, the difference is named below.

## 1. What a skill is

- A skill is a folder. It has a `SKILL.md` at its root. Other files are optional.
- `SKILL.md` starts with YAML frontmatter. `name` and `description` are required.
- `name`: 1 to 64 characters, lower case letters, digits and hyphens. `description`: 1 to 1024 characters. Other fields of the format: `license`, `compatibility`, `metadata`, `allowed-tools`.
- Each file is an MCP resource. The address is `skill://<skill-path>/<file-path>`. A server MAY use another scheme.
- The last part of `<skill-path>` MUST be the `name`. So `skill://acme/billing/refunds/SKILL.md` has the name `refunds`.
- The first part of the path is where a host name would be in a URL. A client MUST NOT look it up in DNS or connect to it.
- A host MUST NOT decide that a resource is a skill because of its scheme. A skill is what `skills/list` lists, or what `skills/get` confirms.

## 2. How a server says that it has skills

In its capabilities:

```json
{ "capabilities": { "resources": {}, "extensions": { "io.modelcontextprotocol/skills": { "directoryRead": true } } } }
```

- An empty object means: skills, without `resources/directory/read`.
- The server MUST then have `skills/list` and `skills/get`, and the `resources` capability.
- A client sends `skills/list` and `skills/get` only after it saw this.
- A client MUST NOT send `resources/directory/read` unless `directoryRead` is `true`.
- The SEP does not say what a client declares. The Python SDK and FastMCP put `io.modelcontextprotocol/skills` in the client capabilities as well.

## 3. Methods

| Method | Must a server have it | Request | Result |
|---|---|---|---|
| `skills/list` | Yes | `cursor`, optional | `skills`, a list of entries. `nextCursor`, optional. |
| `skills/get` | Yes | `uri` of a `SKILL.md` | `skill`, one entry |
| `resources/read` | Yes, it is the base protocol | `uri` | The file |
| `resources/directory/read` | Only with `directoryRead` | `uri` of a folder, `cursor` | `resources`, the direct children. A folder has the type `inode/directory`. |

On protocol 2026-07-28 and later the results also have `ttlMs` and `cacheScope`. These say how fresh a list is. They say nothing about the content. The overview page says list and get results MUST have `resultType: "complete"`, `ttlMs` and `cacheScope`. The SEP says this only for protocol 2026-07-28 and later.

An unknown address gives the error `-32602` for `skills/get` and `resources/directory/read`.

### One entry

```json
{
  "uri": "skill://code-review/SKILL.md",
  "frontmatter": { "name": "code-review", "description": "Review code using the team's checklist." },
  "resources": [
    { "uri": "skill://code-review/SKILL.md", "digest": "sha256:d2489d6c…", "size": 149 },
    { "uri": "skill://code-review/references/checklist.md", "digest": "sha256:dbab2de7…", "size": 65 }
  ]
}
```

- `frontmatter` is the whole frontmatter of `SKILL.md` as JSON.
- `resources` is every file of the skill with its SHA-256 digest and its size in bytes. `SKILL.md` is one of them. Each file is there once. Each is inside the folder of the skill.
- Or `resources` is the text `"dynamic"`. Then the server makes the files on demand and there is nothing to check them against.
- An entry without `resources`, or with another value, is not valid. A host MUST NOT load it.
- A list MAY be empty or have only a part of the skills. A host MUST NOT read this as "the server has no skills".
- An entry of `skills/list` is complete. A host does not need `skills/get` for a listed skill.

## 4. What a host MUST do

### Identity and names

1. A skill is identified by the server and the address together. Never by the address alone, never by the name. This holds for the list of skills, for approvals and for a cache.
2. The server is identified by the name that the host gave it. Not by the name that the server reports about itself.
3. Names are not unique. Two skills with the same name in one list MUST both be kept and told apart, for example by their path.
4. A skill from a server MUST NOT take the place of a skill with the same name from another server or from the host itself.

### Loading

5. A host MUST be able to load a skill from its address alone, also when no list has it. `skills/get` gives the entry.
6. A host MUST NOT fetch any file before it is needed. Not when it connects, not when it lists, not when a person approves. `SKILL.md` is fetched when the skill is loaded. Another file is fetched when it is read.
7. Reading a `SKILL.md` with `resources/read` is not loading the skill. Only the host's own way of loading counts: it checks the content, asks the person where that is required, and keeps the entry.
8. After `SKILL.md` leaves the model's context, the host no longer acts on the skill. Until then it keeps the entry it loaded the skill from. It MAY keep it longer.

### Checks, when the entry has a list of files

9. A read of a file MUST go only to an address in the kept entry. An address that is not there is a failed check.
10. The size in bytes MUST match the entry.
11. The SHA-256 digest of the bytes MUST match the entry. The form is `sha256:` and 64 lower case hex digits.
12. The frontmatter of the fetched `SKILL.md` MUST be parsed and compared field by field with the `frontmatter` of the entry. This also holds for a `"dynamic"` skill.
13. Content that fails a check MUST NOT be used. To go on, the host asks `skills/get` for a new entry and starts from that.
14. A match proves only that the list and the file agree. Both come from the same server. A host MUST NOT treat the digest as a protection against the server.

### Limits

15. A host MUST accept a skill with up to 512 files and up to 16 MiB (16,777,216 bytes) in total. It MAY accept more.
16. Both can be counted from the entry, before any file is fetched. A host that refuses a skill for its size SHOULD say so.

### Security

17. The text of a skill is untrusted input for the model, like any other text from a server.
18. The host MUST tell the model which server the text comes from, at the place where the text enters the context.
19. A skill from a server is a higher risk than a tool call on that server. It can tell the model to run things on the host.
20. Nothing in a skill may make the host run code without the person's approval for that skill. This covers fields that the host parses, such as hooks. It also covers a tool of the host that runs code while the model acts on the skill.
21. A read that the model asks for MUST go to the server of the skill. A skill from server A MUST NOT cause a read on server B. Such a read needs a question to the person that names both servers.
22. `allowed-tools` in the frontmatter MUST be ignored for a skill from a server, unless the person approved exactly that.
23. A skill has no more authority than other context. Whether a skill is loaded at all is for the person to decide.
24. A skill inside another skill is only a file of the outer skill. Its frontmatter MUST NOT take effect. To load it as a skill, the person has to agree again.
25. If the host stores an approval, the approval is for the set of addresses and digests of that moment. Another set means the approval is gone. An approval never covers a `"dynamic"` skill for the future.
26. A cache on disk MUST be safe from the model and its tools, or each file MUST be hashed again when it is used. It MUST NOT be in a folder where the host looks for its own skills.

### SHOULD and MAY

- SHOULD show which server a skill is from.
- SHOULD let the person read a skill before the model gets it.
- SHOULD tell the person about two skills with the same name.
- SHOULD keep checked files in a cache, filled as files are read.
- SHOULD give the model a way to see what is in a folder of a skill, when the server has `directoryRead`. For a skill with a file list, the host MAY answer from that list.
- SHOULD show a changed skill as "changed, approve it again", not as a read error.
- MAY ask the person before each skill or each server.
- MAY refuse `"dynamic"` skills.

## 5. The example of the SEP for a host

Not required. The SEP calls it one possible way.

- The host keeps one list of skills from all servers, built from `skills/list` only.
- The model sees the name, the description, the server and the address of each skill that is turned on.
- The model gets a tool `read_skill(server, uri)`. This is the only way a skill is loaded. A call with an address that the host does not know leads to `skills/get`.
- The model gets a tool `read_resource(server, uri)` for the other files. The result of `read_skill` names the server and the root address, so the model can build the address of `references/GUIDE.md`.
- A relative path in `SKILL.md` is relative to the folder of that `SKILL.md`.

## 6. What the libraries do

See [plan.md](../plan.md), section 4. In short: `mcp` 2.4.1 and `fastmcp` 4.2.11 have the wire types, the checks and a server side. Both call the API provisional.

## Open points

- Older protocol versions: the normative text says it is written "against base protocol revision `2026-07-28` or later". FastMCP's client and server refuse skills on an older connection. So this app uses skills only on a `2026-07-28` connection.
- Whether `skills/get` results carry `ttlMs` and `cacheScope` is left open in the SEP. The overview page says they MUST.
- The SEP does not say how long a host may reuse an entry of `skills/list`.
- "Acting on a skill" ends "at the earliest" when `SKILL.md` leaves the context. The SEP gives no rule for a long chat that is cut or summarised.
- What counts as a "host-side code-execution tool" is not defined. An MCP tool of another server that runs commands is not named.
