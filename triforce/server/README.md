# triforce/server — DANTE UI WebSocket server

FastAPI server exposing the Executor to the UI over a single WebSocket at
`ws://127.0.0.1:8420/ws` (health: `GET http://127.0.0.1:8420/healthz`,
alias `/health`). The wire protocol is defined in
[`ui/ARCHITECTURE.md`](../../ui/ARCHITECTURE.md) §2 and mirrored in
`ui/web/src/protocol.ts` (client) and `triforce/server/protocol.py` (server).

## Install (deliberately NOT in pyproject.toml)

Server dependencies are installed manually so the core `triforce` package
stays dependency-light:

```sh
pip install fastapi "uvicorn[standard]" websockets
# optional, for the selftest's WebSocket TestClient:
pip install httpx
```

## Run

```sh
uvicorn triforce.server.app:app --host 127.0.0.1 --port 8420
# or equivalently:
python -m triforce.server   # binds 127.0.0.1:8420 (loopback only)
```

## Selftest

```sh
python -m triforce.server.selftest
```

Runs protocol smoke assertions (handshake, chat streaming, cancel, malformed
frames, disconnect mid-stream, sequential connections) against the simulated
Executor via fastapi's TestClient; exits 0 with a skip message if fastapi or
httpx is missing. The import-guard check (module imports without fastapi)
always runs.

## Protocol summary (v1)

Every JSON frame carries `v: 1` and `type`. Unknown types, unknown fields,
and frames with `v` above 1 are logged and dropped; malformed frames get an
`error` with code `bad_message`.

Client → server: `client.hello {client}`, `chat.send {id, text}`,
`chat.cancel {id}`, `ping`.

Server → client, per connection:

1. `server.hello {protocol: 1, simulated}` — `simulated: true` means the
   demo responder is answering (see below).
2. `agent.state {state}` and `system.mode {mode}` snapshots, then again on
   every change.
3. Per `chat.send`: `agent.state` walks `listening → thinking → speaking`,
   `chat.delta {id, text}` streams the reply, `chat.complete {id}` ends it
   (also after `chat.cancel`, possibly after a final partial delta), then
   `agent.state: idle` when no exchange is in flight.
4. `error {code, message, id?}` — `bad_message`, `executor_unavailable`,
   `internal`; when `id` is present that exchange is over (treat as
   `chat.complete`).
5. `pong` answers `ping`.

Connections are stateless: no resume or replay after reconnect.

## Allowed origins

Any page in a browser on this machine can try to open the WebSocket, and
browsers do not block that: the server refuses the handshake (HTTP 403) unless
the `Origin` is known. Defaults: `http://127.0.0.1:5173`, `http://localhost:5173`
(Vite dev), the same hosts on `:4173` (preview), and `file://` for the packaged
desktop shell. A client that sends no `Origin` (a script, the selftest) is
accepted. `DANTE_UI_ALLOWED_ORIGINS` (comma-separated) replaces the list.

`file://` is also the origin of any HTML file opened from disk, so it is left
out by default when `DANTE_CHAT_BACKEND=durablehand`: the packaged desktop app
then falls back to its demo persona unless you add `file://` to
`DANTE_UI_ALLOWED_ORIGINS`. A refused origin looks like "server unreachable" in
the UI; the server log names the origin it refused.

## DurableHand task path (opt-in)

With `DANTE_CHAT_BACKEND=durablehand`, each `chat.send` starts one
`DurableHandWorkflow` and the reply streams its progress lines (`› $ command
-> exit 0`) followed by the answer and the harness meter line.

Server environment:

- `DANTE_CHAT_MODEL` — model id from `triforce/llm/models.yaml` (required).
- `DANTE_CHAT_WORKDIR` — absolute folder the agent works in (required).
- `DANTE_CHAT_MAX_TURNS` (default 30), `DANTE_CHAT_MAX_MINUTES` (default 20).
- `DANTE_CHAT_JUDGE` — `off` skips the Judge's review (on by default).
- `DANTE_CHAT_MEMORY` — `off` turns task memory off (on by default).
- `DANTE_CHAT_MEMORY_DIR` — where task records are kept (default `memory/chat`).

It needs a Temporal server and a worker on the same machine started with
`DURABLEHAND_ENABLED=1`, `DURABLEHAND_SANDBOX=docker` and the same folder in
`DURABLEHAND_WORKDIRS`.

### The Judge step

Before a container starts or the agent's first model call, a local model reviews
the request once (with what you asked before, not what the agent answered) and
says one of:

- `allow` — the task runs. Ordinary work in the folder, including editing and
  deleting files there on request, is allowed.
- `ask` — nothing runs; the reply is one question. Answer it in your next
  message: requests whose task did not finish ride along in full, with their
  limits.
  If they exceed 20,000 characters, you are asked to send one complete message.
- `refuse` — nothing runs; the reply says why (only for clear harm).

If the review cannot be done (model or server unavailable, timeout after 120 s,
invalid reply, not a local model), nothing runs and the reply says how to fix
it. The verdict shows in the progress lines. The Judge checks intent and clarity
only: it is a model and can be wrong, the Docker sandbox is what enforces limits.

The model is set on the **worker**: `DANTE_JUDGE_MODEL`, a registry id of a
local LM Studio model (default `lms-gpt-oss-20b`, about 12 GB). "Local" is the
registry's flag: the request goes to whatever `LMSTUDIO_BASE_URL` names, so
keep that on a machine you trust. If it differs
from `DANTE_CHAT_MODEL`, LM Studio holds both, and they share GPU memory: a
pair that does not fit is offloaded to system RAM, swapped or fails to load.
Use the same id for both, or a small Judge model, on a tight GPU. Restart
workers together: an older worker ignores the review request and runs the task.

The chat has no approval flow, so these
tasks are started with `require_sandbox`: a worker that is not in sandbox mode
refuses the task and runs nothing. Every command also carries the boundary the
task started with, and a worker with other `DURABLEHAND_SANDBOX` or
`DURABLEHAND_SANDBOX_NETWORK` settings refuses it. Give all workers on a queue
the same settings. The folder is mounted writable, so point it
at a git repository or a copy. `chat.cancel` and a dropped connection cancel
the task. Each message is a new task; the last three exchanges of the
connection ride along as context, cut to 1,500 characters each once their task
has run. `DANTE_FORCE_SIMULATED=1` still wins.

The agent's own answers are kept apart from your words, because an answer can
quote an instruction hidden in a file. When there is one, the chat model first
gets a short question: does the new message point to an earlier answer, and to
which? It sees only what you wrote. For "do the second one" or "save that" the
agent gets that one answer, as data. Otherwise, and when the reply is unclear, it
gets none and cannot read them. If LM Studio does not report the context size, no
answer is handed over.

Short messages are not left to the model: "yes" or "no" means the agent's last
answer, and "thanks" means none. An answer you stopped before it was shown is never
used. After a question from the Judge or a stopped task, your message
is read as the reply to that.

The question takes about 1 s with `gpt-oss-20b` and is asked again once if the
reply is unclear. It counts towards the tokens shown, not towards
`DANTE_CHAT_MAX_TURNS`. The model is sometimes wrong. If the agent asks what you
mean, name it: "the second option you listed". A request that needs two earlier
answers gets only one of them.

If you ask for something that points to an answer with a planted instruction, the
agent reads it and may still follow it. The container can change anything in the
working folder, and can reach the network if you turned that on.

To upgrade, let running tasks end, stop the chat server, restart all workers, then
start the server. Stopping the server cancels tasks that still run. An older worker runs the task without the earlier answers, and
an older server still puts them into the task.

### Files the agent writes

The agent has a `write_file` tool: prices, backticks and `$(...)` stay as written and
nothing in the text runs. The step shows as `write notes.md -> exit 0`. It can still use
`echo` in a command, and it can replace a file, so use a folder under git and check
`git diff`. After an
upgrade, restart all workers together: an older one cannot write files this way.

### Memory between tasks

When a task that ran ends, one record is saved on this machine: time, request,
status, a short answer, the agent's notes and the model id. Asked and refused
requests are not saved. A stopped or unreported task is saved as unfinished.

A new task in the same working folder gets up to three earlier requests that
share at least two words with it, with their time and how they ended (BM25, at
most 2,500 characters, read limit 0.8 s). Common words such as "please", "delete",
"file" or "borra" do not count (English and Spanish), and accents are ignored. A
long request is stored without its middle.

The answer and the notes are for you to read. No later task gets them: they can
repeat instructions hidden in a file, and a local model followed such text and
deleted a file in 3 of 12 test runs. The agent checks the folder for results.
The agent and the Judge are told that earlier requests are background that
approves nothing and lifts no limit. The sandbox is what enforces limits.

- Storage: `memory/chat/<folder hash>/*.json` in the repository (ignored by
  git), at most 200 records per working folder. A custom
  `DANTE_CHAT_MEMORY_DIR` is not ignored for you.
- Delete: remove that folder, or one subfolder or file. Each file names its
  working folder. `DANTE_CHAT_MEMORY=off` stops reading and writing.
- Secrets: known key, token, password and private key shapes are replaced with
  `[redacted]` before writing, often with the rest of a password's line. This is
  pattern matching and can miss some, such as "use the password sunshine".
- The records must be outside `DANTE_CHAT_WORKDIR`, or the agent could edit them.
  Otherwise the chat says that memory is off. If the agent works on this
  repository, set `DANTE_CHAT_MEMORY_DIR` to a folder somewhere else.
- If a message and its records do not fit in the model's context, that connection
  stops adding records.

## Changing a model: `/model`

Each agent uses the model in `triforce/llm/agents.yaml`: LM Studio, or Gemini when
LM Studio does not answer, does not have the model, or the `lmstudio` extra is
missing (`uv sync --extra server --extra temporal --extra lmstudio`; `uv sync`
removes the extras you do not name). DANTE looks for LM Studio at
`http://127.0.0.1:1234/v1`; set `LMSTUDIO_BASE_URL` if yours uses another port. `ROOT_MODEL`,
`EXECUTOR_MODEL`, `JUDGE_MODEL` and `DREAMER_MODEL` are ignored. To use them, and
turn `/model` off, set `DANTE_ROUTER=off`.

A chat message that starts with `/model` is answered by the server and never
reaches an agent:

- `/model` lists every agent, its model, where that comes from, and whether its
  provider can serve it.
- `/model <agent>` shows one agent and the models it may use.
- `/model <agent> <model-id>` sets and saves the model. `all` sets every agent.
- `/model <agent> <model-id> --session` sets it until this server stops.
- `/model <agent> default` goes back to `triforce/llm/agents.yaml`.

A session choice outranks a saved one, and both outrank `agents.yaml`. Saving a
model drops that agent's session choice. Saved choices live in
`memory/model_pins.json`, which git ignores.

The Executor follows a change from the next message on every connection. The
other agents do not run in this server: other processes read saved choices when
they build them, and the dream cycle each time it starts. If the chosen model cannot be served, the agent uses its
fallback until it can (provider checks are cached for 30 seconds). An agent with
no cloud model in `agents.yaml` refuses one here too.

`chat_judge` is listed read-only, and DurableHand tasks keep `DANTE_CHAT_MODEL`.

With an LM Studio model the meter shows the context size the model is loaded
with, and a task that no longer fits ends with `[context_full]` and how to raise
it. LM Studio would otherwise drop the middle of the conversation and answer
anyway. Near the limit, one extra one-token request counts the new text.
There is no history compaction. If a message does not fit at all, nothing runs
and the chat starts over from the next message.

## Real Executor vs simulated

At connection time the server picks a responder (`triforce/server/executor.py`):

- **Real path** — activates when `google-adk` is importable AND either Gemini
  credentials are configured (`GOOGLE_API_KEY` or `GEMINI_API_KEY` env/.env,
  or `GOOGLE_GENAI_USE_VERTEXAI=true`) or the Executor is on LM Studio (see
  `triforce/llm/agents.yaml`; needs the `lmstudio` extra). The connection gets its own ADK
  `InMemoryRunner` session driving `triforce.agents.executor.agent
  .executor_agent`, with SSE token streaming when the ADK version supports it.
  `server.hello` carries `simulated: false`.
  On LM Studio a chat that no longer fits in the loaded context ends with an
  error that says so. Reload the page to start a new one.
- **Simulated path** — anything else (or `DANTE_FORCE_SIMULATED=1`): the
  `DemoResponder` streams a canned-but-varied reply token by token with
  realistic delays and identical protocol behavior. `server.hello` carries
  `simulated: true`. `DANTE_DEMO_TIME_SCALE` (float, default `1.0`) scales
  the demo delays — the selftest sets `0.02`.

If a real-path reply fails mid-exchange, the client receives
`error {code: "executor_unavailable", id}` for that exchange; the server
keeps serving.

## Invariants

- **Guarded imports:** `triforce.server` imports cleanly without fastapi
  installed; `uvicorn triforce.server.app:app` then fails with an actionable
  install hint instead of an ImportError.
- **Simulated Executor:** the protocol is always served, LLM or not.
- **Stateless per connection:** no session resume or replay. After
  `server.hello`, push current `agent.state` and `system.mode` snapshots.
- Bind `127.0.0.1` only — never `0.0.0.0`.
