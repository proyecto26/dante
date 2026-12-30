"""What a fresh install runs on: DANTE_ROUTER unset, off, and without the extra."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tests.integration import importorskip

FLASH, PRO = "gemini-3.5-flash", "gemini-3.1-pro-preview"
LOCAL = "openai/qwen/qwen3.8-27b"
#: The agent modules, and the model each is built with.
AGENTS = {"root": FLASH, "executor": FLASH, "judge_filter": FLASH, "judge_collaborator": PRO,
          "reflective": PRO, "dreamer": PRO}

# A new process, because the setting is read and the agents are built on import.
START = """
import asyncio, json, logging, sys, tempfile
from pathlib import Path
import dotenv
dotenv.load_dotenv = lambda *a, **k: False   # not the developer's .env
warnings = []
class Keep(logging.Handler):
    def emit(self, record): warnings.append(record.getMessage())
logging.getLogger("triforce").addHandler(Keep(logging.WARNING))
if "no-litellm" in sys.argv: sys.modules["litellm"] = None
from triforce.config import Config
tmp = Path(tempfile.mkdtemp())
Config.JOURNAL_DIR, Config.MODEL_PINS_PATH = tmp / "journal", tmp / "pins.json"
if "no-fallback" in sys.argv:
    from triforce.llm import router
    table = tmp / "agents.yaml"
    table.write_text("agents: {dreamer: {model: lms-qwen3.8-27b}}")
    router._ROUTER = router.Router(agents_path=table)
from triforce.root_agent import root_agent
from triforce.agents import dreamer_agent, executor_agent, judge_collaborator, judge_filter
from triforce.modes.reflective import reflective_session
from triforce.server.executor import build_responder
name = lambda agent: getattr(agent.model, "model", agent.model)
responder, simulated = build_responder()
reply = ""
if simulated:
    async def ask(): return "".join([part async for part in responder.stream("hi", asyncio.Event())])
    reply = asyncio.run(ask())
else:
    for _ in range(3): responder._resolve_model()   # as three messages do
print(json.dumps({"warnings": warnings, "simulated": simulated, "reply": reply, "models": {
    "root": name(root_agent), "executor": name(executor_agent),
    "judge_filter": name(judge_filter), "judge_collaborator": name(judge_collaborator),
    "reflective": name(reflective_session), "dreamer": name(dreamer_agent)}}))
"""


@pytest.fixture
def lm_studio():
    """Lists the model every agent uses."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            reply = json.dumps({"data": [{"id": LOCAL.removeprefix("openai/")}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()
    httpd.server_close()


def _run(*args, url="http://127.0.0.1:9/v1", **env):
    importorskip("google.adk")
    dropped = ("DANTE_", "GOOGLE_", "GEMINI_", "LMSTUDIO_")
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(dropped) and not k.endswith("_MODEL")}
    root = str(Path(__file__).parent.parent)
    return subprocess.run(
        [sys.executable, "-c", START, *args], capture_output=True, text=True, timeout=120,
        cwd=root, env={**base, "PYTHONPATH": root, "LMSTUDIO_BASE_URL": url,
                        "DANTE_DEMO_TIME_SCALE": "0", **env})


def _start(*args, **kw):
    done = _run(*args, **kw)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_unset_every_agent_uses_the_table(lm_studio):
    importorskip("litellm")
    started = _start(url=lm_studio)
    assert set(started["models"].values()) == {LOCAL} and not started["simulated"]


def test_off_every_agent_uses_its_variable(lm_studio):
    started = _start(url=lm_studio, DANTE_ROUTER="off", ROOT_MODEL="r", EXECUTOR_MODEL="e",
                     JUDGE_MODEL="j", DREAMER_MODEL="d")
    assert started["models"] == {"root": "r", "executor": "e", "judge_filter": "j",
                                 "judge_collaborator": "j", "reflective": "j", "dreamer": "d"}


@pytest.mark.parametrize("lm_studio_is_up", [True, False])
def test_without_litellm_every_agent_starts_on_its_fallback_and_says_so_once(
        lm_studio, lm_studio_is_up):
    url = lm_studio if lm_studio_is_up else "http://127.0.0.1:9/v1"
    started = _start("no-litellm", url=url, GOOGLE_API_KEY="x")
    assert started["models"] == AGENTS and not started["simulated"]
    told = [w for w in started["warnings"] if "uv sync --extra lmstudio" in w]
    assert sorted(w.split("agent ")[1].split()[0] for w in told) == sorted(AGENTS)


def test_without_litellm_an_agent_without_a_fallback_does_not_start(lm_studio):
    done = _run("no-litellm", "no-fallback", url=lm_studio, GOOGLE_API_KEY="x")
    assert done.returncode != 0
    assert "agent 'dreamer'" in done.stderr and "uv sync --extra lmstudio" in done.stderr


@pytest.mark.parametrize("env", [{}, {"GOOGLE_API_KEY": "your-api-key-here"}])
def test_without_lm_studio_or_credentials_the_chat_is_the_demo(env):
    """The second is what .env.example used to ship."""
    started = _start(**env)
    assert started["simulated"] and started["reply"] and started["models"] == AGENTS


def test_a_new_connection_does_not_stop_the_others(monkeypatch):
    """Building the Executor imports ADK and asks LM Studio, so not on the event loop."""
    import asyncio

    importorskip("httpx")
    client = importorskip("fastapi.testclient").TestClient
    from triforce.server import app as server
    from triforce.server.executor import DemoResponder

    def build():
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return DemoResponder(), True

    monkeypatch.setenv("DANTE_DEMO_TIME_SCALE", "0")
    monkeypatch.setattr(server, "build_responder", build)
    with client(server.create_app()) as c, c.websocket_connect("/ws") as ws:
        assert ws.receive_json()["simulated"] is True
        ws.send_json({"v": 1, "type": "chat.send", "id": "a", "text": "hi"})
        seen = []
        while not seen or seen[-1]["type"] != "chat.complete":
            seen.append(ws.receive_json())
    assert any(m["type"] == "chat.delta" and m["text"] for m in seen)
