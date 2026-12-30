"""Building an agent logs which model it got and reads the choices made with
/model, and a chat task saves its outcome. Tests must do none of that in the
checkout's own journal and memory."""

import tempfile
from pathlib import Path

import pytest

from triforce.config import Config

_TMP = tempfile.TemporaryDirectory(prefix="dante-tests-", ignore_cleanup_errors=True)
Config.JOURNAL_DIR = Path(_TMP.name) / "journal"
Config.MODEL_PINS_PATH = Path(_TMP.name) / "model_pins.json"


@pytest.fixture(autouse=True)
def _private_chat_memory(monkeypatch, tmp_path_factory):
    from triforce.server import chat_memory

    monkeypatch.delenv("DANTE_CHAT_MEMORY", raising=False)
    monkeypatch.delenv("DANTE_CHAT_MEMORY_DIR", raising=False)
    monkeypatch.setattr(chat_memory, "DEFAULT_DIR", tmp_path_factory.mktemp("chat-memory"))
    yield
    chat_memory.flush()
