"""Building an agent logs which model it got and reads the choices made with
/model. Tests must do neither in the checkout's own journal and memory."""

import tempfile
from pathlib import Path

from triforce.config import Config

_TMP = tempfile.TemporaryDirectory(prefix="dante-tests-", ignore_cleanup_errors=True)
Config.JOURNAL_DIR = Path(_TMP.name) / "journal"
Config.MODEL_PINS_PATH = Path(_TMP.name) / "model_pins.json"
