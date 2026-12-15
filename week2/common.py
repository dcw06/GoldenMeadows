from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
MODELS = ROOT / "models"
os.environ.setdefault("HF_HOME", str(MODELS / "cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(text: str):
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def model_spec(name):
    path = MODELS / "manifest.json"
    if not path.exists():
        raise RuntimeError("Models missing. Run python -m week2.prepare_models first.")
    return json.loads(path.read_text())[name]
