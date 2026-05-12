import json
from pathlib import Path


def save_json(obj, path: str | Path):
    Path(path).write_text(json.dumps(obj, indent=2))


def load_json(path: str | Path):
    return json.loads(Path(path).read_text())
