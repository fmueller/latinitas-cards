"""Compare two result.json files, ignoring timings, interpreter identities and paths."""

import json
import sys
from pathlib import Path
from typing import Any

VOLATILE = ("elapsed_s", "python", "openssl", "import_seconds", "home_state_root")


def strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [strip(item) for item in value]
    return value


first, second = (strip(json.loads(Path(p).read_text())) for p in sys.argv[1:3])
print("IDENTICAL" if first == second else "DIFFERENT")
for key in first:
    if first[key] != second.get(key):
        print("diff in", key)
