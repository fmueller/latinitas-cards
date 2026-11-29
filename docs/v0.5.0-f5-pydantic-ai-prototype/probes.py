"""Post-run review probes (offline, capture only): native wrapper, model-name drift and the CP-3 alternative.

Usage: python -I -B probes.py <repo/src> <dir containing proto.py>
"""

import json
import sys
from typing import Any

src, proto_dir = sys.argv[1], sys.argv[2]
sys.argv = ["proto", src, "/tmp/t262-analysis-unused", "/nonexistent"]
sys.path.insert(0, proto_dir)
import proto  # noqa: E402

from latinitas_cards import providers  # noqa: E402


def body(build: Any, ep: Any) -> Any:
    return json.loads(build(ep, proto.task(), "proposal/3", 2048))


def without(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return {k: without(v, key) for k, v in value.items() if k != key}
    if isinstance(value, list):
        return [without(item, key) for item in value]
    return value


old, new = body(proto.ORIGINAL_REQUEST, proto.NATIVE), body(proto.pai_body, proto.NATIVE)
old_format, new_format = old["response_format"], new["response_format"]
print(
    "native wrapper equal except schema:",
    without(old_format, "json_schema") == without(new_format, "json_schema"),
    without(old_format["json_schema"], "schema") == without(new_format["json_schema"], "schema"),
)
for name in ("o1-mini", "ft:gpt-4o-mini:org::x", "gpt-5.5", "o3"):
    prompted = proto.OPENAI.model_copy(update={"model": name})
    for ep in (prompted, prompted.model_copy(update={"provider": "openai-json-schema"})):
        a, b = body(proto.ORIGINAL_REQUEST, ep), body(proto.pai_body, ep)
        differs = "equal" if a == b else sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        print(name, ep.provider, differs, [m["role"] for m in b["messages"]])
original = proto.ModelAnswer.model_json_schema
proto.ModelAnswer.model_json_schema = classmethod(lambda cls, *a, **k: providers._strict_schema(original()))  # type: ignore[method-assign,assignment]
alternative = body(proto.pai_body, proto.NATIVE)["response_format"]["json_schema"]["schema"]
proto.ModelAnswer.model_json_schema = original  # type: ignore[method-assign]
today = old["response_format"]["json_schema"]["schema"]
print(
    "CP-3 alternative equal:",
    alternative == today,
    "equal without today's titles:",
    without(today, "title") == alternative,
)
print("network events:", proto.NET)
