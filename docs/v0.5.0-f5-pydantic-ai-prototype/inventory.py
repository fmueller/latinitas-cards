"""List installed distributions absent from the base constraints, with license and RECORD size."""

import importlib.metadata as metadata
import sys
from pathlib import Path

base = {line.split("==")[0].lower() for line in Path(sys.argv[1]).read_text().splitlines() if "==" in line}
total = 0
for dist in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
    name = dist.metadata["Name"].lower().replace("_", "-")
    if name in base or name == "pip":
        continue
    license_text = dist.metadata.get("License-Expression") or ""
    if not license_text:
        classifiers = dist.metadata.get_all("Classifier") or []
        found = [c.split("::")[-1].strip() for c in classifiers if c.startswith("License ::")]
        license_text = "; ".join(found) or (dist.metadata.get("License") or "")[:40]
    size = sum(f.size or 0 for f in dist.files or [])
    total += size
    print(f"{name}\t{dist.version}\t{license_text}\t{size}")
print("TOTAL_BYTES", total, round(total / 1048576, 1), "MiB")
