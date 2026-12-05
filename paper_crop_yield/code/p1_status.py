"""Counts prediction files per arm/protocol/model for run_paper1.bat status."""
import sys, collections
from pathlib import Path
root = Path(sys.argv[1])
for d in [root / "08_rerun_outputs", root / "08_rerun_outputs_QUICK"]:
    if not d.exists(): continue
    files = list((d / "predictions").rglob("*.csv"))
    print(f"\n{d.name}: {len(files)} prediction files")
    c = collections.Counter((f.parent.parent.name, f.parent.name) for f in files)
    for (arm, proto), n in sorted(c.items()): print(f"  {arm:5s} / {proto:7s}: {n}")
    m = collections.Counter((f.parent.parent.name, f.stem.rsplit('_s', 1)[0]) for f in files)
    done = sorted({k[1] for k in m})
    print("  model_crop combinations:", len(done))
