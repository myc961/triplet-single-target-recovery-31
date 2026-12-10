import json
import subprocess
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
paths=sorted((here/"fits/TabR").glob("*/receipt.json"))
assert 9<=len(paths)<=13
for p in paths:
    meta=json.loads(p.read_text(encoding="utf8"))
    if meta["stop_reason"]!="maximum_epochs" or meta.get("extended"):
        continue
    print("Independent continuation",p.parent.name,flush=True)
    ret=subprocess.run([sys.executable,"-B",str(here/"run_tabular.py"),"TabR","--device","cuda",
                        "--fold",p.parent.name,"--extend"],cwd=here)
    if ret.returncode:raise SystemExit(ret.returncode)