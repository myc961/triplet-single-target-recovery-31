import json
import subprocess
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
method="TabR"
folds=sorted(p.parent.name for p in (here/"fits"/method).glob("*/receipt.json")
             if json.loads(p.read_text(encoding="utf8"))["stop_reason"]=="maximum_epochs")
ready=len(list((here/"fits"/method).glob("*/receipt.json")))
assert 3<=len(folds)<=5 and ready<=7
for fold in folds[:3]:
    print("Independent continuation",fold,flush=True)
    result=subprocess.run([sys.executable,"-B",str(here/"run_tabular.py"),method,
                           "--device","cuda","--fold",fold,"--extend"],cwd=here)
    if result.returncode:raise SystemExit(result.returncode)
