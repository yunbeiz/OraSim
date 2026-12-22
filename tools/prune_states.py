"""Keep disk use bounded during a run: only the newest checkpoint keeps its optimizer state (the part needed to continue).

    python tools/prune_states.py <run> [<run> ...]      (loops; leave it running next to the training)
"""

import os
import shutil
import sys
import time
from pathlib import Path

while True:
    for run in sys.argv[1:]:
        folder = Path(os.environ["ORA_ROOT"]) / "runs" / run / "checkpoints"
        last = (folder / "last").resolve() if (folder / "last").exists() else None
        for c in folder.glob("[0-9]*"):
            # `last` moves only after a checkpoint is complete, so every older one has served its purpose
            if last is not None and int(c.name) < int(last.name) and (c / "training_state").exists():
                shutil.rmtree(c / "training_state")
                print(time.strftime("%m-%d %H:%M"), "pruned", c, flush=True)
    time.sleep(300)
