"""Metrics go to `metrics.jsonl` in the run folder and to Weights & Biases.

Where W&B cannot be reached, set WANDB_MODE=offline (or disabled): the JSONL always holds every point, and
`tools/mirror_wandb.py` publishes it from another machine.
"""

import json
import os
import time
from pathlib import Path


class RunLogger:
    def __init__(self, run_dir: str | Path, name: str, config: dict, project: str | None = None, group: str | None = None,
                 tags: list[str] | None = None, job_type: str = "train", own: bool = False):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        id_file = self.dir / "wandb_id"
        if not id_file.exists():
            id_file.write_text(f"{name}-{int(time.time())}".replace("/", "_"))
        self.id, self.name = id_file.read_text().strip(), name
        meta = dict(id=self.id, name=name, project=project or os.environ.get("WANDB_PROJECT", "ORA-finetune"), group=group,
                    tags=tags or [], job_type=job_type, config=config)
        (self.dir / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
        self.file = open(self.dir / "metrics.jsonl", "a", buffering=1)
        self.run = None
        if os.environ.get("WANDB_MODE") != "disabled":
            import wandb

            try:
                # own: a process that logs several runs at once
                self.run = wandb.init(**meta, dir=str(self.dir), resume="allow", **({"reinit": "create_new"} if own else {}))
            except Exception as error:  # tracking must never stop a run
                print(f"W&B unavailable ({error}); logging to {self.dir}/metrics.jsonl only", flush=True)

    def log(self, metrics: dict, step: int | None = None) -> None:
        metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}
        self.file.write(json.dumps({"step": step, "time": time.time(), **metrics}) + "\n")
        if self.run is not None:
            self.run.log(metrics, step=step)

    def summary(self, values: dict) -> None:
        self.file.write(json.dumps({"summary": values, "time": time.time()}) + "\n")
        if self.run is not None:
            self.run.summary.update(values)

    def finish(self) -> None:
        self.file.close()
        if self.run is not None:
            self.run.finish()
