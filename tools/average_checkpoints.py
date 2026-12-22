"""Average the weights of several checkpoints of one full fine-tuning run (a "model soup"), as a new checkpoint.

    python tools/average_checkpoints.py <out folder> <checkpoint>/pretrained_model ...

Everything but model.safetensors is copied from the first checkpoint. Weights are averaged in float32 and saved in their own dtype.
"""

import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

out, sources = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
shutil.copytree(sources[0], out, ignore=shutil.ignore_patterns("model.safetensors"), dirs_exist_ok=True)
files = [safe_open(str(s / "model.safetensors"), "pt") for s in sources]
merged = {}
for key in files[0].keys():
    tensors = [f.get_tensor(key) for f in files]
    merged[key] = (sum(t.float() for t in tensors) / len(tensors)).to(tensors[0].dtype) if tensors[0].is_floating_point() else tensors[0]
save_file(merged, str(out / "model.safetensors"), metadata={"format": "pt"})
print(f"averaged {len(sources)} checkpoints into {out}")
