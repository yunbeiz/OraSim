# LIBERO-MAX, LIBERO-PRO and LIBERO-Plus

The three benchmarks perturb LIBERO's scenes, so they need their own simulator versions. Each run starts one policy server per
GPU (`python -m ora_ft.serve`, in this repository's environment) and several simulator processes per GPU in the benchmark's
environment. The simulators talk to the server over a local socket with `ora_ft/client.py`, which needs only NumPy.

## Environment

Set up [LIBERO-MAX](https://github.com/liberomax/LIBERO-MAX) as its README says (its environment has MuJoCo 3.2.6 and
robosuite 1.4.1), with checkouts of [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO),
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Then:

```bash
export LIBERO_MAX_REPO=/path/to/LIBERO-MAX MAX_PYTHON=/path/to/libero-max-env/bin/python
export PLUS_ROOT=/path/to/LIBERO-plus PLUS_CONFIG=/path/to/libero-plus-config    # LIBERO_CONFIG_PATH of each checkout
export PRO_ROOT=/path/to/LIBERO-PRO   PRO_CONFIG=/path/to/libero-pro-config
export LIBERO_ROOT=/path/to/LIBERO
export SERVE="--samples 8 --temperature 1.0 --adaptive 0 --execute 1 --ensemble 0"   # the inference of the reported numbers
```

## Runs

```bash
CK=OraSim/ora_libero
# LIBERO-MAX Lite: the 800 cases of the model comparison, each run without and with the mid-task change
MANIFEST=$LIBERO_MAX_REPO/benchmark/max8000/libero_max_pro_model_comparison_800.json bash benchmarks/libero_max/run.sh $CK runs/max_lite
python benchmarks/libero_max/summary.py runs/max_lite
# the full LIBERO-MAX (8,000 cases); ONLY=<file of case ids> splits it over machines
bash benchmarks/libero_max/run.sh $CK runs/max8000
# LIBERO-PRO: object, swap, language and task perturbations of the four suites, 10 initial states per task (1,600 episodes)
S=$(for s in libero_spatial libero_object libero_goal libero_10; do for p in object swap lan task; do printf "%s_%s," $s $p; done; done)
bash benchmarks/libero_plus/run.sh pro $CK runs/pro --suites ${S%,} --inits 10
# LIBERO-Plus (10,030 episodes)
bash benchmarks/libero_plus/run.sh plus $CK runs/plus
python benchmarks/libero_plus/summary.py runs/plus
```

`GPUS="0 1 2 3"` picks the GPUs and `WORKERS` the simulators per GPU (10 by default).
Starting a run again continues it: finished cases are skipped. LIBERO-PRO's pinned initial states have no files for the `env`
perturbation, so it is left out.

## Results of `OraSim/ora_libero`

| Benchmark | Result |
| --- | --- |
| LIBERO-MAX Lite (800 cases) | Base 60.4, Dynamic 46.9 |
| LIBERO-PRO (1,600) | running |
| LIBERO-Plus (10,030) | running |
| LIBERO-MAX (8,000 cases) | running |

LIBERO-MAX Lite per event (Base / Dynamic, 100 cases each): illumination switch 64 / 65, visual theme switch 60 / 60, camera
shift 60 / 58, obstacle insertion 58 / 56, distractor burst 51 / 45, sensor noise onset 65 / 48, receptacle relocation 63 / 30,
target relocation 62 / 13. In 106 cases the change was not triggered before the episode ended.
