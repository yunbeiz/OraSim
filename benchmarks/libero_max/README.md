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
# LIBERO-MAX Lite: the benchmark's 800-case split, each case run without and with the mid-task change
MANIFEST=$LIBERO_MAX_REPO/benchmark/lite/libero_max_lite.json bash benchmarks/libero_max/run.sh $CK runs/max_lite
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
| LIBERO-MAX (8,000 cases) | Base 69.0, Dynamic 52.9 |
| LIBERO-MAX Lite (800 cases, from the same run) | Base 68.6, Dynamic 52.6 |
| LIBERO-PRO (1,600) | 45.4 |
| LIBERO-Plus (10,030) | 79.6 |

LIBERO-MAX per event (Base / Dynamic, 1,000 cases each): illumination switch 72.5 / 71.7, visual theme switch 72.9 / 72.9,
camera shift 71.5 / 67.0, obstacle insertion 65.9 / 60.7, distractor burst 49.0 / 40.2, sensor noise onset 73.7 / 55.2,
receptacle relocation 75.1 / 33.7, target relocation 71.1 / 22.0. Of the 8,000 pairs, 3,985 succeed in both runs, 249 only
in Dynamic, 1,532 only in Base and 2,234 in neither. In 674 cases the change was not triggered before the episode ended.
Ora is 9th of 18 policies on the [leaderboard](https://liberomax.github.io/#leaderboard).

LIBERO-Plus per dimension: sensor noise 94.6, lighting 94.2, background 92.6, camera viewpoint 90.4, object layout 79.5,
instruction wording 79.2, robot initial state 33.6. LIBERO-PRO per perturbation (400 episodes each): instruction reworded
97.8, object appearance 78.2, new task in the same scene 4.5, object positions swapped 1.2.

An earlier version of this page gave Base 60.4 / Dynamic 46.9 as LIBERO-MAX Lite. That run used
`benchmark/max8000/libero_max_pro_model_comparison_800.json`, 800 cases built on LIBERO-PRO, not the Lite split.
