# Environment used for the v3 retrain (2026-08)

- OS: Windows 11 (Git Bash shell)
- Python: 3.13.5
- GPU: NVIDIA RTX 4080 (training only — all models run CPU-fine)
- CUDA: torch built for cu124; app runtime uses bundled CUDA 13 + cuDNN 9
  (only relevant to the Boardroom app, not to reproducing training)

## Python packages (training venv)

- torch==2.6.0+cu124
- onnx==1.22.0
- onnxruntime-gpu==1.28.0
- numpy==2.5.1
- pandas==3.0.5
- pyarrow==25.0.0
- zstandard==0.25.0
- python-chess==1.11.2 (package `chess`)
- matplotlib==3.11.1
- psutil==7.2.2

## Annotation engine

- Stockfish 18 (GPLv3), depth 10, Threads=1/Hash=16 per worker,
  all-but-2 cores, below-normal OS priority. Used ONLY as an annotation
  tool; no Stockfish binaries or source in this release.

## Seeds (everything not listed is deterministic or hash-split)

- dataset report sampling (thinks/openings): 20260802 / 7
- feature sample (build_features_v3): 20260802 (+1 trim)
- annotation sampling (annotate_evals): pandas random_state 21 (time), 31 (resign)
- error calibration sampling: random_state 9
- resign MEASURE sampling: random_state 77
- time-model dequantization jitter: 13; validation jitter: 99; absurd-rate: 7, 3
- flag simulation: 23 (+101 per replication); game sample random_state 5
- pace fit: 17
- train/val splits: deterministic game_id hash (no seed)
- premove/resign training: torch default RNG (Adam on full-batch permutation;
  not seed-pinned — noted for honesty; weights ship as artifacts)

## Exact commands (parse -> annotate -> train -> validate)

```bash
# dataset (downloads 2026-06 separately via curl -C -, then:)
python training/pipeline_v3.py                 # checkpointed parse, ~26 min
python training/report_v3.py                   # round-trip + charts + gate
python training/build_features_v3.py           # 35M-row feature sample
python training/build_features_annot_v3.py     # annotation-coverage features
python training/annotate_v3.py                 # 2M time + 300k resign evals
python training/calibrate_error_v3.py          # 315k error positions + fit
python training/extract_instant_v3.py          # instant rows (parse+features)
python training/extract_instant_v3.py --stage count
python training/extract_instant_v3.py --stage lowclock
python training/extract_instant_v3.py --stage midneg
python training/train_time_model_v3.py         # normal width (archived)
python training/train_time_model_v3.py --wide  # ADOPTED
python training/train_premove_model_v3.py      # raw v3
python training/calibrate_premove_v3.py        # calibration layer (ADOPTED)
python training/train_resign_model_v3.py       # measure + train (ADOPTED)
python training/validate_resign_v3.py          # head-to-head vs incumbent
python training/compare_error_v3.py            # drift report (ADOPTED)
python training/charts_v3.py                   # head-to-head charts
```

The scripts under `scripts/` are the exact files used (they expect the
Boardroom repo layout: `training/config.py`, `training/config_v3.py`, the
`training/data/v3/` dataset, and a Stockfish binary for annotation stages).
