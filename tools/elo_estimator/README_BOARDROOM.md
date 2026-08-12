# Elo estimator integration (Boardroom)

Uses the **accepted 606k** neural checkpoint for post-game rating estimates.
**Default device is CUDA** (warm server keeps the model on the GPU).

## Layout

- `src/elo_estimator/` — Python package (from Neural/ml/elo_estimator)
- `checkpoints/accepted_606k_best.pt` — model weights
- `checkpoints/accepted_606k_calibrator.json` — isotonic calibrator
- `estimate_elo.py` — one-shot CLI (`--device cuda` by default)
- `elo_server.py` — warm CUDA HTTP server (started by `launch-boardroom.bat`)

## Launch (recommended)

Double-click either:

```
C:\Users\Alex\Desktop\Chess\launch-boardroom.bat
C:\Users\Alex\Desktop\Chess\boardroom\launch.bat
```

That script:

1. Ensures `training\.venv` + CUDA torch + sklearn/pyyaml/chess  
2. Starts warm CUDA `elo_server.py` on `127.0.0.1:18765` (model stays on the RTX GPU)  
3. Starts Boardroom (release `boardroom.exe` if present, else debug exe, else `npm run tauri dev`)

Measured warm estimate on RTX 4080: **~30 ms** after the server is up.
## Manual CUDA smoke test

```bat
set PYTHONPATH=tools\elo_estimator\src
set BOARDROOM_ELO_DEVICE=cuda
training\.venv\Scripts\python.exe tools\elo_estimator\estimate_elo.py --pgn-text "1. e4 e5 2. Nf3 1-0" --color both --device cuda
```

Warm server:

```bat
training\.venv\Scripts\python.exe tools\elo_estimator\elo_server.py
curl http://127.0.0.1:18765/health
```

## App flow

1. Finish a game in Boardroom  
2. Result card → **Analyze game**  
3. Stockfish move classification + accuracy (TS)  
4. 606k Elo estimate via warm CUDA server (CLI CUDA fallback if server is down)
