#!/usr/bin/env python3
"""Warm CUDA Elo server — loads the 606k model once and keeps it on GPU.

Started by launch-boardroom.bat. Boardroom's Tauri backend POSTs JSON to
http://127.0.0.1:<port>/estimate

Endpoints:
  GET  /health   -> {"ok": true, "device": "cuda:0", ...}
  POST /estimate -> body: {"pgn": "...", "color": "both"}
  POST /shutdown -> stop server
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Prefer GPU hard.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch  # noqa: E402
from elo_estimator.inference import EloEstimator  # noqa: E402

PORT = int(os.environ.get("BOARDROOM_ELO_PORT", "18765"))
HOST = os.environ.get("BOARDROOM_ELO_HOST", "127.0.0.1")
CKPT = Path(os.environ.get(
    "BOARDROOM_ELO_CHECKPOINT",
    str(ROOT / "checkpoints" / "accepted_606k_best.pt"),
))
CAL = Path(os.environ.get(
    "BOARDROOM_ELO_CALIBRATOR",
    str(ROOT / "checkpoints" / "accepted_606k_calibrator.json"),
))

_ESTIMATOR: EloEstimator | None = None
_DEVICE = "cpu"


def resolve_device() -> str:
    forced = (os.environ.get("BOARDROOM_ELO_DEVICE") or os.environ.get("ELO_DEVICE") or "cuda").strip().lower()
    if forced in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested for Elo estimator but torch.cuda.is_available() is False. "
                "Use the boardroom training venv with a CUDA torch build."
            )
        # optional index: cuda:0
        idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
        # When CUDA_VISIBLE_DEVICES is set, local index is always 0
        return "cuda:0" if idx else "cuda:0"
    if forced == "cpu":
        return "cpu"
    if forced.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Device {forced} requested but CUDA is unavailable")
        return forced
    # auto
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_model() -> EloEstimator:
    global _ESTIMATOR, _DEVICE
    if _ESTIMATOR is not None:
        return _ESTIMATOR

    _DEVICE = resolve_device()
    if _DEVICE.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    cal = CAL if CAL.is_file() else None
    print(f"[elo_server] loading checkpoint on {_DEVICE} …", flush=True)
    _ESTIMATOR = EloEstimator.load(CKPT, device=_DEVICE, calibration_path=cal)

    # Warm-up: one dummy forward so first real request is fast
    try:
        dummy = (
            '[Event "warmup"]\n[TimeControl "180+0"]\n\n'
            "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0\n"
        )
        _ = _ESTIMATOR.estimate_from_pgn(dummy, color="white")
        if _DEVICE.startswith("cuda"):
            torch.cuda.synchronize()
        print("[elo_server] warm-up done", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[elo_server] warm-up skipped: {exc}", flush=True)

    print(f"[elo_server] ready on http://{HOST}:{PORT}  device={_DEVICE}", flush=True)
    return _ESTIMATOR


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # quieter
        sys.stderr.write("[elo_server] " + (fmt % args) + "\n")

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] in ("/health", "/"):
            info = {
                "ok": True,
                "device": _DEVICE,
                "cuda_available": torch.cuda.is_available(),
                "model_loaded": _ESTIMATOR is not None,
            }
            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
            self._json(200, info)
            return
        self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._json(400, {"ok": False, "error": "invalid JSON body"})
            return

        if path == "/shutdown":
            self._json(200, {"ok": True, "stopping": True})

            def _stop() -> None:
                self.server.shutdown()

            import threading

            threading.Thread(target=_stop, daemon=True).start()
            return

        if path != "/estimate":
            self._json(404, {"ok": False, "error": "not found"})
            return

        pgn = data.get("pgn") or data.get("pgn_text") or ""
        color = data.get("color") or "both"
        if not pgn.strip():
            self._json(400, {"ok": False, "error": "missing pgn"})
            return

        try:
            est = load_model()
            result = est.estimate_from_pgn(pgn, color=color)
            if _DEVICE.startswith("cuda"):
                torch.cuda.synchronize()
            self._json(
                200,
                {
                    "ok": True,
                    "result": result,
                    "device": _DEVICE,
                },
            )
        except Exception as exc:  # noqa: BLE001
            self._json(
                500,
                {
                    "ok": False,
                    "error": str(exc),
                    "trace": traceback.format_exc(),
                },
            )


def main() -> int:
    if not CKPT.is_file():
        print(f"[elo_server] checkpoint missing: {CKPT}", file=sys.stderr)
        return 2
    try:
        load_model()
    except Exception as exc:  # noqa: BLE001
        print(f"[elo_server] failed to load model: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    server = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
