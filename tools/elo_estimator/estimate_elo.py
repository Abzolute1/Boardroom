#!/usr/bin/env python3
"""CLI: estimate Elo from a PGN using the accepted 606k checkpoint (CUDA by default).

Usage:
  python estimate_elo.py --pgn game.pgn --color white
  python estimate_elo.py --pgn-text "..." --color both --device cuda

Prints a single JSON object to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

# Quiet noisy prototype warnings from torch
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from elo_estimator.inference import EloEstimator  # noqa: E402


def pick_device(requested: str | None) -> str:
    env = (os.environ.get("BOARDROOM_ELO_DEVICE") or os.environ.get("ELO_DEVICE") or "").strip()
    req = (requested or env or "cuda").strip().lower()
    if req in ("auto",):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if req in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available in this Python/torch install")
        return "cuda:0"
    if req == "cpu":
        return "cpu"
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"{req} requested but CUDA is not available")
        return req
    return req


def main() -> int:
    parser = argparse.ArgumentParser(description="Boardroom Elo estimator (606k, CUDA)")
    parser.add_argument("--pgn", type=Path, help="Path to a PGN file")
    parser.add_argument("--pgn-text", type=str, help="Raw PGN string")
    parser.add_argument(
        "--color",
        choices=("white", "black", "both"),
        default="both",
        help="Which side(s) to estimate",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "accepted_606k_best.pt",
    )
    parser.add_argument(
        "--calibrator",
        type=Path,
        default=ROOT / "checkpoints" / "accepted_606k_calibrator.json",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="cuda (default) | cpu | auto | cuda:0",
    )
    args = parser.parse_args()

    if args.pgn:
        pgn_text = args.pgn.read_text(encoding="utf-8")
    elif args.pgn_text:
        pgn_text = args.pgn_text
    else:
        print(json.dumps({"ok": False, "error": "Provide --pgn or --pgn-text"}), file=sys.stderr)
        return 2

    if not args.checkpoint.is_file():
        print(
            json.dumps({"ok": False, "error": f"Checkpoint not found: {args.checkpoint}"}),
            file=sys.stderr,
        )
        return 2

    cal = args.calibrator if args.calibrator.is_file() else None

    try:
        device = pick_device(args.device)
        if device.startswith("cuda"):
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        estimator = EloEstimator.load(
            args.checkpoint,
            device=device,
            calibration_path=cal,
        )
        result = estimator.estimate_from_pgn(pgn_text, color=args.color)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        out = {
            "ok": True,
            "result": result,
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        }
        print(json.dumps(out))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
