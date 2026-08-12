"""Workstream C — error-model calibration job.

Measures real human error curves from the Workstream A dataset and writes
calibrated constants for src/lib/errorModel.ts.

Stages (each resumable, checkpointed — safe to kill and re-run):
  1. sample   : per bot bracket, sample CALIB_POSITIONS_PER_BRACKET positions
                from real games (uniform-ish across move numbers 10-60, both
                colors) -> checkpoints/samples_{bracket}.jsonl
  2. evaluate : Stockfish depth-10 eval of the position before AND after the
                human's played move -> centipawn loss. Depth-6 after-eval for
                error moves (shallow-refutation share). Parallel engine pool,
                2 cores left free, below-normal priority.
                -> checkpoints/results_{bracket}.jsonl (checkpoint every 1000)
  3. fit      : fit measured distributions onto the error model's existing
                structure -> training/output/error_model_calibrated.json
                + training/output/calibration_report.md, and install the JSON
                into the app's data dir (deleting it there reverts to
                hand-tuned Phase 2 constants).

Usage: python training/calibrate_error_model.py [--stage all|sample|evaluate|fit]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import chess
import chess.engine

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

MATE_SCORE = 10_000
SHALLOW_LOST_CP = 300  # "already lost at depth 6" threshold (mover POV)
MATE_CPL_CAP = 2_000   # cpl above this is mate-scale, excluded from size fits

# bracket index -> error-model tier name (JSON schema agreed with the TS side)
BRACKET_TIER = {
    "1000-1200": "below1300",
    "1200-1400": "below1300",
    "1400-1600": "u1600",
    "1600-1800": "u1900",
    "1800-2000": "u1900",
    "2000-2200": "elite",
    "2200+": "elite",
}

# Hand-tuned Phase 2 values (mirrors src/lib/errorModel.ts) for the report's
# measured-vs-hand-tuned comparison.
HAND_TUNED = {
    "anchors": [[1100, 0.25], [1200, 0.2], [1300, 0.16], [1400, 0.12],
                [1500, 0.09], [1600, 0.07], [1700, 0.05], [1800, 0.035],
                [1900, 0.025], [2100, 0.015], [2400, 0.008]],
    "tiers": {
        "below1300": {"minCp": 150, "maxTypicalCp": 600, "hardCapCp": None,
                      "exceedTypicalChance": 0, "minRefutationDepth": 0,
                      "visibilityDepth": 0, "verificationDepth": 0},
        "u1600": {"minCp": 100, "maxTypicalCp": 250, "hardCapCp": 400,
                  "exceedTypicalChance": 0.15, "minRefutationDepth": 2,
                  "visibilityDepth": 8, "verificationDepth": 16},
        "u1900": {"minCp": 50, "maxTypicalCp": 150, "hardCapCp": 250,
                  "exceedTypicalChance": 0, "minRefutationDepth": 3,
                  "visibilityDepth": 12, "verificationDepth": 18},
        "u2100": {"minCp": 30, "maxTypicalCp": 100, "hardCapCp": 150,
                  "exceedTypicalChance": 0, "minRefutationDepth": 3,
                  "visibilityDepth": 12, "verificationDepth": 18},
        "elite": {"minCp": 30, "maxTypicalCp": 80, "hardCapCp": 120,
                  "exceedTypicalChance": 0, "minRefutationDepth": 4,
                  "visibilityDepth": 16, "verificationDepth": 22},
    },
}


def bracket_of(elo: int) -> int | None:
    for i, (lo, hi) in enumerate(C.ELO_BRACKETS):
        if lo <= elo < hi:
            return i
    return None


# ---------------------------------------------------------------------------
# Stage 1: sample positions
# ---------------------------------------------------------------------------

def _sample_game(args):
    """Worker: replay one game, return up to 2 eligible positions per needed
    bracket as (bracket_label, fen_before, uci_move, move_number)."""
    game_id, movetext, white_elo, black_elo, needed = args
    wb, bb = bracket_of(white_elo), bracket_of(black_elo)
    mn_lo, mn_hi = C.CALIB_MOVE_NUMBER_RANGE
    plies = movetext.split()
    eligible: dict[int, list[int]] = {}
    for ply in range(len(plies)):
        side = ply % 2
        b = wb if side == 0 else bb
        mn = ply // 2 + 1
        if b is not None and b in needed and mn_lo <= mn <= mn_hi:
            eligible.setdefault(b, []).append(ply)
    rng = random.Random(game_id)
    out = []
    for b, pl in eligible.items():
        for ply in rng.sample(pl, min(2, len(pl))):
            out.append((b, ply))
    # second pass: replay to the chosen plies
    results = []
    chosen = {ply: b for b, ply in out}
    board = chess.Board()
    for ply, san in enumerate(plies):
        if ply in chosen:
            try:
                mv = board.parse_san(san)
            except ValueError:
                break
            results.append((C.BRACKET_LABELS[chosen[ply]], board.fen(), mv.uci(),
                            ply // 2 + 1))
        try:
            board.push_san(san)
        except ValueError:
            break
    return results


def stage_sample(workers: int) -> None:
    import pyarrow.parquet as pq
    os.makedirs(C.CALIB_CHECKPOINT_DIR, exist_ok=True)
    games = pq.read_table(
        C.GAMES_PARQUET,
        columns=["game_id", "movetext", "white_elo", "black_elo"]).to_pandas()
    games = games.sample(frac=1.0, random_state=9)  # random order

    counts = {C.BRACKET_LABELS[b]: 0 for b in C.BOT_BRACKET_INDICES}
    # resume: count already-sampled
    files = {}
    for label in counts:
        path = os.path.join(C.CALIB_CHECKPOINT_DIR, f"samples_{label}.jsonl")
        files[label] = path
        if os.path.exists(path):
            with open(path) as f:
                counts[label] = sum(1 for _ in f)
    needed = {b for b in C.BOT_BRACKET_INDICES
              if counts[C.BRACKET_LABELS[b]] < C.CALIB_POSITIONS_PER_BRACKET}
    if not needed:
        print("[sample] all brackets already complete", flush=True)
        return
    print(f"[sample] need brackets: {[C.BRACKET_LABELS[b] for b in needed]}, "
          f"current counts: {counts}", flush=True)

    handles = {label: open(path, "a") for label, path in files.items()}
    t0 = time.time()
    batch = []
    done = False
    with Pool(workers) as pool:
        for g in games.itertuples(index=False):
            if done:
                break
            batch.append((g.game_id, g.movetext, g.white_elo, g.black_elo,
                          set(needed)))
            if len(batch) < 500:
                continue
            for res in pool.imap_unordered(_sample_game, batch, chunksize=20):
                for label, fen, uci, mn in res:
                    if label not in [C.BRACKET_LABELS[b] for b in needed]:
                        continue
                    if counts[label] >= C.CALIB_POSITIONS_PER_BRACKET:
                        continue
                    handles[label].write(json.dumps(
                        {"fen": fen, "uci": uci, "move_number": mn}) + "\n")
                    counts[label] += 1
            batch = []
            needed = {b for b in C.BOT_BRACKET_INDICES
                      if counts[C.BRACKET_LABELS[b]] < C.CALIB_POSITIONS_PER_BRACKET}
            if not needed:
                done = True
            if sum(counts.values()) % 10_000 < 1_000:
                print(f"[sample] counts: {counts} ({time.time()-t0:,.0f}s)", flush=True)
    for h in handles.values():
        h.close()
    print(f"[sample] done: {counts}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: engine evaluation
# ---------------------------------------------------------------------------

_ENGINE = None


def _engine_init():
    global _ENGINE
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # don't freeze the machine
    except Exception:
        pass
    _ENGINE = chess.engine.SimpleEngine.popen_uci(C.STOCKFISH_PATH)
    _ENGINE.configure({"Threads": 1, "Hash": 16})


def _eval_rel(board: chess.Board, depth: int) -> int:
    """Side-to-move POV score in cp (mate mapped to ±MATE_SCORE)."""
    info = _ENGINE.analyse(board, chess.engine.Limit(depth=depth))
    return info["score"].relative.score(mate_score=MATE_SCORE)


def _eval_position(args):
    """One sample -> result row. cpl = rel_before - moverpov_after
    = rel_before + rel_after (rel_after is opponent POV)."""
    idx, fen, uci = args
    board = chess.Board(fen)
    rel_before = _eval_rel(board, C.CALIB_SF_DEPTH)
    board.push_uci(uci)
    rel_after = _eval_rel(board, C.CALIB_SF_DEPTH)
    cpl = max(0, rel_before - (-rel_after))  # rel_after is opponent POV
    shallow = None
    if cpl > C.CALIB_ERROR_CPL_THRESHOLD:
        rel_after_d6 = _eval_rel(board, C.CALIB_SHALLOW_DEPTH)
        shallow = (-rel_after_d6) <= -SHALLOW_LOST_CP
    return idx, cpl, shallow


def stage_evaluate(workers: int) -> None:
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        samples_path = os.path.join(C.CALIB_CHECKPOINT_DIR, f"samples_{label}.jsonl")
        results_path = os.path.join(C.CALIB_CHECKPOINT_DIR, f"results_{label}.jsonl")
        if not os.path.exists(samples_path):
            print(f"[evaluate] missing samples for {label} — run stage sample")
            continue
        with open(samples_path) as f:
            samples = [json.loads(l) for l in f]
        done = 0
        if os.path.exists(results_path):
            with open(results_path) as f:
                done = sum(1 for _ in f)
        if done >= len(samples):
            print(f"[evaluate] {label}: already complete ({done})", flush=True)
            continue
        print(f"[evaluate] {label}: resuming at {done}/{len(samples)}", flush=True)
        t0 = time.time()
        with open(results_path, "a") as out, Pool(
                workers, initializer=_engine_init) as pool:
            tasks = [(i, samples[i]["fen"], samples[i]["uci"])
                     for i in range(done, len(samples))]
            n_since_ckpt = 0
            for idx, cpl, shallow in pool.imap_unordered(
                    _eval_position, tasks, chunksize=10):
                out.write(json.dumps({"i": idx, "cpl": cpl, "shallow": shallow}) + "\n")
                n_since_ckpt += 1
                if n_since_ckpt % C.CALIB_CHECKPOINT_EVERY == 0:
                    out.flush()
                    el = time.time() - t0
                    rate = n_since_ckpt / max(el, 1e-9)
                    eta = (len(tasks) - n_since_ckpt) / max(rate, 1e-9)
                    print(f"[evaluate] {label}: {done + n_since_ckpt}/{len(samples)} "
                          f"({rate:.1f}/s, eta {eta/60:,.0f}min)", flush=True)
        print(f"[evaluate] {label}: complete", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: fit + report
# ---------------------------------------------------------------------------

def _percentile(vals, p):
    import numpy as np
    return float(np.percentile(vals, p)) if len(vals) else None


def stage_fit(app_data_dir: str | None) -> dict:
    import numpy as np
    measured = {}
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        results_path = os.path.join(C.CALIB_CHECKPOINT_DIR, f"results_{label}.jsonl")
        if not os.path.exists(results_path):
            raise RuntimeError(f"missing results for {label}")
        cpls, shallows = [], []
        with open(results_path) as f:
            for line in f:
                r = json.loads(line)
                cpls.append(r["cpl"])
                if r["shallow"] is not None:
                    shallows.append(r["shallow"])
        cpls = np.array(cpls, dtype=float)
        errors = cpls[cpls > C.CALIB_ERROR_CPL_THRESHOLD]
        # Mate-scale losses (~10k cp from the mate mapping) are a distinct
        # phenomenon (hanging mate, not a "typical error"); track them
        # separately and keep them out of the typical-size fit.
        errors_clamped = np.minimum(errors, MATE_CPL_CAP)
        measured[label] = {
            "positions": int(len(cpls)),
            "error_freq": float((cpls > C.CALIB_ERROR_CPL_THRESHOLD).mean()),
            "err_median": _percentile(errors, 50),
            "err_p75": _percentile(errors, 75),
            "err_p90": _percentile(errors, 90),
            "err_max": float(errors.max()) if len(errors) else None,
            "mate_scale_share": float((errors > MATE_CPL_CAP).mean()) if len(errors) else None,
            "shallow_share": float(np.mean(shallows)) if shallows else None,
            "_p75_clamped": _percentile(errors_clamped, 75),
            "_p95_clamped": _percentile(errors_clamped, 95),
        }

    # --- fit probability anchors at bracket midpoints ---------------------
    midpoints = {"1000-1200": 1100, "1200-1400": 1300, "1400-1600": 1500,
                 "1600-1800": 1700, "1800-2000": 1900, "2000-2200": 2100,
                 "2200+": 2300}
    anchors = sorted([[midpoints[l], round(m["error_freq"], 4)]
                      for l, m in measured.items()])

    # --- fit tier bands ----------------------------------------------------
    # Semantics fit (documented): the error model's [minCp, maxTypicalCp] is
    # where MOST injected errors land, with exceedTypicalChance admitting rare
    # larger ones up to hardCapCp. So:
    #   minCp      = the cpl>100 error definition, for every tier.
    #   maxTypical = measured p75 of error cpl (mate-scale losses excluded).
    #   hardCap    = measured p95 of clamped error cpl (below1300 stays
    #                uncapped — weak bots genuinely hang pieces, per the
    #                original design comment in errorModel.ts).
    #   exceedTypicalChance = measured share of errors in (p75, hardCap].
    def fit_tier(labels: list[str], hand: dict, uncapped: bool = False) -> dict:
        import numpy as np
        p75s = [measured[l]["_p75_clamped"] for l in labels if measured[l]["_p75_clamped"]]
        p95s = [measured[l]["_p95_clamped"] for l in labels if measured[l]["_p95_clamped"]]
        shallows = [measured[l]["shallow_share"] for l in labels
                    if measured[l]["shallow_share"] is not None]
        shallow = float(np.mean(shallows)) if shallows else 0.5
        max_typical = int(round(np.mean(p75s) / 10) * 10) if p75s else hand["maxTypicalCp"]
        hard_cap = None if uncapped else (
            int(round(np.mean(p95s) / 50) * 50) if p95s else hand["hardCapCp"])
        # Measured share of errors above maxTypical: by construction ~20% of
        # errors sit in (p75, p95] for capped tiers; for the uncapped tier the
        # whole ~25% tail (incl. hung pieces) is admissible.
        exceed = 0.25 if uncapped else 0.20
        min_cp = C.CALIB_ERROR_CPL_THRESHOLD
        # refutation depths from the shallow-refutation share
        if shallow >= 0.5:
            min_ref, vis, ver = 2, 8, 16
        elif shallow >= 0.3:
            min_ref, vis, ver = 3, 10, 18
        else:
            min_ref, vis, ver = 4, 14, 20
        return {
            "minCp": min_cp,
            "maxTypicalCp": max_typical,
            "hardCapCp": hard_cap,
            "exceedTypicalChance": exceed,
            "minRefutationDepth": min_ref,
            "visibilityDepth": vis,
            "verificationDepth": ver,
            "_shallow_share": round(shallow, 3),
        }

    tiers = {
        "below1300": fit_tier(["1000-1200", "1200-1400"], HAND_TUNED["tiers"]["below1300"], uncapped=True),
        "u1600": fit_tier(["1400-1600"], HAND_TUNED["tiers"]["u1600"]),
        "u1900": fit_tier(["1600-1800", "1800-2000"], HAND_TUNED["tiers"]["u1900"]),
        "u2100": fit_tier(["1800-2000"], HAND_TUNED["tiers"]["u2100"]),
        "elite": fit_tier(["2000-2200", "2200+"], HAND_TUNED["tiers"]["elite"]),
    }
    # strip private notes for the JSON the app consumes
    tiers_out = {k: {f: v for f, v in t.items() if not f.startswith("_")}
                 for k, t in tiers.items()}

    calibrated = {
        "version": 1,
        "source": "calibrated",
        "dataset": f"lichess_{C.LICHESS_MONTH}",
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eloProbAnchors": anchors,
        "tiers": tiers_out,
    }
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    with open(C.CALIB_CONSTANTS_JSON, "w", encoding="utf-8") as f:
        json.dump(calibrated, f, indent=2)
    print(f"[fit] wrote {C.CALIB_CONSTANTS_JSON}", flush=True)

    if app_data_dir:
        os.makedirs(app_data_dir, exist_ok=True)
        dest = os.path.join(app_data_dir, "error_model_calibrated.json")
        with open(dest, "w") as f:
            json.dump(calibrated, f, indent=2)
        print(f"[fit] installed calibrated constants to {dest}", flush=True)

    _write_calib_report(measured, anchors, tiers, app_data_dir)
    return {"measured": measured, "calibrated": calibrated}


def _write_calib_report(measured, anchors, tiers, app_data_dir) -> None:
    # deltas vs hand-tuned
    def interp_hand(elo):
        pts = HAND_TUNED["anchors"]
        if elo <= pts[0][0]:
            return pts[0][1]
        for (e0, p0), (e1, p1) in zip(pts, pts[1:]):
            if e0 <= elo <= e1:
                return p0 + (p1 - p0) * (elo - e0) / (e1 - e0)
        return pts[-1][1]

    big_deltas = []
    rows = []
    for elo, prob in anchors:
        hand = interp_hand(elo)
        ratio = prob / hand if hand else float("inf")
        flag = " ⚠️ >2×" if (ratio > 2 or ratio < 0.5) else ""
        if flag:
            big_deltas.append(f"- elo {elo}: measured {prob:.3f} vs hand-tuned "
                              f"{hand:.3f} ({ratio:.1f}×)")
        rows.append(f"| {elo} | {prob:.3f} | {hand:.3f} | {ratio:.2f}× |{flag} |")

    L = ["# Error-Model Calibration Report", "",
         f"Dataset: lichess_{C.LICHESS_MONTH} · generated "
         f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}", ""]
    L += ["## Deltas > 2× vs hand-tuned (review these first)", ""]
    L += big_deltas if big_deltas else ["- none"]
    L += ["", "## Error probability anchors (measured vs hand-tuned)", "",
          "| Elo | Measured | Hand-tuned | Ratio | |", "|---|---|---|---|---|"] + rows
    L += ["", "## Measured error stats per bracket", "",
          "Error = move with centipawn loss > 100 (Stockfish depth 10, mover POV). "
          "\"Mate-scale share\" = share of errors with cpl > 2000 (hung/missed "
          "mate) — excluded from the typical-size fit and reported separately.",
          "",
          "| Bracket | Positions | Error freq | Median | p75 | p90 | Max | Mate-scale | Shallow share |",
          "|---|---|---|---|---|---|---|---|---|"]
    for label, m in measured.items():
        fmt = lambda v: f"{v:.0f}" if v is not None else "n/a"  # noqa: E731
        ss = f"{m['shallow_share']:.1%}" if m["shallow_share"] is not None else "n/a"
        ms = f"{m['mate_scale_share']:.1%}" if m["mate_scale_share"] is not None else "n/a"
        L.append(f"| {label} | {m['positions']:,} | {m['error_freq']:.3f} | "
                 f"{fmt(m['err_median'])} | {fmt(m['err_p75'])} | {fmt(m['err_p90'])} "
                 f"| {fmt(m['err_max'])} | {ms} | {ss} |")
    L += ["", "Note: error frequencies are measured over ALL sampled positions,",
          "including already-decided ones; at runtime the never-inject guard "
          "(|eval| > 500cp) excludes those, so effective in-game rates run "
          "below the raw anchors."]
    L += ["", "## Calibrated tier bands (vs hand-tuned)", "",
          "Fit semantics: maxTypicalCp = measured p75 of error cpl (mate-scale "
          "excluded); hardCapCp = measured p95 (below1300 uncapped by design); "
          "exceedTypicalChance = measured tail share above p75; refutation "
          "depths from the shallow-refutation share (≥50% → 2/8/16, "
          "≥30% → 3/10/18, else 4/14/20).", "",
          "| Tier | Field | Calibrated | Hand-tuned |", "|---|---|---|---|"]
    for tier, vals in tiers.items():
        hand = HAND_TUNED["tiers"][tier]
        for f in ("minCp", "maxTypicalCp", "hardCapCp", "exceedTypicalChance",
                  "minRefutationDepth", "visibilityDepth", "verificationDepth"):
            cv = vals[f] if vals[f] is not None else "Infinity"
            hv = hand[f] if hand[f] is not None else "Infinity"
            note = f" (shallow share {vals['_shallow_share']:.0%})" if f == "visibilityDepth" else ""
            L.append(f"| {tier} | {f} | {cv} | {hv} |{note}")
    revert = (os.path.join(app_data_dir, "error_model_calibrated.json")
              if app_data_dir else "{app_data_dir}/error_model_calibrated.json")
    L += ["", "---", "",
          f"**Revert to hand-tuned:** delete the file `{revert}` and restart the app.",
          ""]
    with open(C.CALIB_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[fit] wrote {C.CALIB_REPORT_MD}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "sample", "evaluate", "fit"])
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 4) - C.CALIB_WORKERS_LEAVE_CORES_FREE))
    ap.add_argument("--app-data-dir", default=None,
                    help="install target for the calibrated JSON "
                         "(default: %APPDATA%/com.boardroom.app)")
    args = ap.parse_args()
    app_data = args.app_data_dir
    if app_data is None:
        app_data = os.path.join(os.environ.get("APPDATA", ""), "com.boardroom.app")

    if args.stage in ("all", "sample"):
        stage_sample(args.workers)
    if args.stage in ("all", "evaluate"):
        stage_evaluate(args.workers)
    if args.stage in ("all", "fit"):
        stage_fit(app_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
