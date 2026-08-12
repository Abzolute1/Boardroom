"""Truth Pass §1.2/§1.3 — natural error-rate measurement (change nothing).

Measures the NATURAL error profile of every move-selection path in the
roster, on a shared stratified sample of the v3 error-calibration position
set (checkpoints/v3_error/samples_*.jsonl), with error injection ABSENT
(Maia bots have no injection path at all — see the truth-pass audit; the
Stockfish path is measured with injection disabled = plain best move):

  - Maia 2, conditionings 1100..1900 (every roster Maia rating), at sampling
    temperatures argmax(0), 0.5, 0.7, 1.0 — the app-faithful path: mirror
    when Black to move, 18x8x8 encoding, elo_self/elo_oppo categories,
    masked softmax over legal moves (select_move semantics of maia.rs).
    elo_oppo = the app's current user estimate (1360, clamped per
    maiaOpponentElo), documented.
  - Stockfish at Mira's and Goran's exact settings (UCI_LimitStrength=true,
    UCI_Elo 2100/2400, movetime 1000ms — limitsForElo).

Each selected move's after-eval is annotated at depth 10 (same convention as
the calibration job: rel_before + rel_after; before-evals computed once per
position). §1.3: a >=20k subsample is re-annotated at DEPTH 14 for the
human played move to audit depth-10 inflation of the measured-human targets.

Stages: positions | maia | sf | eval | depth14 | report  (default: all)
Everything is resumable JSONL; kill and re-run freely.

Usage: python training/measure_natural_errors.py [--stage ...] [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import config as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = "training/checkpoints/v3_truth"
OUT_MD = "training/output/truth_natural_errors.md"
POSITIONS_JSONL = f"{CKPT}/positions.jsonl"
SEL_MAIA_JSONL = f"{CKPT}/selections_maia.jsonl"
SEL_SF_JSONL = f"{CKPT}/selections_sf.jsonl"
EVALS_JSONL = f"{CKPT}/evals.jsonl"          # {key, rel}  key = "B|i" or "A|fen_after"
DEPTH14_JSONL = f"{CKPT}/depth14.jsonl"      # {i, cpl14}
STOCKFISH = "src-tauri/resources/engines/stockfish.exe"
MAIA_ONNX = os.path.join(os.environ.get("APPDATA", ""), "com.boardroom.app",
                         "models", "maia2.onnx")
ALL_MOVES_JSON = "src-tauri/resources/maia/all_moves.json"

SAMPLE_PER_BRACKET = 6_429        # 45,003 total
DEPTH14_TARGET = 20_000
MAIA_RATINGS = [1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]
TEMPS = [0.0, 0.5, 0.7, 1.0]
SF_SETTINGS = [(2100, 1000), (2400, 1000)]   # (UCI_Elo, movetime ms)
# Added for the §3 crown rule, which names the 1900 row explicitly: the
# Stockfish pipeline needs a measured natural rate there too (resume-safe —
# selection keys are (position, elo), so the 2100/2400 results are kept).
SF_SETTINGS_EXTRA = [(1900, 1000), (1320, 1000)]  # 1320 = UCI_Elo floor
USER_ESTIMATE = 1360   # app user_rating.json estimate, rounded (maiaOpponentElo)
ERROR_CPL = 100


def bracket_label_of_file(name: str) -> str:
    return name.replace("samples_", "").replace(".jsonl", "")


# ---------------------------------------------------------------------------
# Stage: positions
# ---------------------------------------------------------------------------

def stage_positions() -> None:
    if os.path.exists(POSITIONS_JSONL):
        n = sum(1 for _ in open(POSITIONS_JSONL, encoding="utf-8"))
        if n >= SAMPLE_PER_BRACKET * len(C.BOT_BRACKET_INDICES):
            print(f"[positions] complete already ({n:,})", flush=True)
            return
    rng = np.random.default_rng(20260803)
    rows = []
    for b in C.BOT_BRACKET_INDICES:
        label = C.BRACKET_LABELS[b]
        path = f"training/checkpoints/v3_error/samples_{label}.jsonl"
        with open(path, encoding="utf-8") as f:
            samples = [json.loads(l) for l in f]
        take = rng.choice(len(samples), min(SAMPLE_PER_BRACKET, len(samples)),
                          replace=False)
        for idx in sorted(take):
            s = samples[idx]
            rows.append({"i": len(rows), "src_idx": int(idx), "bracket": label,
                         "fen": s["fen"], "uci": s["uci"],
                         "move_number": s["move_number"]})
    os.makedirs(CKPT, exist_ok=True)
    with open(POSITIONS_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[positions] wrote {len(rows):,} stratified rows", flush=True)


# ---------------------------------------------------------------------------
# Maia inference (app-faithful port of maia.rs encoding/selection)
# ---------------------------------------------------------------------------

def _elo_category(elo: int) -> int:
    if elo < 1100:
        return 0
    if elo >= 2000:
        return 10
    return (elo - 1100) // 100 + 1


def _mirror_square(sq: str) -> str:
    return sq[0] + str(9 - int(sq[1]))


def mirror_move(uci: str) -> str:
    if len(uci) < 4:
        return uci
    return _mirror_square(uci[0:2]) + _mirror_square(uci[2:4]) + uci[4:]


def encode_board(board) -> np.ndarray:
    """18x8x8 channel-major, rank-major bottom-up (rank1=row0, fileA=col0)."""
    import chess
    t = np.zeros((18, 8, 8), dtype=np.float32)
    for sq, piece in board.piece_map().items():
        ch = (piece.piece_type - 1) + (0 if piece.color == chess.WHITE else 6)
        t[ch, chess.square_rank(sq), chess.square_file(sq)] = 1.0
    if board.turn == chess.WHITE:
        t[12, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.WHITE):
        t[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        t[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        t[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        t[16, :, :] = 1.0
    if board.ep_square is not None:
        t[17, chess.square_rank(board.ep_square),
          chess.square_file(board.ep_square)] = 1.0
    return t


def maia_self_check(sess, move_idx) -> None:
    """Startpos encoding + masked-softmax sanity (mirrors the Rust tests)."""
    import chess
    b = chess.Board()
    t = encode_board(b)
    assert t[0, 1, 4] == 1.0 and t[11, 7, 4] == 1.0 and t[12].sum() == 64
    assert t[13].sum() == 64 and t[16].sum() == 64 and t[17].sum() == 0
    out = sess.run(None, {"boards": t.reshape(1, 18, 8, 8),
                          "elo_self": np.array([5], dtype=np.int64),
                          "elo_oppo": np.array([5], dtype=np.int64)})
    logits = out[0][0]
    legal = [(m.uci(), move_idx[m.uci()]) for m in b.legal_moves if m.uci() in move_idx]
    best = max(legal, key=lambda p: logits[p[1]])
    print(f"[maia self-check] startpos argmax @1500: {best[0]} "
          f"(legal moves indexed: {len(legal)}/{b.legal_moves.count()})",
          flush=True)


def stage_maia() -> None:
    import chess
    os.environ["PATH"] = os.path.abspath("src-tauri/resources/cuda/bin") \
        + os.pathsep + os.environ.get("PATH", "")
    import onnxruntime as ort
    with open(ALL_MOVES_JSON, encoding="utf-8") as f:
        move_idx = json.load(f)
    sess = ort.InferenceSession(MAIA_ONNX,
                                providers=["CUDAExecutionProvider",
                                           "CPUExecutionProvider"])
    print(f"[maia] providers: {sess.get_providers()}", flush=True)
    maia_self_check(sess, move_idx)

    positions = [json.loads(l) for l in open(POSITIONS_JSONL, encoding="utf-8")]
    done_conds = set()
    if os.path.exists(SEL_MAIA_JSONL):
        with open(SEL_MAIA_JSONL, encoding="utf-8") as f:
            for line in f:
                done_conds.add(json.loads(line)["cond"])
    rng = np.random.default_rng(7)
    t0 = time.time()
    with open(SEL_MAIA_JSONL, "a", encoding="utf-8") as out:
        for cond in MAIA_RATINGS:
            if cond in done_conds:
                print(f"[maia] {cond}: done already", flush=True)
                continue
            # batch-encode all positions once per conditioning
            enc_boards, enc_positions = [], []
            for r in positions:
                board = chess.Board(r["fen"])
                if board.turn == chess.BLACK:
                    board = board.mirror()
                enc_boards.append(encode_board(board))
                enc_positions.append((r, board))
            cat_self, cat_oppo = _elo_category(cond), _elo_category(USER_ESTIMATE)
            logits_all = []
            B = 4096
            for s in range(0, len(enc_boards), B):
                batch = np.stack(enc_boards[s:s + B])
                out_logits = sess.run(
                    None, {"boards": batch,
                           "elo_self": np.full(len(batch), cat_self, dtype=np.int64),
                           "elo_oppo": np.full(len(batch), cat_oppo, dtype=np.int64)})
                logits_all.append(out_logits[0])
            logits_all = np.concatenate(logits_all)
            for (r, board), logits in zip(enc_positions, logits_all):
                legal = []
                for m in board.legal_moves:
                    u = m.uci()
                    idx = move_idx.get(u)
                    if idx is not None:
                        legal.append((u, idx))
                picks = {}
                for temp in TEMPS:
                    if temp <= 0.0:
                        pick = max(legal, key=lambda p: logits[p[1]])[0]
                    else:
                        mx = max(logits[idx] for _, idx in legal)
                        w = np.array([np.exp((logits[idx] - mx) / temp)
                                      for _, idx in legal])
                        w /= w.sum()
                        pick = legal[rng.choice(len(legal), p=w)][0]
                    # un-mirror if the original position had Black to move
                    if chess.Board(r["fen"]).turn == chess.BLACK:
                        pick = mirror_move(pick)
                    picks[temp] = pick
                out.write(json.dumps({"i": r["i"], "cond": cond,
                                      "picks": {str(t): picks[t] for t in TEMPS}}) + "\n")
            out.flush()
            print(f"[maia] {cond}: {len(positions):,} positions x {len(TEMPS)} temps "
                  f"({time.time()-t0:,.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stockfish natural selection (app settings, injection disabled)
# ---------------------------------------------------------------------------

_SF = None
_SF_ELO = None


def _sf_init():
    global _SF
    import chess.engine
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    _SF = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    _SF.configure({"Threads": 1, "Hash": 16})


def _sf_pick(args):
    import chess
    global _SF, _SF_ELO
    i, fen, elo, movetime = args
    if _SF_ELO != elo:
        _SF.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        _SF_ELO = elo
    board = chess.Board(fen)
    res = _SF.play(board, chess.engine.Limit(time=movetime / 1000.0))
    return i, elo, res.move.uci()


def stage_sf(workers: int) -> None:
    positions = [json.loads(l) for l in open(POSITIONS_JSONL, encoding="utf-8")]
    done = set()
    if os.path.exists(SEL_SF_JSONL):
        with open(SEL_SF_JSONL, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add((r["i"], r["elo"]))
    tasks = [(r["i"], r["fen"], elo, mt) for r in positions
             for elo, mt in SF_SETTINGS + SF_SETTINGS_EXTRA
             if (r["i"], elo) not in done]
    if not tasks:
        print("[sf] complete already", flush=True)
        return
    print(f"[sf] {len(tasks):,} selection searches on {workers} workers", flush=True)
    t0 = time.time()
    with open(SEL_SF_JSONL, "a", encoding="utf-8") as out, Pool(
            workers, initializer=_sf_init) as pool:
        n = 0
        for i, elo, uci in pool.imap_unordered(_sf_pick, tasks, chunksize=1):
            out.write(json.dumps({"i": i, "elo": elo, "uci": uci}) + "\n")
            n += 1
            if n % 500 == 0:
                out.flush()
                rate = n / max(time.time() - t0, 1e-9)
                eta = (len(tasks) - n) / max(rate, 1e-9)
                print(f"[sf] {n:,}/{len(tasks):,} ({rate:.1f}/s, eta {eta/60:,.0f}min)",
                      flush=True)


# ---------------------------------------------------------------------------
# Eval stage: before-evals (once/position) + after-evals (deduped by fen)
# ---------------------------------------------------------------------------

def _eval_after(args):
    import chess
    key, fen = args
    info = _SF.analyse(chess.Board(fen), chess.engine.Limit(depth=10))
    return key, info["score"].relative.score(mate_score=10_000)


def stage_eval(workers: int) -> None:
    import chess
    positions = {r["i"]: r for r in
                 (json.loads(l) for l in open(POSITIONS_JSONL, encoding="utf-8"))}
    # collect required evals: before-eval per position; after-eval per
    # distinct (position, uci) across every selection
    after_ucis: dict[int, set] = {}
    for line in open(SEL_MAIA_JSONL, encoding="utf-8"):
        r = json.loads(line)
        after_ucis.setdefault(r["i"], set()).update(r["picks"].values())
    for line in open(SEL_SF_JSONL, encoding="utf-8"):
        r = json.loads(line)
        after_ucis.setdefault(r["i"], set()).add(r["uci"])
    have = set()
    if os.path.exists(EVALS_JSONL):
        with open(EVALS_JSONL, encoding="utf-8") as f:
            for line in f:
                have.add(json.loads(line)["key"])
    tasks = []
    for i, ucis in after_ucis.items():
        if f"B|{i}" not in have:
            tasks.append((f"B|{i}", positions[i]["fen"]))
        board = chess.Board(positions[i]["fen"])
        for uci in ucis:
            b2 = board.copy(stack=False)
            b2.push_uci(uci)
            key = f"A|{i}|{uci}"
            if key not in have:
                tasks.append((key, b2.fen()))
    if not tasks:
        print("[eval] complete already", flush=True)
        return
    print(f"[eval] {len(tasks):,} depth-10 evals on {workers} workers", flush=True)
    t0 = time.time()
    with open(EVALS_JSONL, "a", encoding="utf-8") as out, Pool(
            workers, initializer=_sf_init) as pool:
        n = 0
        for key, rel in pool.imap_unordered(_eval_after, tasks, chunksize=10):
            out.write(json.dumps({"key": key, "rel": rel}) + "\n")
            n += 1
            if n % 2000 == 0:
                out.flush()
                rate = n / max(time.time() - t0, 1e-9)
                eta = (len(tasks) - n) / max(rate, 1e-9)
                print(f"[eval] {n:,}/{len(tasks):,} ({rate:.0f}/s, eta {eta/60:,.0f}min)",
                      flush=True)


# ---------------------------------------------------------------------------
# §1.3 depth-14 audit on the HUMAN played moves
# ---------------------------------------------------------------------------

def _eval_d14(args):
    import chess
    i, fen, uci = args
    board = chess.Board(fen)
    before = _SF.analyse(board, chess.engine.Limit(depth=14))["score"] \
        .relative.score(mate_score=10_000)
    board.push_uci(uci)
    after = _SF.analyse(board, chess.engine.Limit(depth=14))["score"] \
        .relative.score(mate_score=10_000)
    return i, max(0, before + after)


def stage_depth14(workers: int) -> None:
    positions = [json.loads(l) for l in open(POSITIONS_JSONL, encoding="utf-8")]
    sub = positions[:DEPTH14_TARGET]  # stratified order is bracket-grouped —
    # reshuffle deterministically so the subsample keeps all brackets
    import random
    sub = random.Random(11).sample(positions, min(DEPTH14_TARGET, len(positions)))
    done = set()
    if os.path.exists(DEPTH14_JSONL):
        with open(DEPTH14_JSONL, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["i"])
    tasks = [(r["i"], r["fen"], r["uci"]) for r in sub if r["i"] not in done]
    if not tasks:
        print("[depth14] complete already", flush=True)
        return
    print(f"[depth14] {len(tasks):,} positions at depth 14", flush=True)
    t0 = time.time()
    with open(DEPTH14_JSONL, "a", encoding="utf-8") as out, Pool(
            workers, initializer=_sf_init) as pool:
        n = 0
        for i, cpl in pool.imap_unordered(_eval_d14, tasks, chunksize=5):
            out.write(json.dumps({"i": i, "cpl14": cpl}) + "\n")
            n += 1
            if n % 1000 == 0:
                out.flush()
                rate = n / max(time.time() - t0, 1e-9)
                eta = (len(tasks) - n) / max(rate, 1e-9)
                print(f"[depth14] {n:,}/{len(tasks):,} ({rate:.0f}/s, eta {eta/60:,.0f}min)",
                      flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "positions", "maia", "sf", "eval", "depth14"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    os.makedirs(CKPT, exist_ok=True)
    if args.stage in ("all", "positions"):
        stage_positions()
    if args.stage in ("all", "maia"):
        stage_maia()
    if args.stage in ("all", "sf"):
        stage_sf(args.workers)
    if args.stage in ("all", "eval"):
        stage_eval(args.workers)
    if args.stage in ("all", "depth14"):
        stage_depth14(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
