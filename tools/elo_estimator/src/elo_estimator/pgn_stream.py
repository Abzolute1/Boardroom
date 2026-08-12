from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import chess.pgn

from .clock_parser import parse_clock_comment
from .utils import make_game_id


@dataclass
class GameRecord:
    game_id: str
    source_path: str
    source_index: int
    headers: dict[str, str]
    moves_uci: list[str]
    clock_seconds: list[float | None]
    comments: list[str]
    parse_errors: list[str] = field(default_factory=list)
    game_id_aliases: list[str] = field(default_factory=list)

    @property
    def plies(self) -> int:
        return len(self.moves_uci)


HeaderFilter = Callable[[dict[str, str]], bool]


class _SkippedGame:
    pass


_SKIPPED_GAME = _SkippedGame()


def open_pgn_text(path: str | Path) -> io.TextIOBase:
    path = Path(path)
    raw = path.open("rb")
    if path.suffix == ".zst":
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        stream = dctx.stream_reader(raw)
        return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
    return io.TextIOWrapper(raw, encoding="utf-8", errors="replace")


def game_to_record(game: chess.pgn.Game, source_path: str, source_index: int) -> GameRecord:
    headers = {str(key): str(value) for key, value in game.headers.items()}
    moves_uci: list[str] = []
    clock_seconds: list[float | None] = []
    comments: list[str] = []
    for node in game.mainline():
        moves_uci.append(node.move.uci())
        comments.append(node.comment or "")
        clock_seconds.append(parse_clock_comment(node.comment))
    game_id = make_game_id(source_path, source_index, headers, moves_uci)
    site = headers.get("Site", "")
    game_id_aliases = [site] if site else []
    if "lichess.org/" in site:
        game_id_aliases.append(site.rstrip("/").split("/")[-1].split("?")[0])
    return GameRecord(
        game_id=game_id,
        source_path=source_path,
        source_index=source_index,
        headers=headers,
        moves_uci=moves_uci,
        clock_seconds=clock_seconds,
        comments=comments,
        parse_errors=[str(error) for error in getattr(game, "errors", [])],
        game_id_aliases=game_id_aliases,
    )


class GameRecordBuilder(chess.pgn.BaseVisitor[GameRecord | _SkippedGame]):
    def __init__(
        self,
        source_path: str,
        source_index: int,
        header_filter: HeaderFilter | None = None,
    ):
        self.source_path = source_path
        self.source_index = source_index
        self.header_filter = header_filter
        self.headers = chess.pgn.Headers({})
        self.moves_uci: list[str] = []
        self.clock_seconds: list[float | None] = []
        self.comments: list[str] = []
        self.parse_errors: list[str] = []
        self.skipped = False

    def begin_headers(self) -> chess.pgn.Headers:
        return self.headers

    def visit_header(self, tagname: str, tagvalue: str) -> None:
        self.headers[tagname] = tagvalue

    def end_headers(self) -> chess.pgn.SkipType | None:
        if self.header_filter is not None and not self.header_filter(dict(self.headers)):
            self.skipped = True
            return chess.pgn.SKIP
        return None

    def begin_variation(self) -> chess.pgn.SkipType:
        return chess.pgn.SKIP

    def visit_move(self, board: chess.Board, move: chess.Move) -> None:
        self.moves_uci.append(move.uci())
        self.comments.append("")
        self.clock_seconds.append(None)

    def visit_comment(self, comment: str) -> None:
        if not self.comments:
            return
        combined = " ".join(item for item in (self.comments[-1], comment) if item)
        self.comments[-1] = combined
        self.clock_seconds[-1] = parse_clock_comment(combined)

    def handle_error(self, error: Exception) -> None:
        self.parse_errors.append(str(error))

    def result(self) -> GameRecord | _SkippedGame:
        if self.skipped:
            return _SKIPPED_GAME
        headers = {str(key): str(value) for key, value in self.headers.items()}
        game_id = make_game_id(self.source_path, self.source_index, headers, self.moves_uci)
        site = headers.get("Site", "")
        game_id_aliases = [site] if site else []
        if "lichess.org/" in site:
            game_id_aliases.append(site.rstrip("/").split("/")[-1].split("?")[0])
        return GameRecord(
            game_id=game_id,
            source_path=self.source_path,
            source_index=self.source_index,
            headers=headers,
            moves_uci=self.moves_uci,
            clock_seconds=self.clock_seconds,
            comments=self.comments,
            parse_errors=self.parse_errors,
            game_id_aliases=game_id_aliases,
        )


def iter_pgn_records(
    path: str | Path,
    max_games: int | None = None,
    header_filter: HeaderFilter | None = None,
) -> Iterator[GameRecord]:
    path = Path(path)
    with open_pgn_text(path) as handle:
        source_index = 0
        malformed = 0
        while True:
            if max_games is not None and source_index >= max_games:
                break
            next_source_index = source_index + 1
            try:
                record = chess.pgn.read_game(
                    handle,
                    Visitor=lambda: GameRecordBuilder(str(path), next_source_index, header_filter),
                )
            except Exception as exc:
                malformed += 1
                if malformed > 10:
                    break
                continue
            if record is None:
                break
            source_index = next_source_index
            if record is _SKIPPED_GAME:
                continue
            yield record


def record_from_pgn_text(pgn_text: str) -> GameRecord:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("No PGN game found in input")
    return game_to_record(game, "<pgn_text>", 1)
