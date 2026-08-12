# Attribution

Boardroom bundles the following third-party assets.

## Stockfish

- **Stockfish 18** chess engine (native Windows x86-64 AVX2 binary), by the
  Stockfish developers.
- Source: <https://github.com/official-stockfish/Stockfish> — release
  <https://github.com/official-stockfish/Stockfish/releases/tag/sf_18>
- License: **GNU General Public License v3.0**
  (<https://github.com/official-stockfish/Stockfish/blob/master/Copying.txt>).
  Stockfish is distributed with this application as a separate bundled
  executable; its full source code is available at the repository above.

## Chess piece sets

All piece sets are taken from the **lichess-org/lila** repository
(<https://github.com/lichess-org/lila>, `public/piece/`), which is licensed
AGPLv3+. The individual sets ship under their authors' licenses, as recorded
in lila's own `COPYING.md` (verbatim notes):

| Set | Author | License |
|---|---|---|
| cburnett | [Colin M.L. Burnett](https://en.wikipedia.org/wiki/User:Cburnett) | [GPLv2+](https://www.gnu.org/licenses/gpl-2.0.txt) |
| merida | Armando Hernandez Marroquin | [GPLv2+](https://www.gnu.org/licenses/gpl-2.0.txt) |
| alpha | Eric Bentzen | "free for personal non commercial use" (see [zip](http://www.enpassant.dk/chess/downl/alpha.zip)) |
| chessnut | [Alexis Luengas](https://github.com/LexLuengas) | [Apache 2.0](https://github.com/LexLuengas/chessnut-pieces/blob/master/LICENSE.txt) |
| staunty | sadsnake1 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| cardinal | sadsnake1 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

## Sounds

The **standard** sound set is taken from **lichess-org/lila**
(`public/sound/standard/`) by the lila authors. Per lila's `COPYING.md`, the
sounds in `public/sound` that have no individual entry are covered by the
repository's default license (AGPLv3+, © the lila authors).

Note: the lila standard set ships no dedicated castling sound. `Castle.mp3`
in this repository is an unmodified copy of lila's `Move.mp3`, used so that
the castle sound toggle remains meaningful; the same attribution applies.

Note: in lila, `Checkmate.mp3` is a symlink to that set's `Check.mp3` (i.e.
Lichess's checkmate sound IS the check sound), and in the **standard** set
`Check.mp3` is itself a symlink to `../Silence.mp3` — the standard set's
check/checkmate sounds are intentionally silent. To ship an AUDIBLE
checkmate sound, `Checkmate.mp3` in this repository is an unmodified copy
of lila's **sfx** set `Check.mp3`
(<https://github.com/lichess-org/lila/blob/master/public/sound/sfx/Check.mp3>,
same lila authors, same AGPLv3+ coverage as the standard set above). No
other sound file was changed.

## Maia 2

- **Maia 2** neural-network chess model (ONNX export, rapid), by CSSLab
  (<https://css.csail.mit.edu/>).
- Model file: official ONNX export from the **CSSLab/maia-platform-frontend**
  repository
  (<https://github.com/CSSLab/maia-platform-frontend/blob/c2afeeaa96c7664dc9bb81954960b75ede7e4c20/public/maia2/maia_rapid.onnx>),
  downloaded at runtime; the move table (`resources/maia/all_moves.json`) is
  taken from the same repository.
- Project: <https://github.com/CSSLab/maia2> — License: **MIT**.

## Everything else

- Icons: [lucide-react](https://lucide.dev) (ISC License).
- chess.js (<https://github.com/jhlywa/chess.js>, BSD-2-Clause), Zustand
  (MIT), React (MIT), Tauri (MIT/Apache-2.0), Tailwind CSS (MIT).

## Training data (Phase 3, offline only)

The time-management model and error-model calibration were derived offline
from the **Lichess standard rated games database**
(<https://database.lichess.org>, month 2017-06), an open database of games
played on [lichess.org](https://lichess.org). No game data ships with the
app; only the distilled model parameters and measured statistics are used.
