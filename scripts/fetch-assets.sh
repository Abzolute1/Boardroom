#!/usr/bin/env bash
# Downloads all external assets for Boardroom Phase 1.
set -euo pipefail
ROOT="C:/Users/Alex/Desktop/Chess/boardroom"
TMP="$ROOT/.asset-tmp"
mkdir -p "$TMP"

echo "=== Stockfish ==="
SF_ZIP="$TMP/stockfish.zip"
curl -sL -o "$SF_ZIP" "https://github.com/official-stockfish/Stockfish/releases/download/sf_18/stockfish-windows-x86-64-avx2.zip"
mkdir -p "$ROOT/src-tauri/resources/engines"
unzip -o -q "$SF_ZIP" -d "$TMP/sf"
# The zip nests the exe under a folder; locate it.
SF_EXE=$(find "$TMP/sf" -name 'stockfish*avx2.exe' | head -1)
if [ -z "$SF_EXE" ]; then SF_EXE=$(find "$TMP/sf" -name '*.exe' | head -1); fi
cp "$SF_EXE" "$ROOT/src-tauri/resources/engines/stockfish.exe"
echo "Stockfish exe: $SF_EXE -> resources/engines/stockfish.exe"
ls -la "$ROOT/src-tauri/resources/engines/"

echo "=== Piece sets (lila) ==="
SETS="cburnett merida alpha chessnut staunty cardinal"
FILES="wK wQ wR wB wN wP bK bQ bR bB bN bP"
for set in $SETS; do
  dest="$ROOT/src/assets/pieces/$set"
  mkdir -p "$dest"
  for f in $FILES; do
    curl -sfL -o "$dest/$f.svg" "https://raw.githubusercontent.com/lichess-org/lila/master/public/piece/$set/$f.svg" \
      || echo "MISSING: $set/$f.svg"
  done
  echo "set $set: $(ls "$dest" | wc -l) files"
done

echo "=== Sounds (lila standard) ==="
SND="$ROOT/src/assets/sounds/standard"
mkdir -p "$SND"
curl -s "https://api.github.com/repos/lichess-org/lila/contents/public/sound/standard" \
  | grep '"download_url"' | cut -d'"' -f4 > "$TMP/sound_urls.txt"
while read -r url; do
  name=$(basename "$url")
  curl -sfL -o "$SND/$name" "$url" || echo "MISSING sound: $name"
done < "$TMP/sound_urls.txt"
echo "sounds: $(ls "$SND" | wc -l) files"
ls "$SND"

echo "=== License references ==="
curl -sfL -o "$TMP/lila-COPYING.md" "https://raw.githubusercontent.com/lichess-org/lila/master/COPYING.md" || echo "no COPYING.md"
curl -sfL -o "$TMP/stockfish-GPL3.txt" "https://raw.githubusercontent.com/official-stockfish/Stockfish/master/Copying.txt" || echo "no Copying.txt"
ls -la "$TMP"

echo "=== Maia 2 move table ==="
MAIA_DIR="$ROOT/src-tauri/resources/maia"
mkdir -p "$MAIA_DIR"
curl -sfL -o "$MAIA_DIR/all_moves.json" \
  "https://raw.githubusercontent.com/CSSLab/maia-platform-frontend/c2afeeaa96c7664dc9bb81954960b75ede7e4c20/src/lib/engine/data/all_moves.json" \
  || echo "MISSING: maia all_moves.json"
echo "maia all_moves.json: $(wc -c < "$MAIA_DIR/all_moves.json") bytes"

echo "=== DONE ==="
