# Boardroom Lobby Merge — copy-over package

Everything in this folder is **merge-ready**: already patched, already wired
for the real Vite/Tauri project. The folder mirrors your project tree, so you
can drag `src/` over your `src/` and `index.html` over your `index.html`.

## 0. Safety first (do not skip)

```
git add -A
git commit -m "baseline before lobby merge"
```

Undo button if anything misbehaves: `git checkout .`

## 1. What goes where

| This package | Your project | What it is |
|---|---|---|
| `src/screens/PlayScreen.tsx` | replace | The lobby: hero table + blurred signature board, roster rail, compact Option-A time controls, departure transition, portraits **already wired as imports** |
| `src/components/ResultCard.tsx` | replace | Trophy-on-win card, gold halo, X/Esc dismissible |
| `src/components/Board.tsx` | replace | Your real Board.tsx + exactly 3 edits: deeper frame shadow, `check-glow` class, themed promotion picker (was near-white `#f5f5f4`). FLIP animation untouched |
| `src/index.css` | replace | Game-room theme tokens, shadows, animations |
| `src/assets/portraits/` (12 PNGs) | new folder | The character portrait set, backdrops matched to each `def.color` |
| `index.html` | replace | Same as yours but `<title>Boardroom</title>` + gold knight favicon; keeps `/src/main.tsx` |

## 2. The one thing to verify by hand (2 minutes)

Open `src/components/GameOptions.tsx` and compare its ids against the
constants in `PlayScreen.tsx` (marked with TODO comments, ~line 230–270):

1. Time-control preset ids (I guessed `"1+0"`, `"3+2"`, `"10+0"` style)
2. Custom / no-clock ids (I guessed `"custom"` / `"none"`)
3. `ColorChoice` values in `src/types.ts` (I guessed `"white" | "random" | "black"`)

Fix any mismatch in `TC_GROUPS` / `CUSTOM_TC_ID` / `NOCLOCK_TC_ID` /
`COLOR_CHOICES`. A wrong id never crashes — there is a 10+0 fallback — but
the chip would silently do nothing.

## 3. Build and acceptance lap

```
npm run build
```

- Lobby loads; portraits in rows and the opponent seat
- Clicking bots glides pieces between signature openings; move chips + caption match
- Category pills switch chip rows; select a Blitz chip and confirm it selects
- Play → blur lifts into the starting position (~⅓ s) → game starts
- Game vs Ruby: trophy ResultCard on win, X/Esc dismisses, checkmate sound plays

## Notes

- **Fonts**: `index.css` loads Inter/JetBrains Mono from Google Fonts for now.
  Fully offline it falls back to system fonts silently. Local woff2 bundling
  is a small follow-up pass.
- **Board.tsx**: this is your uploaded file with only the 3 surgical edits.
  If you changed Board.tsx after 2026-08-04, diff before replacing.
- **Public repo**: add one line to the README assets section disclosing the
  portraits are AI-generated.
