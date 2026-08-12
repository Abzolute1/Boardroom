# Boardroom — the config system (merge #3)

This package turns Boardroom into a config-driven app: one `src/config/`
folder with every knob you'd iterate on, plus a **dev-only tuning drawer**
(sliders, live on screen) for dialing things in without edit-save cycles.

## 0. Safety first (do not skip)

```
git add -A
git commit -m "baseline before config system"
```

Undo button: `git checkout .`

## 1. Install — the easy way

Double-click **`install.bat`** (it finds your project at
`C:\Users\Alex\Desktop\Chess\boardroom`; if it lives elsewhere, drag the
project folder onto `install.bat`, or run `install.bat "D:\path\to\boardroom"`).

The installer (requires [Python](https://www.python.org/downloads/) with
"Add to PATH" ticked):

- copies every file below into the right place, creating folders as needed
- **backs up anything it replaces** to `backup_before_config\<timestamp>\`
  before touching it — plus your git commit from Step 0, you're doubly safe
- skips files that are already identical, so re-running it is harmless

Prefer doing it by hand? The table below is the same mapping — drag `src/`
over your `src/`.

| This package | Your project | What it is |
|---|---|---|
| `src/config/lobbyConfig.ts` | new | Lobby knobs (from merge #2 — skip if already copied) |
| `src/config/enginesConfig.ts` | new | Stockfish/Maia strength + environment knobs. **All null = adapter default — zero behavior change until you set a value** |
| `src/config/gameConfig.ts` | new | Game screen: board sizing, sidebar width, avatar size, keyboard shortcuts |
| `src/config/appConfig.ts` | new | Feature flags (hide/show lobby tabs) |
| `src/config/audioConfig.ts` | new | Sound volumes (inactive until Step 3) |
| `src/config/dataConfig.ts` | new | Data file paths (inactive until Step 4) |
| `src/config/tuningConfig.ts` | new | The tuning drawer's knob whitelist + ranges |
| `src/lib/tuning.ts` | new | Tuning bus: re-render broadcast + localStorage overrides |
| `src/components/dev/TuningDrawer.tsx` | new | The drawer itself. Dev builds only |
| `src/screens/PlayScreen.tsx` | replace | Lobby — all knobs live, tab flags, tuning re-render |
| `src/screens/GameScreen.tsx` | replace | Your GameScreen with 8 surgical edits (sizing, shortcuts, avatar, tuning re-render) |
| `src/App.tsx` | replace | Your App + 2 edits: imports and mounts the drawer |

`GameScreen.tsx` and `App.tsx` are your uploaded files (Aug 4) with only
the listed edits. **If you changed either since, diff before replacing.**

## 2. Wire the engines (the one manual part)

`enginesConfig.ts` ships all-`null`, so nothing changes until you connect
it. Open `src/lib/engine.ts` and find where Stockfish options are set
(search for `UCI_Elo`, `setoption`, `go depth`). For each one, wrap the
current value as the fallback:

```ts
// Before:
const elo = 2850;                       // whatever your adapter sends today
// After:
import { ENGINES } from "../config/enginesConfig";
const elo = ENGINES.stockfish.overrides.maxUciElo ?? 2850;
```

Do the same for `depth`, movetime, `Threads`, `Hash`, `MultiPV`, and for
Maia's temperature in `src/lib/maia.ts` (`?? 1.0` — the research value).
Your existing literals stay as the calibrated defaults; a config value
only wins when you deliberately set one.

> Easier path: paste `engine.ts` and `maia.ts` to Kimi and she'll return
> them pre-wired.

## 3. Wire audio (optional, 5 minutes)

In `src/lib/sounds.ts`, where a sound plays, multiply its volume by
`AUDIO.master * (AUDIO.events[event] ?? 1)`. Adjust the event keys in
`audioConfig.ts` to match the names your player uses.

## 4. Wire data paths (optional, 5 minutes)

`lib/repertoires.ts` fetches `repertoires/openings_v2.json` (fallback
`openings.json`) and App.tsx autosaves to `current_game.json` — the values
in `dataConfig.ts` match today, so swapping the literals for
`DATA.repertoires.dir + DATA.repertoires.primary` etc. is purely
mechanical and only pays off when you want to point at different data.

## 5. Build and acceptance lap

```
npm run build
npm run dev
```

- Lobby and game screens look **identical** to before (all configs carry
  the values your app already used)
- A gold slider button floats bottom-right (**dev builds only**). Open it
- Drag **Table max width** → the lobby table resizes live. Drag
  **Board height reserve** on `/play` → the board resizes live
- **Export** copies all current values as JSON → paste into the config
  files to make a feel permanent. The circular-arrow button resets
  everything to file defaults
- Engine sliders show a **default** chip until touched (adapter defaults
  win), and an **uncalibrated** badge — those four break the research
  calibration on purpose; use them for sessions, ship with them off

## How it works (30 seconds)

- Config files are the single source of truth. The drawer **mutates them
  in place** and broadcasts; screens re-read them on re-render
- Slider movements persist to `localStorage` (dev only) so your session
  survives reloads. Production builds ignore stored overrides entirely
- Anything marked `overrides` in `enginesConfig` changes what a bot's
  displayed rating *means* — that's the calibrated-vs-experimental line
  we agreed: fine to tune, never silently ship

## The map

| File | Owns |
|---|---|
| `lobbyConfig.ts` | Lobby sizing, departure motion, quips, TC presets, captions |
| `gameConfig.ts` | In-game layout, shortcuts, avatar |
| `enginesConfig.ts` | SF Elo/depth/movetime/threads/hash/MultiPV, Maia temperature |
| `appConfig.ts` | Feature flags |
| `audioConfig.ts` | Volumes |
| `dataConfig.ts` | File paths |
| `tuningConfig.ts` | Drawer whitelist + slider ranges |

**Deliberately NOT configurable:** per-character error models, contempt,
repertoire weights, stats/records — those are the research, not knobs.
