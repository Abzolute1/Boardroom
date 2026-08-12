//! Engine bridge: spawns and manages Stockfish processes, speaks UCI over
//! stdin/stdout, parses engine output into structured events and normalizes
//! all scores to White-relative before emitting them to the frontend.
//!
//! Two engine roles exist: "play" (the bot) and "analysis" (the eval bar).
//! They are always separate processes so game state and analysis state can
//! never interfere.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};
use tokio::sync::broadcast;

/// Topic for structured engine info events (depth/score/pv).
pub const EVENT_INFO: &str = "engine://info";
/// Topic for bestmove events.
pub const EVENT_BESTMOVE: &str = "engine://bestmove";

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InfoEvent {
    pub engine_id: String,
    pub depth: Option<u32>,
    /// Centipawn score, normalized to White-relative (positive = White better).
    pub score_cp: Option<i32>,
    /// Mate in N plies, normalized to White-relative sign convention.
    pub mate_in: Option<i32>,
    /// Total positions searched so far (UCI `nodes`).
    pub nodes: Option<u64>,
    /// Search speed in nodes per second (UCI `nps`).
    pub nps: Option<u64>,
    pub pv: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BestMoveEvent {
    pub engine_id: String,
    pub uci: String,
    pub ponder: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GoLimits {
    pub depth: Option<u32>,
    pub movetime_ms: Option<u32>,
    pub nodes: Option<u64>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineVerifyResult {
    pub ok: bool,
    pub path: String,
    pub engine_name: Option<String>,
    pub error: Option<String>,
}

struct Engine {
    #[allow(dead_code)]
    id: String,
    stdin: Mutex<ChildStdin>,
    child: Mutex<Child>,
    /// Every raw stdout line is broadcast here so async waiters (handshake,
    /// isready, bestmove) can subscribe.
    line_tx: broadcast::Sender<String>,
    /// Side to move ('w' or 'b') of the position currently being searched.
    /// Needed to normalize scores to White-relative.
    stm: Mutex<char>,
}

impl Engine {
    fn send(&self, line: &str) -> Result<(), String> {
        let mut stdin = self
            .stdin
            .lock()
            .map_err(|_| "engine stdin lock poisoned".to_string())?;
        stdin
            .write_all(line.as_bytes())
            .and_then(|_| stdin.write_all(b"\n"))
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("failed to write to engine stdin: {e}"))
    }
}

#[derive(Default)]
pub struct EngineManager {
    engines: Mutex<HashMap<String, Arc<Engine>>>,
}

impl EngineManager {
    fn get(&self, id: &str) -> Result<Arc<Engine>, String> {
        self.engines
            .lock()
            .map_err(|_| "engine map lock poisoned".to_string())?
            .get(id)
            .cloned()
            .ok_or_else(|| format!("no engine with id {id}"))
    }

    /// Kill every managed engine. Called on app exit — no zombie processes.
    pub fn kill_all(&self) {
        let engines: Vec<Arc<Engine>> = self
            .engines
            .lock()
            .map(|mut map| map.drain().map(|(_, e)| e).collect())
            .unwrap_or_default();
        for engine in engines {
            let _ = engine.send("quit");
            if let Ok(mut child) = engine.child.lock() {
                // Give the process a brief moment to exit cleanly, then kill.
                std::thread::sleep(Duration::from_millis(100));
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// Resolve the Stockfish binary path.
/// Tries bundled resources first (platform-specific name), then common system paths.
/// In dev builds the resource dir is `src-tauri/`; in production it is the install resource dir.
fn engine_binary_path(app: &AppHandle) -> Result<std::path::PathBuf, String> {
    // Prefer native name for the current OS; keep the other as fallback.
    #[cfg(windows)]
    let resource_names: &[&str] = &[
        "resources/engines/stockfish.exe",
        "resources/engines/stockfish",
    ];
    #[cfg(not(windows))]
    let resource_names: &[&str] = &[
        "resources/engines/stockfish",
        "resources/engines/stockfish.exe",
    ];

    let mut tried: Vec<String> = Vec::new();
    for name in resource_names {
        match app
            .path()
            .resolve(*name, tauri::path::BaseDirectory::Resource)
        {
            Ok(path) => {
                tried.push(path.display().to_string());
                if path.is_file() {
                    return Ok(path);
                }
            }
            Err(e) => tried.push(format!("{name} (resolve error: {e})")),
        }
    }

    // System install / PATH (Linux packages put the binary in /usr/games).
    #[cfg(not(windows))]
    {
        for candidate in [
            "/usr/games/stockfish",
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
        ] {
            let path = std::path::PathBuf::from(candidate);
            tried.push(path.display().to_string());
            if path.is_file() {
                return Ok(path);
            }
        }
        // `stockfish` on PATH
        if let Ok(out) = Command::new("sh")
            .args(["-c", "command -v stockfish"])
            .output()
        {
            if out.status.success() {
                let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !p.is_empty() {
                    let path = std::path::PathBuf::from(&p);
                    if path.is_file() {
                        return Ok(path);
                    }
                }
            }
        }
    }

    Err(format!(
        "Stockfish binary not found. Tried: {}",
        tried.join(", ")
    ))
}

/// Spawn a Stockfish process with piped stdio and a reader thread that
/// parses stdout into structured events.
fn spawn_process(
    app: &AppHandle,
    id: &str,
) -> Result<(Arc<Engine>, broadcast::Receiver<String>), String> {
    let binary = engine_binary_path(app)?;

    let mut cmd = Command::new(&binary);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    // Prevent a console window from flashing on Windows.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", binary.display()))?;

    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "failed to open engine stdin".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to open engine stdout".to_string())?;

    let (line_tx, _) = broadcast::channel::<String>(512);
    let engine = Arc::new(Engine {
        id: id.to_string(),
        stdin: Mutex::new(stdin),
        child: Mutex::new(child),
        line_tx: line_tx.clone(),
        stm: Mutex::new('w'),
    });

    // Reader thread: forwards raw lines to the broadcast channel and emits
    // parsed info/bestmove events to the frontend.
    {
        let engine = Arc::clone(&engine);
        let app = app.clone();
        let id = id.to_string();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if line.is_empty() {
                    continue;
                }
                if line.starts_with("info ") {
                    if let Some(ev) = parse_info(&engine, &id, &line) {
                        let _ = app.emit(EVENT_INFO, ev);
                    }
                } else if line.starts_with("bestmove") {
                    let ev = parse_bestmove(&id, &line);
                    let _ = app.emit(EVENT_BESTMOVE, ev);
                }
                let _ = engine.line_tx.send(line);
            }
        });
    }

    let rx = engine.line_tx.subscribe();
    Ok((engine, rx))
}

/// Parse an `info` line. Returns None when the line carries no score
/// (e.g. currmove/hashfull lines) — those are not forwarded to the frontend.
fn parse_info(engine: &Engine, id: &str, line: &str) -> Option<InfoEvent> {
    let mut depth: Option<u32> = None;
    let mut score_cp: Option<i32> = None;
    let mut mate_in: Option<i32> = None;
    let mut nodes: Option<u64> = None;
    let mut nps: Option<u64> = None;
    let mut pv: Vec<String> = Vec::new();

    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "depth" if i + 1 < tokens.len() => {
                depth = tokens[i + 1].parse().ok();
                i += 2;
            }
            "score" if i + 2 < tokens.len() => {
                match tokens[i + 1] {
                    "cp" => score_cp = tokens[i + 2].parse().ok(),
                    "mate" => mate_in = tokens[i + 2].parse().ok(),
                    _ => {}
                }
                i += 3;
            }
            "nodes" if i + 1 < tokens.len() => {
                nodes = tokens[i + 1].parse().ok();
                i += 2;
            }
            "nps" if i + 1 < tokens.len() => {
                nps = tokens[i + 1].parse().ok();
                i += 2;
            }
            "pv" => {
                pv = tokens[i + 1..].iter().map(|s| s.to_string()).collect();
                break;
            }
            _ => i += 1,
        }
    }

    if score_cp.is_none() && mate_in.is_none() {
        return None;
    }

    // UCI scores are relative to the side to move; normalize to White-relative.
    let stm = *engine.stm.lock().unwrap_or_else(|p| p.into_inner());
    if stm == 'b' {
        score_cp = score_cp.map(|v| -v);
        mate_in = mate_in.map(|v| -v);
    }

    Some(InfoEvent {
        engine_id: id.to_string(),
        depth,
        score_cp,
        mate_in,
        nodes,
        nps,
        pv,
    })
}

fn parse_bestmove(id: &str, line: &str) -> BestMoveEvent {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let uci = tokens.get(1).unwrap_or(&"(none)").to_string();
    let ponder = tokens
        .iter()
        .position(|t| *t == "ponder")
        .and_then(|p| tokens.get(p + 1))
        .map(|s| s.to_string());
    BestMoveEvent {
        engine_id: id.to_string(),
        uci,
        ponder,
    }
}

/// Wait until a line matching `pred` arrives on the broadcast channel.
async fn wait_for_line(
    rx: &mut broadcast::Receiver<String>,
    pred: impl Fn(&str) -> bool,
    timeout: Duration,
) -> Result<String, String> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err("timed out waiting for engine response".to_string());
        }
        match tokio::time::timeout(remaining, rx.recv()).await {
            Ok(Ok(line)) => {
                if pred(&line) {
                    return Ok(line);
                }
            }
            Ok(Err(broadcast::error::RecvError::Lagged(_))) => continue,
            Ok(Err(broadcast::error::RecvError::Closed)) => {
                return Err("engine output channel closed (process died?)".to_string())
            }
            Err(_) => return Err("timed out waiting for engine response".to_string()),
        }
    }
}

fn logical_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

#[tauri::command]
pub async fn engine_spawn(
    app: AppHandle,
    manager: tauri::State<'_, EngineManager>,
    role: String,
) -> Result<String, String> {
    if role != "play" && role != "analysis" {
        return Err(format!("invalid engine role: {role}"));
    }
    let id = format!("engine-{}", NEXT_ID.fetch_add(1, Ordering::SeqCst));
    let (engine, mut rx) = spawn_process(&app, &id)?;

    // UCI handshake.
    engine.send("uci")?;
    wait_for_line(&mut rx, |l| l == "uciok", Duration::from_secs(10)).await?;

    // Role-specific resource limits (spec §3).
    let (threads, hash) = if role == "play" {
        (logical_cores().saturating_sub(2).max(1), 512)
    } else {
        (2, 128)
    };
    engine.send(&format!("setoption name Threads value {threads}"))?;
    engine.send(&format!("setoption name Hash value {hash}"))?;

    engine.send("isready")?;
    wait_for_line(&mut rx, |l| l == "readyok", Duration::from_secs(30)).await?;

    manager
        .engines
        .lock()
        .map_err(|_| "engine map lock poisoned".to_string())?
        .insert(id.clone(), engine);

    Ok(id)
}

#[tauri::command]
pub async fn engine_set_option(
    manager: tauri::State<'_, EngineManager>,
    engine_id: String,
    name: String,
    value: String,
) -> Result<(), String> {
    manager
        .get(&engine_id)?
        .send(&format!("setoption name {name} value {value}"))
}

#[tauri::command]
pub async fn engine_new_game(
    manager: tauri::State<'_, EngineManager>,
    engine_id: String,
) -> Result<(), String> {
    let engine = manager.get(&engine_id)?;
    let mut rx = engine.line_tx.subscribe();
    engine.send("ucinewgame")?;
    engine.send("isready")?;
    wait_for_line(&mut rx, |l| l == "readyok", Duration::from_secs(30)).await?;
    Ok(())
}

/// Start a search. Streams `engine://info` events and resolves with the
/// bestmove once the engine replies.
#[tauri::command]
pub async fn engine_go(
    manager: tauri::State<'_, EngineManager>,
    engine_id: String,
    fen: String,
    limits: GoLimits,
) -> Result<BestMoveEvent, String> {
    let engine = manager.get(&engine_id)?;

    // Remember side to move for score normalization.
    {
        let stm = fen.split_whitespace().nth(1).unwrap_or("w");
        let mut guard = engine.stm.lock().map_err(|_| "stm lock poisoned")?;
        *guard = if stm == "b" { 'b' } else { 'w' };
    }

    // Subscribe BEFORE sending `go` so the bestmove can never be missed.
    let mut rx = engine.line_tx.subscribe();

    engine.send(&format!("position fen {fen}"))?;
    let mut go = String::from("go");
    if let Some(d) = limits.depth {
        go.push_str(&format!(" depth {d}"));
    }
    if let Some(ms) = limits.movetime_ms {
        go.push_str(&format!(" movetime {ms}"));
    }
    if let Some(n) = limits.nodes {
        go.push_str(&format!(" nodes {n}"));
    }
    engine.send(&go)?;

    // Generous timeout: movetime + margin, or a fixed ceiling for depth/nodes.
    let timeout = match limits.movetime_ms {
        Some(ms) => Duration::from_millis(ms as u64 + 10_000),
        None => Duration::from_secs(120),
    };
    let line = wait_for_line(&mut rx, |l| l.starts_with("bestmove"), timeout).await?;
    Ok(parse_bestmove(&engine_id, &line))
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PvLine {
    pub multipv: u32,
    pub uci: String,
    /// Centipawn score, normalized to White-relative (positive = White better).
    pub score_cp: Option<i32>,
    /// Mate in N plies, normalized to White-relative sign convention.
    pub mate: Option<i32>,
    pub depth: u32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MultiPvResult {
    /// One entry per MultiPV slot that reported, sorted by multipv.
    pub lines: Vec<PvLine>,
}

/// Parse an `info ... multipv k ... score ... pv <move> ...` line into a
/// PvLine. Returns None for lines without a multipv/score/pv triple.
/// Scores are normalized to White-relative using `stm` ('w' or 'b').
fn parse_multipv_info(line: &str, stm: char) -> Option<PvLine> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut multipv: Option<u32> = None;
    let mut depth: Option<u32> = None;
    let mut score_cp: Option<i32> = None;
    let mut mate: Option<i32> = None;
    let mut pv_first: Option<String> = None;

    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "multipv" if i + 1 < tokens.len() => {
                multipv = tokens[i + 1].parse().ok();
                i += 2;
            }
            "depth" if i + 1 < tokens.len() => {
                depth = tokens[i + 1].parse().ok();
                i += 2;
            }
            "score" if i + 2 < tokens.len() => {
                match tokens[i + 1] {
                    "cp" => score_cp = tokens[i + 2].parse().ok(),
                    "mate" => mate = tokens[i + 2].parse().ok(),
                    _ => {}
                }
                i += 3;
            }
            "pv" if i + 1 < tokens.len() => {
                pv_first = Some(tokens[i + 1].to_string());
                break;
            }
            _ => i += 1,
        }
    }

    let multipv = multipv?;
    if score_cp.is_none() && mate.is_none() {
        return None;
    }
    let uci = pv_first?;

    // UCI scores are relative to the side to move; normalize to White-relative.
    if stm == 'b' {
        score_cp = score_cp.map(|v| -v);
        mate = mate.map(|v| -v);
    }

    Some(PvLine {
        multipv,
        uci,
        score_cp,
        mate,
        depth: depth.unwrap_or(0),
    })
}

/// Run a MultiPV search: sets the MultiPV option, collects the latest scored
/// info line per multipv slot until bestmove, then restores MultiPV=1.
#[tauri::command]
pub async fn engine_go_multipv(
    manager: tauri::State<'_, EngineManager>,
    engine_id: String,
    fen: String,
    limits: GoLimits,
    num_pv: u32,
) -> Result<MultiPvResult, String> {
    if num_pv == 0 {
        return Err("num_pv must be at least 1".to_string());
    }
    let engine = manager.get(&engine_id)?;

    // Remember side to move for score normalization.
    let stm = if fen.split_whitespace().nth(1).unwrap_or("w") == "b" {
        'b'
    } else {
        'w'
    };
    {
        let mut guard = engine.stm.lock().map_err(|_| "stm lock poisoned")?;
        *guard = stm;
    }

    // Subscribe BEFORE sending commands so nothing can be missed.
    let mut rx = engine.line_tx.subscribe();

    engine.send(&format!("setoption name MultiPV value {num_pv}"))?;
    engine.send(&format!("position fen {fen}"))?;
    let mut go = String::from("go");
    if let Some(d) = limits.depth {
        go.push_str(&format!(" depth {d}"));
    }
    if let Some(ms) = limits.movetime_ms {
        go.push_str(&format!(" movetime {ms}"));
    }
    if let Some(n) = limits.nodes {
        go.push_str(&format!(" nodes {n}"));
    }
    engine.send(&go)?;

    // Same timeout rules as engine_go.
    let timeout = match limits.movetime_ms {
        Some(ms) => Duration::from_millis(ms as u64 + 10_000),
        None => Duration::from_secs(120),
    };

    let mut slots: HashMap<u32, PvLine> = HashMap::new();
    let collect = async {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err("timed out waiting for engine response".to_string());
            }
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Ok(line)) => {
                    if line.starts_with("info ") {
                        if let Some(pv) = parse_multipv_info(&line, stm) {
                            // Keep the LATEST score per multipv slot.
                            slots.insert(pv.multipv, pv);
                        }
                    } else if line.starts_with("bestmove") {
                        return Ok(());
                    }
                }
                Ok(Err(broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(broadcast::error::RecvError::Closed)) => {
                    return Err("engine output channel closed (process died?)".to_string())
                }
                Err(_) => return Err("timed out waiting for engine response".to_string()),
            }
        }
    };
    let result: Result<(), String> = collect.await;

    // Always restore MultiPV=1, even on timeout.
    engine.send("setoption name MultiPV value 1")?;

    result?;
    let mut lines: Vec<PvLine> = slots.into_values().collect();
    lines.sort_by_key(|l| l.multipv);
    Ok(MultiPvResult { lines })
}

#[tauri::command]
pub async fn engine_stop(
    manager: tauri::State<'_, EngineManager>,
    engine_id: String,
) -> Result<(), String> {
    manager.get(&engine_id)?.send("stop")
}

#[tauri::command]
pub async fn engine_quit(
    manager: tauri::State<'_, EngineManager>,
    engine_id: String,
) -> Result<(), String> {
    let engine = manager
        .engines
        .lock()
        .map_err(|_| "engine map lock poisoned")?
        .remove(&engine_id)
        .ok_or_else(|| format!("no engine with id {engine_id}"))?;
    let _ = engine.send("quit");
    let mut child = engine.child.lock().map_err(|_| "child lock poisoned")?;
    std::thread::sleep(Duration::from_millis(100));
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

/// Startup verification: the bundled binary must exist and answer `uci`.
/// The frontend shows a hard error screen when this fails.
#[tauri::command]
pub async fn engine_verify(app: AppHandle) -> Result<EngineVerifyResult, String> {
    let path = match engine_binary_path(&app) {
        Ok(p) => p,
        Err(e) => {
            return Ok(EngineVerifyResult {
                ok: false,
                path: String::new(),
                engine_name: None,
                error: Some(e),
            })
        }
    };
    let path_str = path.display().to_string();
    let id = "verify-probe".to_string();
    match spawn_process(&app, &id) {
        Ok((engine, mut rx)) => {
            let result = async {
                engine.send("uci")?;
                let line = wait_for_line(&mut rx, |l| l.starts_with("id name"), Duration::from_secs(10)).await?;
                wait_for_line(&mut rx, |l| l == "uciok", Duration::from_secs(10)).await?;
                Ok::<String, String>(line)
            }
            .await;
            let _ = engine.send("quit");
            if let Ok(mut child) = engine.child.lock() {
                std::thread::sleep(Duration::from_millis(100));
                let _ = child.kill();
                let _ = child.wait();
            }
            match result {
                Ok(id_line) => Ok(EngineVerifyResult {
                    ok: true,
                    path: path_str,
                    engine_name: Some(id_line.trim_start_matches("id name ").to_string()),
                    error: None,
                }),
                Err(e) => Ok(EngineVerifyResult {
                    ok: false,
                    path: path_str,
                    engine_name: None,
                    error: Some(e),
                }),
            }
        }
        Err(e) => Ok(EngineVerifyResult {
            ok: false,
            path: path_str,
            engine_name: None,
            error: Some(e),
        }),
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipv_info_parsing_white_to_move() {
        let line = "info depth 24 seldepth 31 multipv 2 score cp 34 nodes 12345 nps 999 pv d7d5 c2c4";
        let pv = parse_multipv_info(line, 'w').expect("should parse");
        assert_eq!(pv.multipv, 2);
        assert_eq!(pv.uci, "d7d5");
        assert_eq!(pv.score_cp, Some(34));
        assert_eq!(pv.mate, None);
        assert_eq!(pv.depth, 24);
    }

    #[test]
    fn multipv_info_parsing_black_to_move_flips_sign() {
        let line = "info depth 20 multipv 1 score cp -50 pv e7e5";
        let pv = parse_multipv_info(line, 'b').expect("should parse");
        // Engine says -50 for Black to move => +50 White-relative.
        assert_eq!(pv.score_cp, Some(50));

        let mate_line = "info depth 30 multipv 3 score mate -4 pv h2h1q";
        let pv = parse_multipv_info(mate_line, 'b').expect("should parse");
        assert_eq!(pv.mate, Some(4));
    }

    #[test]
    fn multipv_info_parsing_rejects_incomplete_lines() {
        // No multipv token.
        assert!(parse_multipv_info("info depth 10 score cp 20 pv e2e4", 'w').is_none());
        // No score.
        assert!(parse_multipv_info("info depth 10 multipv 1 pv e2e4", 'w').is_none());
        // No pv move.
        assert!(parse_multipv_info("info depth 10 multipv 1 score cp 20", 'w').is_none());
        // currmove-style line.
        assert!(parse_multipv_info(
            "info depth 10 currmove e2e4 currmovenumber 1",
            'w'
        )
        .is_none());
    }
}
