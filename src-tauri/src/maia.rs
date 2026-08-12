//! Maia 2 neural-network module: model management (download/verify/delete),
//! ONNX Runtime inference (CUDA with CPU fallback) and the Maia 2 position
//! encoding ported from the official CSSLab code.
//!
//! Encoding/inference reference (ported from):
//! - CSSLab/maia2 `maia2/utils.py`    — board_to_tensor, create_elo_dict,
//!   map_to_category, mirror_move
//! - CSSLab/maia2 `maia2/inference.py` — preprocessing (mirror when Black to
//!   move), masked softmax over legal moves
//!
//! The ONNX graph (opset 11) takes inputs `boards` float32 [batch,18,8,8],
//! `elo_self` int64 [batch], `elo_oppo` int64 [batch] and outputs
//! `logits_maia` float32 [batch,1880] (policy — the only output used),
//! `logits_side_info` and `logits_value` (ignored). Batch size is always 1.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use ort::session::Session;
use ort::value::Tensor;
use rand::distr::{weighted::WeightedIndex, Distribution};
use serde::Serialize;
use sha2::{Digest, Sha256};
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, CastlingSide, Chess, Color, EnPassantMode, Position, Role, Square};
use tauri::{AppHandle, Emitter, Manager};

/// Official CSSLab ONNX export of Maia 2 (rapid), from the official
/// maia-platform-frontend repo history.
const MODEL_URL: &str = "https://raw.githubusercontent.com/CSSLab/maia-platform-frontend/c2afeeaa96c7664dc9bb81954960b75ede7e4c20/public/maia2/maia_rapid.onnx";
const MODEL_SIZE_BYTES: u64 = 93_246_338;
/// NOTE: no official checksum exists for the ONNX export — this SHA-256 was
/// computed by us from the official blob at MODEL_URL. The file is verified
/// against BOTH size and this hash after download and never loaded unverified.
const MODEL_SHA256: &str = "027ddb8c1a8b7235b6e51827cffe325f9cb95fd4523dce65a131547c034ccfc9";

/// Move table: 1880 UCI strings -> policy indices, from the official
/// maia-platform-frontend repo (`src/lib/engine/data/all_moves.json`).
/// Committed at `src-tauri/resources/maia/all_moves.json`.
const ALL_MOVES_JSON: &str = include_str!("../resources/maia/all_moves.json");
const NUM_MOVES: usize = 1880;

/// Tauri event carrying `DownloadProgress` payloads.
pub const EVENT_DOWNLOAD_PROGRESS: &str = "maia://download-progress";

// ---------------------------------------------------------------------------
// Move table
// ---------------------------------------------------------------------------

struct MoveTable {
    /// Index -> UCI, built at startup per spec. Only read directly by tests;
    /// lookups at runtime go through `uci_to_index`.
    #[allow(dead_code)]
    index_to_uci: Vec<String>,
    uci_to_index: HashMap<String, u32>,
}

static MOVE_TABLE: OnceLock<MoveTable> = OnceLock::new();

fn move_table() -> &'static MoveTable {
    MOVE_TABLE.get_or_init(|| {
        let map: HashMap<String, u32> =
            serde_json::from_str(ALL_MOVES_JSON).expect("all_moves.json must be valid JSON");
        let mut index_to_uci = vec![String::new(); NUM_MOVES];
        for (uci, idx) in &map {
            let idx = *idx as usize;
            assert!(idx < NUM_MOVES, "all_moves.json index out of range");
            assert!(
                index_to_uci[idx].is_empty(),
                "all_moves.json has duplicate index"
            );
            index_to_uci[idx] = uci.clone();
        }
        assert!(
            index_to_uci.iter().all(|m| !m.is_empty()),
            "all_moves.json must cover indices 0..{NUM_MOVES}"
        );
        MoveTable {
            index_to_uci,
            uci_to_index: map,
        }
    })
}

// ---------------------------------------------------------------------------
// Encoding (ported from CSSLab/maia2 maia2/utils.py)
// ---------------------------------------------------------------------------

/// Elo bucketing, ported from map_to_category in maia2/utils.py:
/// <1100 -> 0, 1100-1199 -> 1, ..., 1900-1999 -> 9, >=2000 -> 10.
fn elo_category(elo: i32) -> i64 {
    if elo < 1100 {
        0
    } else if elo >= 2000 {
        10
    } else {
        ((elo - 1100) / 100 + 1) as i64
    }
}

/// Vertical rank flip of a single square, file unchanged ("e2" -> "e7").
fn mirror_square(sq: &str) -> String {
    let b = sq.as_bytes();
    debug_assert!(b.len() == 2);
    let rank = b[1] - b'0';
    format!("{}{}", b[0] as char, 9 - rank)
}

/// Ported from mirror_move in maia2/utils.py: vertical rank flip of the
/// from/to squares, promotion suffix preserved. It is an involution, so the
/// same function converts to and from mirrored space.
fn mirror_move(uci: &str) -> String {
    if uci.len() < 4 {
        return uci.to_string();
    }
    format!("{}{}{}", mirror_square(&uci[0..2]), mirror_square(&uci[2..4]), &uci[4..])
}

/// Parse a FEN and mirror the position when Black is to move, matching the
/// `preprocessing` step in maia2/inference.py (python-chess `Board.mirror()`
/// semantics: vertical flip + swap all colors + swap castling colors; side to
/// move becomes White; EP square vertically flipped).
/// Returns the (possibly mirrored) position and whether mirroring happened.
fn prepare_position(fen: &str) -> Result<(Chess, bool), String> {
    let black_to_move = match fen.split_whitespace().nth(1) {
        Some("w") => false,
        Some("b") => true,
        _ => return Err(format!("invalid FEN (bad side-to-move field): {fen}")),
    };
    let parsed = Fen::from_ascii(fen.as_bytes()).map_err(|e| format!("invalid FEN: {e}"))?;
    // shakmaty's Setup::into_mirrored has exactly python-chess mirror()
    // semantics (vertical flip + color/castling/EP swap, turn swapped).
    let setup = if black_to_move {
        parsed.0.into_mirrored()
    } else {
        parsed.0
    };
    let pos: Chess = setup
        .position(CastlingMode::Standard)
        .map_err(|e| format!("invalid position: {e}"))?;
    Ok((pos, black_to_move))
}

/// Board tensor, ported from board_to_tensor in maia2/utils.py.
/// Layout: channel-major [18][8][8], row = python-chess square/8 (rank 1 =
/// row 0), col = square%8 (file a = col 0) — rank-major bottom-up.
/// Channels 0-5: white P,N,B,R,Q,K; 6-11: black P,N,B,R,Q,K; 12: all ones if
/// White to move; 13-16: castling rights (WK, WQ, BK, BQ) full-plane ones;
/// 17: ones on the en-passant target square only.
fn encode_board(pos: &Chess) -> Vec<f32> {
    let mut tensor = vec![0.0f32; 18 * 8 * 8];
    let board = pos.board();

    for i in 0..64u32 {
        let sq = Square::new(i);
        let Some(piece) = board.piece_at(sq) else { continue };
        let role_offset = match piece.role {
            Role::Pawn => 0,
            Role::Knight => 1,
            Role::Bishop => 2,
            Role::Rook => 3,
            Role::Queen => 4,
            Role::King => 5,
        };
        let channel = role_offset + if piece.color == Color::White { 0 } else { 6 };
        let row = sq.rank() as usize;
        let col = sq.file() as usize;
        tensor[channel * 64 + row * 8 + col] = 1.0;
    }

    if pos.turn() == Color::White {
        tensor[12 * 64..13 * 64].fill(1.0);
    }

    let castles = pos.castles();
    for (channel, color, side) in [
        (13, Color::White, CastlingSide::KingSide),
        (14, Color::White, CastlingSide::QueenSide),
        (15, Color::Black, CastlingSide::KingSide),
        (16, Color::Black, CastlingSide::QueenSide),
    ] {
        if castles.has(color, side) {
            tensor[channel * 64..(channel + 1) * 64].fill(1.0);
        }
    }

    // `Always` follows the FEN spec, matching python-chess `board.ep_square`.
    if let Some(ep) = pos.ep_square(EnPassantMode::Always) {
        tensor[17 * 64 + ep.rank() as usize * 8 + ep.file() as usize] = 1.0;
    }

    tensor
}

/// Legal moves of `pos` as (uci, policy-index) pairs. The position is assumed
/// to already be in model space (mirrored if Black was to move).
fn legal_moves_indexed(pos: &Chess) -> Vec<(String, u32)> {
    let table = move_table();
    pos.legal_moves()
        .iter()
        .filter_map(|mv| {
            let uci = mv.to_uci(CastlingMode::Standard).to_string();
            table.uci_to_index.get(&uci).map(|&idx| (uci, idx))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Move selection (masked softmax, maia2/inference.py)
// ---------------------------------------------------------------------------

/// Mask illegal moves to -inf and pick a move. t <= 0: argmax over legal
/// moves. t > 0: softmax(logit / t) over legal moves only, sampled
/// weighted-random. Returns the UCI in the position's (model) space.
fn select_move(legal: &[(String, u32)], logits: &[f32], temperature: f64) -> Result<String, String> {
    if legal.is_empty() {
        return Err("position has no legal moves".to_string());
    }
    if temperature <= 0.0 {
        let (uci, _) = legal
            .iter()
            .max_by(|a, b| {
                logits[a.1 as usize]
                    .partial_cmp(&logits[b.1 as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("legal is non-empty");
        return Ok(uci.clone());
    }
    // Softmax over legal moves only, with max-subtraction for stability.
    let max_logit = legal
        .iter()
        .map(|(_, idx)| logits[*idx as usize])
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = legal
        .iter()
        .map(|(_, idx)| ((logits[*idx as usize] - max_logit) as f64 / temperature).exp())
        .collect();
    let dist = WeightedIndex::new(&weights).map_err(|e| format!("invalid move weights: {e}"))?;
    let mut rng = rand::rng();
    Ok(legal[dist.sample(&mut rng)].0.clone())
}

// ---------------------------------------------------------------------------
// Model state / session management
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadState {
    Unloaded,
    Loading,
    Ready,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceSetting {
    Auto,
    Cuda,
    Cpu,
}

impl DeviceSetting {
    fn as_str(self) -> &'static str {
        match self {
            DeviceSetting::Auto => "auto",
            DeviceSetting::Cuda => "cuda",
            DeviceSetting::Cpu => "cpu",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(DeviceSetting::Auto),
            "cuda" => Ok(DeviceSetting::Cuda),
            "cpu" => Ok(DeviceSetting::Cpu),
            other => Err(format!("invalid device setting: {other} (expected auto|cuda|cpu)")),
        }
    }
}

struct MaiaState {
    session: Option<Session>,
    device_setting: DeviceSetting,
    /// "cuda" | "cpu" once a session is live.
    active_device: Option<String>,
    /// Why CUDA was not used when the setting asked for it.
    fallback_reason: Option<String>,
    load_state: LoadState,
    error: Option<String>,
    downloading: bool,
}

/// Tauri-managed Maia state. Cloneable so inference/download work can move
/// into `spawn_blocking`/`spawn` tasks.
#[derive(Clone)]
pub struct MaiaManager {
    state: Arc<Mutex<MaiaState>>,
    cancel_download: Arc<AtomicBool>,
}

impl Default for MaiaManager {
    fn default() -> Self {
        MaiaManager {
            state: Arc::new(Mutex::new(MaiaState {
                session: None,
                device_setting: DeviceSetting::Auto,
                active_device: None,
                fallback_reason: None,
                load_state: LoadState::Unloaded,
                error: None,
                downloading: false,
            })),
            cancel_download: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl MaiaManager {
    fn lock(&self) -> std::sync::MutexGuard<'_, MaiaState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MaiaStatus {
    pub model_present: bool,
    pub model_size_bytes: Option<u64>,
    /// "cuda" | "cpu" — the provider actually in use, once loaded.
    pub device: Option<String>,
    /// "auto" | "cuda" | "cpu" — the requested setting.
    pub device_setting: String,
    pub fallback_reason: Option<String>,
    /// "absent" | "unloaded" | "loading" | "ready" | "error"
    pub load_state: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub downloaded: u64,
    pub total: u64,
    pub fraction: f64,
    /// "downloading" | "verifying" | "done" | "error"
    pub stage: String,
    pub error: Option<String>,
}

fn emit_progress(app: &AppHandle, downloaded: u64, total: u64, stage: &str, error: Option<String>) {
    let fraction = if total > 0 {
        (downloaded as f64 / total as f64).min(1.0)
    } else {
        0.0
    };
    let _ = app.emit(
        EVENT_DOWNLOAD_PROGRESS,
        DownloadProgress {
            downloaded,
            total,
            fraction,
            stage: stage.to_string(),
            error,
        },
    );
}

fn model_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("failed to resolve app data dir: {e}"))?
        .join("models");
    Ok(dir)
}

fn model_path(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(model_dir(app)?.join("maia2.onnx"))
}

fn part_path(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(model_dir(app)?.join("maia2.onnx.part"))
}

/// Build a session on the requested device. Auto/CUDA tries the CUDA EP with
/// `error_on_failure` so a missing GPU/driver is a hard, detectable error;
/// on failure the error is logged and a CPU session is built instead, with
/// the reason recorded.
fn build_session(
    path: &Path,
    setting: DeviceSetting,
) -> Result<(Session, &'static str, Option<String>), String> {
    // §2.1/§10.11: never run inference on an unverified file — a model that
    // fails size/SHA-256 verification (e.g. corrupted after download) is
    // rejected here, before any load attempt.
    verify_model_file(path)?;
    // Idempotent: false just means the environment was already configured.
    let _ = ort::init().commit();

    let cpu_session = |path: &Path| -> Result<Session, String> {
        Session::builder()
            .map_err(|e| format!("failed to create session builder: {e}"))?
            .commit_from_file(path)
            .map_err(|e| format!("failed to load model from {}: {e}", path.display()))
    };

    match setting {
        DeviceSetting::Cpu => {
            let session = cpu_session(path)?;
            Ok((session, "cpu", None))
        }
        DeviceSetting::Auto | DeviceSetting::Cuda => {
            let cuda_attempt = (|| -> Result<Session, String> {
                Session::builder()
                    .map_err(|e| format!("failed to create session builder: {e}"))?
                    .with_execution_providers([ort::ep::CUDA::default()
                        .build()
                        .error_on_failure()])
                    .map_err(|e| format!("CUDA EP registration failed: {e}"))?
                    .commit_from_file(path)
                    .map_err(|e| format!("CUDA session creation failed: {e}"))
            })();
            match cuda_attempt {
                Ok(session) => Ok((session, "cuda", None)),
                Err(e) => {
                    eprintln!("maia: CUDA unavailable ({e}); falling back to CPU");
                    if setting == DeviceSetting::Cuda {
                        // Explicit CUDA request: still fall back, but surface why.
                        eprintln!("maia: device setting is 'cuda' — using CPU until changed");
                    }
                    let session = cpu_session(path)?;
                    Ok((session, "cpu", Some(e)))
                }
            }
        }
    }
}

/// Ensure the model session is resident, building it lazily on first use.
/// `wait` controls behavior when another caller is already loading: wait for
/// the result (maia_move) vs return immediately (not used today).
async fn ensure_session(app: &AppHandle, mgr: &MaiaManager) -> Result<(), String> {
    let path = model_path(app)?;
    if !path.exists() {
        let mut st = mgr.lock();
        st.load_state = LoadState::Unloaded;
        return Err(format!("Maia 2 model not found at {}", path.display()));
    }

    enum Action {
        Ready,
        Build(PathBuf, DeviceSetting),
        Wait,
    }
    let action = {
        let st = mgr.lock();
        match st.load_state {
            LoadState::Ready if st.session.is_some() => Action::Ready,
            LoadState::Loading => Action::Wait,
            _ => Action::Build(path.clone(), st.device_setting),
        }
    };

    match action {
        Action::Ready => Ok(()),
        Action::Wait => {
            // Another task is loading; poll until it finishes.
            let deadline = Instant::now() + Duration::from_secs(180);
            loop {
                let (state, err) = {
                    let st = mgr.lock();
                    (st.load_state, st.error.clone())
                };
                match state {
                    LoadState::Ready => return Ok(()),
                    LoadState::Loading => {
                        if Instant::now() > deadline {
                            return Err("timed out waiting for Maia model load".to_string());
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                    _ => return Err(err.unwrap_or_else(|| "Maia model failed to load".to_string())),
                }
            }
        }
        Action::Build(path, setting) => {
            {
                let mut st = mgr.lock();
                st.load_state = LoadState::Loading;
                st.error = None;
            }
            let mgr2 = mgr.clone();
            let result = tokio::task::spawn_blocking(move || build_session(&path, setting))
                .await
                .map_err(|e| format!("model load task failed: {e}"))?;
            let mut st = mgr2.lock();
            match result {
                Ok((session, device, fallback)) => {
                    eprintln!("maia: session ready on {device}");
                    st.session = Some(session);
                    st.active_device = Some(device.to_string());
                    st.fallback_reason = fallback;
                    st.load_state = LoadState::Ready;
                    st.error = None;
                    Ok(())
                }
                Err(e) => {
                    eprintln!("maia: model load failed: {e}");
                    st.session = None;
                    st.active_device = None;
                    st.load_state = LoadState::Error;
                    st.error = Some(e.clone());
                    Err(e)
                }
            }
        }
    }
}

fn status_snapshot(app: &AppHandle, mgr: &MaiaManager) -> MaiaStatus {
    let path = model_path(app);
    let (present, size) = match path.as_ref().ok().and_then(|p| std::fs::metadata(p).ok()) {
        Some(meta) => (true, Some(meta.len())),
        None => (false, None),
    };
    let st = mgr.lock();
    let load_state = if !present {
        "absent"
    } else {
        match st.load_state {
            LoadState::Unloaded => "unloaded",
            LoadState::Loading => "loading",
            LoadState::Ready => "ready",
            LoadState::Error => "error",
        }
    };
    MaiaStatus {
        model_present: present,
        model_size_bytes: size,
        device: if st.load_state == LoadState::Ready {
            st.active_device.clone()
        } else {
            None
        },
        device_setting: st.device_setting.as_str().to_string(),
        fallback_reason: st.fallback_reason.clone(),
        load_state: load_state.to_string(),
        error: st.error.clone(),
    }
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

/// Run one forward pass and return the raw `logits_maia` policy (1880 logits).
fn infer_logits(
    session: &mut Session,
    boards: Vec<f32>,
    elo_self: i64,
    elo_oppo: i64,
) -> Result<Vec<f32>, String> {
    let boards_t = Tensor::from_array((vec![1i64, 18, 8, 8], boards))
        .map_err(|e| format!("failed to build boards tensor: {e}"))?;
    let elo_self_t = Tensor::from_array((vec![1i64], vec![elo_self]))
        .map_err(|e| format!("failed to build elo_self tensor: {e}"))?;
    let elo_oppo_t = Tensor::from_array((vec![1i64], vec![elo_oppo]))
        .map_err(|e| format!("failed to build elo_oppo tensor: {e}"))?;

    let started = Instant::now();
    let outputs = session
        .run(ort::inputs![
            "boards" => boards_t,
            "elo_self" => elo_self_t,
            "elo_oppo" => elo_oppo_t
        ])
        .map_err(|e| format!("inference failed: {e}"))?;
    eprintln!("maia: inference took {} ms", started.elapsed().as_millis());

    let (_shape, data) = outputs["logits_maia"]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("failed to read logits_maia output: {e}"))?;
    if data.len() != NUM_MOVES {
        return Err(format!(
            "unexpected logits_maia size: {} (expected {NUM_MOVES})",
            data.len()
        ));
    }
    Ok(data.to_vec())
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// Current model/device state. Triggers a lazy session build when the model
/// is present but not yet loaded.
#[tauri::command]
pub async fn maia_status(
    app: AppHandle,
    state: tauri::State<'_, MaiaManager>,
) -> Result<MaiaStatus, String> {
    let present = model_path(&app).map(|p| p.exists()).unwrap_or(false);
    let needs_load = {
        let st = state.lock();
        present && st.load_state == LoadState::Unloaded
    };
    if needs_load {
        // Load errors are reported through the status payload, not as Err.
        let _ = ensure_session(&app, &state).await;
    }
    Ok(status_snapshot(&app, &state))
}

/// Stream the model to `{app_data_dir}/models/maia2.onnx.part`, resuming an
/// existing partial file via HTTP Range when the server agrees (206), then
/// verify size + SHA-256 and atomically rename into place. Progress is
/// emitted on `maia://download-progress`. Returns immediately; the download
/// runs in a background task.
#[tauri::command]
pub async fn maia_download(
    app: AppHandle,
    state: tauri::State<'_, MaiaManager>,
) -> Result<(), String> {
    {
        let st = state.lock();
        if st.downloading {
            return Err("a download is already in progress".to_string());
        }
    }
    let dir = model_dir(&app)?;
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;

    if model_path(&app)?.exists() {
        emit_progress(&app, MODEL_SIZE_BYTES, MODEL_SIZE_BYTES, "done", None);
        return Ok(());
    }

    state.cancel_download.store(false, Ordering::SeqCst);
    {
        let mut st = state.lock();
        st.downloading = true;
    }

    let mgr = state.inner().clone();
    let app2 = app.clone();
    tokio::spawn(async move {
        let result = download_inner(&app2).await;
        let mut st = mgr.lock();
        st.downloading = false;
        drop(st);
        if let Err(e) = result {
            emit_progress(&app2, 0, MODEL_SIZE_BYTES, "error", Some(e));
        }
    });
    Ok(())
}

async fn download_inner(app: &AppHandle) -> Result<(), String> {
    let part = part_path(app)?;
    let final_path = model_path(app)?;

    let mut downloaded = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);

    let client = reqwest::Client::new();
    let mut request = client.get(MODEL_URL);
    if downloaded > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={downloaded}-"));
    }
    let response = request
        .send()
        .await
        .map_err(|e| format!("download request failed: {e}"))?;

    let status = response.status();
    let append = if status == reqwest::StatusCode::PARTIAL_CONTENT && downloaded > 0 {
        true
    } else if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && downloaded >= MODEL_SIZE_BYTES
    {
        // Server says the range starts past EOF: the .part is already the
        // full file — skip straight to verification.
        return verify_and_finalize(app, &part, &final_path).await;
    } else if status == reqwest::StatusCode::OK {
        // Server ignored our Range (or there is nothing to resume): restart.
        downloaded = 0;
        false
    } else {
        return Err(format!("download failed: HTTP {status}"));
    };

    let total = downloaded + response.content_length().unwrap_or(MODEL_SIZE_BYTES - downloaded);

    use tokio::io::AsyncWriteExt;
    let file = if append {
        tokio::fs::OpenOptions::new().append(true).open(&part).await
    } else {
        tokio::fs::File::create(&part).await
    }
    .map_err(|e| format!("failed to open {}: {e}", part.display()))?;
    let mut file = file;

    let mut stream = response.bytes_stream();
    let mut last_emit_bytes = 0u64;
    let mut last_emit_time = Instant::now();
    emit_progress(app, downloaded, total, "downloading", None);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("download stream failed: {e}"))?;
        // Cancellation: checked between chunks so the .part stays resumable.
        if maia_cancel_requested(app) {
            let _ = file.flush().await;
            return Err("download cancelled".to_string());
        }
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("failed to write {}: {e}", part.display()))?;
        downloaded += chunk.len() as u64;
        // Throttle: ~10 events/sec or 256 KiB deltas, whichever hits first.
        if downloaded - last_emit_bytes >= 256 * 1024
            || last_emit_time.elapsed() >= Duration::from_millis(100)
        {
            emit_progress(app, downloaded, total, "downloading", None);
            last_emit_bytes = downloaded;
            last_emit_time = Instant::now();
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("failed to flush {}: {e}", part.display()))?;
    drop(file);
    emit_progress(app, downloaded, total, "downloading", None);

    verify_and_finalize(app, &part, &final_path).await
}

/// Check the cancellation flag without needing the manager passed through
/// every helper. The flag lives in app state.
fn maia_cancel_requested(app: &AppHandle) -> bool {
    app.state::<MaiaManager>()
        .cancel_download
        .load(Ordering::SeqCst)
}

async fn verify_and_finalize(app: &AppHandle, part: &Path, final_path: &Path) -> Result<(), String> {
    emit_progress(app, MODEL_SIZE_BYTES, MODEL_SIZE_BYTES, "verifying", None);

    let size = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if size != MODEL_SIZE_BYTES {
        return Err(format!(
            "size mismatch: got {size} bytes, expected {MODEL_SIZE_BYTES}"
        ));
    }

    let hash = {
        let part = part.to_path_buf();
        tokio::task::spawn_blocking(move || sha256_file(&part))
            .await
            .map_err(|e| format!("hash task failed: {e}"))??
    };
    if hash != MODEL_SHA256 {
        return Err(format!("sha256 mismatch: got {hash}, expected {MODEL_SHA256}"));
    }

    // Never leave a partial file at the final path: rename only after both
    // checks pass. Remove a stale final file first (rename won't overwrite
    // on Windows).
    if final_path.exists() {
        tokio::fs::remove_file(final_path)
            .await
            .map_err(|e| format!("failed to remove stale {}: {e}", final_path.display()))?;
    }
    tokio::fs::rename(part, final_path)
        .await
        .map_err(|e| format!("failed to move model into place: {e}"))?;
    emit_progress(app, MODEL_SIZE_BYTES, MODEL_SIZE_BYTES, "done", None);
    Ok(())
}

/// Verify a model file's size and SHA-256 (§2.1). Called both after download
/// and before every session build, so a file corrupted on disk after the
/// download is detected and never loaded (§10.11).
fn verify_model_file(path: &Path) -> Result<(), String> {
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size != MODEL_SIZE_BYTES {
        return Err(format!(
            "model file failed verification (size mismatch: got {size} bytes, expected {MODEL_SIZE_BYTES}) — delete and re-download it"
        ));
    }
    let hash = sha256_file(path)?;
    if hash != MODEL_SHA256 {
        return Err(format!(
            "model file failed verification (sha256 mismatch) — delete and re-download it"
        ));
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Request cancellation of the in-flight download. The .part file is kept
/// so a later `maia_download` resumes where it stopped.
#[tauri::command]
pub async fn maia_cancel_download(state: tauri::State<'_, MaiaManager>) -> Result<(), String> {
    if !state.lock().downloading {
        return Err("no download in progress".to_string());
    }
    state.cancel_download.store(true, Ordering::SeqCst);
    Ok(())
}

/// Delete the downloaded model (and any .part), drop the session and reset
/// all state.
#[tauri::command]
pub async fn maia_delete_model(
    app: AppHandle,
    state: tauri::State<'_, MaiaManager>,
) -> Result<(), String> {
    if state.lock().downloading {
        return Err("download in progress; cancel it first".to_string());
    }
    {
        let mut st = state.lock();
        st.session = None;
        st.active_device = None;
        st.fallback_reason = None;
        st.load_state = LoadState::Unloaded;
        st.error = None;
    }
    for path in [model_path(&app)?, part_path(&app)?] {
        if path.exists() {
            tokio::fs::remove_file(&path)
                .await
                .map_err(|e| format!("failed to delete {}: {e}", path.display()))?;
        }
    }
    Ok(())
}

/// Change the device setting ("auto" | "cuda" | "cpu"). Drops the current
/// session so the next use re-initializes on the new device.
/// (Deviation from the Phase-2 brief: takes AppHandle and returns
/// Result<MaiaStatus, String> — the status payload needs the model path, and
/// an invalid device string must be an error.)
#[tauri::command]
pub async fn maia_set_device(
    app: AppHandle,
    state: tauri::State<'_, MaiaManager>,
    device: String,
) -> Result<MaiaStatus, String> {
    let setting = DeviceSetting::parse(&device)?;
    {
        let mut st = state.lock();
        st.device_setting = setting;
        st.session = None;
        st.active_device = None;
        st.fallback_reason = None;
        st.load_state = LoadState::Unloaded;
        st.error = None;
    }
    maia_status(app, state).await
}

/// Full Maia pipeline: mirror-if-black -> encode -> infer -> mask illegal
/// moves -> temperature select -> un-mirror -> UCI.
#[tauri::command]
pub async fn maia_move(
    app: AppHandle,
    state: tauri::State<'_, MaiaManager>,
    fen: String,
    player_elo: i32,
    opponent_elo: i32,
    temperature: f64,
) -> Result<String, String> {
    ensure_session(&app, &state).await?;

    let (pos, mirrored) = prepare_position(&fen)?;
    let boards = encode_board(&pos);
    let legal = legal_moves_indexed(&pos);
    if legal.is_empty() {
        return Err("position has no legal moves".to_string());
    }
    let elo_self = elo_category(player_elo);
    let elo_oppo = elo_category(opponent_elo);

    let mgr = state.inner().clone();
    let logits = tokio::task::spawn_blocking(move || -> Result<Vec<f32>, String> {
        let mut st = mgr.lock();
        let session = st
            .session
            .as_mut()
            .ok_or_else(|| "Maia session not loaded".to_string())?;
        infer_logits(session, boards, elo_self, elo_oppo)
    })
    .await
    .map_err(|e| format!("inference task failed: {e}"))??;

    let uci_model_space = select_move(&legal, &logits, temperature)?;
    Ok(if mirrored {
        mirror_move(&uci_model_space)
    } else {
        uci_model_space
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_fen(fen: &str) -> (Vec<f32>, Chess, bool) {
        let (pos, mirrored) = prepare_position(fen).expect("test FEN must parse");
        (encode_board(&pos), pos, mirrored)
    }

    fn channel(tensor: &[f32], ch: usize) -> &[f32] {
        &tensor[ch * 64..(ch + 1) * 64]
    }

    fn ones_at(tensor: &[f32], ch: usize) -> Vec<usize> {
        channel(tensor, ch)
            .iter()
            .enumerate()
            .filter(|(_, v)| **v == 1.0)
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn elo_bucket_boundaries() {
        assert_eq!(elo_category(1099), 0);
        assert_eq!(elo_category(1100), 1);
        assert_eq!(elo_category(1500), 5);
        assert_eq!(elo_category(1999), 9);
        assert_eq!(elo_category(2000), 10);
        assert_eq!(elo_category(3000), 10);
    }

    #[test]
    fn move_table_shape() {
        let table = move_table();
        assert_eq!(table.index_to_uci.len(), 1880);
        assert_eq!(table.uci_to_index.len(), 1880);
        assert_eq!(table.index_to_uci[0], "a1h8");
        assert_eq!(table.index_to_uci[1879], "h7g8n");
        let unique: std::collections::HashSet<&String> = table.index_to_uci.iter().collect();
        assert_eq!(unique.len(), 1880);
    }

    #[test]
    fn encode_startpos() {
        let (tensor, _, mirrored) = encode_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        assert!(!mirrored);
        // Channel 0: white pawns — exactly 8 ones, all on row 1 (rank 2).
        let pawns = ones_at(&tensor, 0);
        assert_eq!(pawns.len(), 8);
        assert!(pawns.iter().all(|&i| i / 8 == 1));
        // Channel 11: black king — single 1 at e8 = (row 7, col 4).
        assert_eq!(ones_at(&tensor, 11), vec![7 * 8 + 4]);
        // Channel 12: all ones (White to move).
        assert!(channel(&tensor, 12).iter().all(|&v| v == 1.0));
        // Channels 13-16: all castling rights present.
        for ch in 13..=16 {
            assert!(channel(&tensor, ch).iter().all(|&v| v == 1.0), "channel {ch}");
        }
        // Channel 17: no en-passant square.
        assert!(channel(&tensor, 17).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn mirroring_black_to_move_matches_explicit_mirror() {
        // Asymmetric position: lone kings, Black to move. (Note: the
        // adjacent-kings FEN from the Phase-2 brief, "8/8/8/8/8/8/4k3/4K3
        // b - -", is rejected by shakmaty as an illegal position — kings may
        // not touch — so this test uses a legal asymmetric position.)
        let fen = "8/8/8/4k3/8/8/8/4K3 b - - 0 1";
        let (tensor, pos, mirrored) = encode_fen(fen);
        assert!(mirrored);
        // After mirroring, Black to move became White to move.
        assert_eq!(pos.turn(), Color::White);
        assert!(channel(&tensor, 12).iter().all(|&v| v == 1.0));
        // The black king on e5 mirrors to e4 and becomes the "white king"
        // (channel 5); the white king on e1 mirrors to e8 as the "black
        // king" (channel 11). e4 = (row 3, col 4), e8 = (row 7, col 4).
        assert_eq!(ones_at(&tensor, 5), vec![3 * 8 + 4]);
        assert_eq!(ones_at(&tensor, 11), vec![7 * 8 + 4]);

        // Encoding the black-to-move FEN must equal encoding the explicitly
        // mirrored position (kings swapped and flipped, White to move).
        let mirrored_fen = "4k3/8/8/8/4K3/8/8/8 w - - 0 1";
        let (explicit, _, explicit_mirrored) = encode_fen(mirrored_fen);
        assert!(!explicit_mirrored);
        assert_eq!(tensor, explicit);
    }

    #[test]
    fn mirror_move_roundtrip() {
        // Mirrored-space "e7e5" un-mirrors to the real "e2e4".
        assert_eq!(mirror_move("e7e5"), "e2e4");
        assert_eq!(mirror_move("e2e4"), "e7e5");
        assert_eq!(mirror_move("a2a1q"), "a7a8q");
        assert_eq!(mirror_move("a7a8q"), "a2a1q");
        // Files are unchanged by the flip.
        assert_eq!(mirror_move("g1f3"), "g8f6");
    }

    #[test]
    fn castling_channels_partial_rights() {
        // Only White queenside and Black kingside remain (rooks must be on
        // their home squares for shakmaty to accept the rights).
        let (tensor, _, _) = encode_fen("r3k2r/8/8/8/8/8/8/R3K3 w Qk - 0 1");
        assert!(channel(&tensor, 13).iter().all(|&v| v == 0.0)); // WK
        assert!(channel(&tensor, 14).iter().all(|&v| v == 1.0)); // WQ
        assert!(channel(&tensor, 15).iter().all(|&v| v == 1.0)); // BK
        assert!(channel(&tensor, 16).iter().all(|&v| v == 0.0)); // BQ
    }

    #[test]
    fn castling_channels_none() {
        let (tensor, _, _) = encode_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
        for ch in 13..=16 {
            assert!(channel(&tensor, ch).iter().all(|&v| v == 0.0), "channel {ch}");
        }
    }

    #[test]
    fn en_passant_channel() {
        // EP target d6 = (row 5, col 3), White to move — no mirroring.
        let (tensor, _, mirrored) = encode_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
        assert!(!mirrored);
        assert_eq!(ones_at(&tensor, 17), vec![5 * 8 + 3]);

        // Black to move with EP target d3 (white pawn just pushed d2-d4,
        // so it sits on d4): mirrored -> White to move, target flips to
        // d6 = (row 5, col 3).
        let (tensor, _, mirrored) = encode_fen("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1");
        assert!(mirrored);
        assert_eq!(ones_at(&tensor, 17), vec![5 * 8 + 3]);
    }

    #[test]
    fn mirrored_legal_moves_unmirror_to_real_moves() {
        // Black to move in startpos: legal moves computed in mirrored space
        // must un-mirror to exactly Black's 20 opening moves.
        let (pos, mirrored) =
            prepare_position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert!(mirrored);
        let legal = legal_moves_indexed(&pos);
        assert_eq!(legal.len(), 20);
        let unmirror: Vec<String> = legal.iter().map(|(u, _)| mirror_move(u)).collect();
        assert!(unmirror.contains(&"e7e5".to_string()));
        assert!(unmirror.contains(&"g8f6".to_string()));
        // Every un-mirrored move must start on Black's ranks (7 or 8).
        assert!(unmirror
            .iter()
            .all(|u| u.as_bytes()[1] == b'7' || u.as_bytes()[1] == b'8'));
    }

    // -----------------------------------------------------------------------
    // Model-dependent tests (ignored by default). Set MAIA_TEST_MODEL to the
    // path of a verified maia_rapid.onnx to run them.
    // -----------------------------------------------------------------------

    fn test_model_path() -> Option<PathBuf> {
        std::env::var("MAIA_TEST_MODEL").ok().map(PathBuf::from).and_then(|p| {
            if p.exists() {
                Some(p)
            } else {
                eprintln!("MAIA_TEST_MODEL set but {} does not exist; skipping", p.display());
                None
            }
        })
    }

    /// Masked softmax over legal moves: returns (uci, probability) for every
    /// legal move, aligned with `legal`.
    fn policy_probabilities(legal: &[(String, u32)], logits: &[f32]) -> Vec<(String, f64)> {
        let max = legal
            .iter()
            .map(|(_, i)| logits[*i as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = legal
            .iter()
            .map(|(_, i)| ((logits[*i as usize] - max) as f64).exp())
            .collect();
        let sum: f64 = exps.iter().sum();
        legal
            .iter()
            .zip(exps)
            .map(|((uci, _), e)| (uci.clone(), e / sum))
            .collect()
    }

    fn masked_probs(logits: &[f32], legal: &[(String, u32)]) -> Vec<f64> {
        policy_probabilities(legal, logits)
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }

    fn argmax(legal: &[(String, u32)], logits: &[f32]) -> String {
        select_move(legal, logits, 0.0).unwrap()
    }

    /// Diagnostic probe (CUDA repair, Workstream B): print the FULL CUDA
    /// fallback reason without running the model. Run with:
    ///   MAIA_TEST_MODEL=<path> cargo test cuda_diagnostic -- --ignored --nocapture
    #[test]
    #[ignore]
    fn cuda_diagnostic() {
        let Some(path) = test_model_path() else { return };
        let (_session, device, fallback) = build_session(&path, DeviceSetting::Cuda).unwrap();
        eprintln!("CUDA diagnostic: device={device}");
        match fallback {
            Some(reason) => eprintln!("FULL CUDA FALLBACK REASON:\n{reason}"),
            None => eprintln!("CUDA session built successfully — no fallback"),
        }
    }

    /// CUDA repair verification: time Maia inference on CPU vs CUDA.
    #[test]
    #[ignore]
    fn cuda_speed_probe() {
        let Some(path) = test_model_path() else { return };
        let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
        let (pos, _) = prepare_position(fen).unwrap();
        let boards = encode_board(&pos);
        for setting in [DeviceSetting::Cpu, DeviceSetting::Cuda] {
            let (mut session, device, fallback) = build_session(&path, setting).unwrap();
            // warmup
            for _ in 0..10 {
                let _ = infer_logits(&mut session, boards.clone(), 5, 5).unwrap();
            }
            let t0 = std::time::Instant::now();
            let n = 100;
            for _ in 0..n {
                let _ = infer_logits(&mut session, boards.clone(), 5, 5).unwrap();
            }
            let per = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
            eprintln!("speed probe [{device} setting={setting:?} fallback={fallback:?}]: {per:.2} ms/inference over {n} runs");
        }
    }

    #[test]
    #[ignore]
    fn model_canary() {
        let Some(path) = test_model_path() else { return };
        let (mut session, device, _) = build_session(&path, DeviceSetting::Cpu).unwrap();
        eprintln!("test session on {device}");

        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "8/8/8/4k3/8/8/8/4K3 b - - 0 1",
        ];
        for fen in fens {
            let (pos, _) = prepare_position(fen).unwrap();
            let boards = encode_board(&pos);
            let legal = legal_moves_indexed(&pos);
            let logits = infer_logits(&mut session, boards, 5, 5).unwrap();
            let probs = masked_probs(&logits, &legal);
            let sum: f64 = probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "masked policy sums to {sum} for {fen}");
        }

        // 1100 vs 1900 argmax must disagree on at least 1 of 10 positions.
        let diverse = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/8/PPPP1PPP/RNBQK2R w KQkq - 3 3",
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "rnbqkb1r/pp1ppppp/5n2/2pP4/8/8/PPP1PPPP/RNBQKBNR w KQkq - 0 3",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 3 3",
            "rnb1kbnr/pp1ppppp/8/q1p5/3P4/8/PPP1PPPP/RNBQKB1R w KQkq - 0 3",
            "r1bqk2r/pp1nbppp/2p1pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQK2R w KQkq - 0 7",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "r1bq1rk1/pp1ppppp/2n2n2/8/3PP3/2N2N2/PPP2PPP/R1BQKB1R b KQ - 0 5",
        ];
        let mut disagreements = 0;
        for fen in diverse {
            let (pos, _) = prepare_position(fen).unwrap();
            let boards = encode_board(&pos);
            let legal = legal_moves_indexed(&pos);
            let logits_1100 = infer_logits(&mut session, boards.clone(), 0, 0).unwrap();
            let logits_1900 = infer_logits(&mut session, boards, 9, 9).unwrap();
            if argmax(&legal, &logits_1100) != argmax(&legal, &logits_1900) {
                disagreements += 1;
            }
        }
        assert!(disagreements >= 1, "1100 and 1900 argmax agreed everywhere");
    }

    #[test]
    #[ignore]
    fn model_speed() {
        let Some(path) = test_model_path() else { return };
        let (mut session, _, _) = build_session(&path, DeviceSetting::Cpu).unwrap();
        let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
        let (pos, _) = prepare_position(fen).unwrap();
        let boards = encode_board(&pos);
        let mut times = Vec::new();
        for _ in 0..5 {
            let started = Instant::now();
            infer_logits(&mut session, boards.clone(), 5, 5).unwrap();
            times.push(started.elapsed().as_millis());
        }
        let mean = times.iter().sum::<u128>() as f64 / times.len() as f64;
        eprintln!("maia speed: {times:?} ms, mean {mean:.1} ms");
    }

    // -----------------------------------------------------------------------
    // §2.6.2 strength-ordering validation
    // -----------------------------------------------------------------------

    /// 100 FENs sampled from real master games (Carlsen.pgn, plies 24-70).
    const VALIDATION_FENS: &str = include_str!("../resources/maia/validation_fens.txt");

    /// Minimal hand-rolled UCI driver for the bundled Stockfish, used only by
    /// the validation harness. One process is reused across all positions.
    struct Stockfish {
        child: std::process::Child,
        stdin: std::process::ChildStdin,
        reader: std::io::BufReader<std::process::ChildStdout>,
    }

    impl Stockfish {
        fn spawn() -> Stockfish {
            use std::io::BufReader;
            use std::process::{Command, Stdio};
            let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("resources/engines");
            let path = ["stockfish", "stockfish.exe"]
                .iter()
                .map(|n| base.join(n))
                .find(|p| p.is_file())
                .unwrap_or_else(|| base.join("stockfish"));
            assert!(path.exists(), "Stockfish not found at {}", path.display());
            let mut cmd = Command::new(&path);
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            let mut child = cmd.spawn().expect("failed to spawn Stockfish");
            let stdin = child.stdin.take().expect("no stdin");
            let stdout = child.stdout.take().expect("no stdout");
            let mut sf = Stockfish {
                child,
                stdin,
                reader: BufReader::new(stdout),
            };
            sf.send("uci");
            sf.wait_for(|l| l == "uciok");
            sf.send("isready");
            sf.wait_for(|l| l == "readyok");
            sf
        }

        fn send(&mut self, line: &str) {
            use std::io::Write;
            writeln!(self.stdin, "{line}")
                .and_then(|_| self.stdin.flush())
                .expect("failed to write to Stockfish stdin");
        }

        fn wait_for(&mut self, pred: impl Fn(&str) -> bool) -> String {
            use std::io::BufRead;
            loop {
                let mut line = String::new();
                if self.reader.read_line(&mut line).expect("Stockfish stdout died") == 0 {
                    panic!("Stockfish closed stdout");
                }
                let line = line.trim();
                if pred(line) {
                    return line.to_string();
                }
            }
        }

        /// Stockfish's top move for `fen` at the given depth.
        fn bestmove(&mut self, fen: &str, depth: u32) -> String {
            self.send("ucinewgame");
            self.send(&format!("position fen {fen}"));
            self.send(&format!("go depth {depth}"));
            let line = self.wait_for(|l| l.starts_with("bestmove"));
            line.split_whitespace()
                .nth(1)
                .expect("bestmove line without move")
                .to_string()
        }
    }

    impl Drop for Stockfish {
        fn drop(&mut self) {
            self.send("quit");
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    /// §2.6.2: Maia's agreement with Stockfish (depth 15) must be STRICTLY
    /// increasing in the target elo: agree(1100) < agree(1500) < agree(1900).
    #[test]
    #[ignore]
    fn model_strength_ordering() {
        let Some(path) = test_model_path() else { return };
        // Auto device: exercises the real CUDA-with-CPU-fallback path.
        let (mut session, device, fallback) = build_session(&path, DeviceSetting::Auto).unwrap();
        eprintln!("strength ordering: Maia session on {device} (fallback: {fallback:?})");

        let mut sf = Stockfish::spawn();
        let elos = [1100i32, 1500, 1900];
        let mut agree = [0usize; 3];
        let mut total = 0usize;

        for fen in VALIDATION_FENS.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let sf_move = sf.bestmove(fen, 15);
            let (pos, mirrored) = prepare_position(fen).expect("validation FEN must parse");
            let boards = encode_board(&pos);
            let legal = legal_moves_indexed(&pos);
            for (i, elo) in elos.iter().enumerate() {
                let cat = elo_category(*elo);
                let logits = infer_logits(&mut session, boards.clone(), cat, cat).unwrap();
                let maia_move = select_move(&legal, &logits, 0.0).unwrap();
                // select_move works in model (mirrored) space; convert back
                // to real coordinates before comparing with Stockfish.
                let maia_move = if mirrored { mirror_move(&maia_move) } else { maia_move };
                if maia_move == sf_move {
                    agree[i] += 1;
                }
            }
            total += 1;
        }
        assert_eq!(total, 100, "expected 100 validation FENs, got {total}");

        let pct: Vec<f64> = agree
            .iter()
            .map(|&a| 100.0 * a as f64 / total as f64)
            .collect();
        eprintln!("=== §2.6.2 strength ordering (n={total}, Stockfish depth 15) ===");
        for (elo, (a, p)) in elos.iter().zip(agree.iter().zip(pct.iter())) {
            eprintln!("elo {elo}: agreement {a}/{total} = {p:.1}%");
        }
        assert!(
            pct[0] < pct[1] && pct[1] < pct[2],
            "strength ordering violated: 1100={:.1}% 1500={:.1}% 1900={:.1}% (must be strictly increasing)",
            pct[0],
            pct[1],
            pct[2]
        );
    }

    /// §2.6.2 supplementary evidence: resolution-invariant soft metrics over
    /// the same 100 FENs. (a) mean probability Maia's masked policy assigns
    /// to the Stockfish best move; (b) top-3 agreement (SF move within
    /// Maia's top 3 by probability). Print-only — the hard criterion lives in
    /// `model_strength_ordering`, which is unchanged.
    #[test]
    #[ignore]
    fn model_strength_ordering_soft() {
        let Some(path) = test_model_path() else { return };
        let (mut session, device, _) = build_session(&path, DeviceSetting::Auto).unwrap();
        eprintln!("soft ordering: Maia session on {device}");

        let mut sf = Stockfish::spawn();
        let elos = [1100i32, 1500, 1900];
        let mut prob_sum = [0.0f64; 3];
        let mut top3_hits = [0usize; 3];
        let mut total = 0usize;

        let fens: Vec<&str> = VALIDATION_FENS
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();

        for fen in &fens {
            let sf_move = sf.bestmove(fen, 15);
            let (pos, mirrored) = prepare_position(fen).expect("validation FEN must parse");
            let boards = encode_board(&pos);
            let legal = legal_moves_indexed(&pos);
            for (i, elo) in elos.iter().enumerate() {
                let cat = elo_category(*elo);
                let logits = infer_logits(&mut session, boards.clone(), cat, cat).unwrap();
                let mut probs = policy_probabilities(&legal, &logits);
                // policy_probabilities works in model (mirrored) space;
                // convert move strings back to real coordinates before
                // comparing with Stockfish.
                if mirrored {
                    for (u, _) in probs.iter_mut() {
                        *u = mirror_move(u);
                    }
                }
                // Descending by probability: rank 0 is Maia's top move.
                probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                match probs.iter().position(|(u, _)| *u == sf_move) {
                    Some(rank) => {
                        prob_sum[i] += probs[rank].1;
                        if rank < 3 {
                            top3_hits[i] += 1;
                        }
                    }
                    None => {
                        eprintln!("note: SF move {sf_move} not in Maia move table for {fen}");
                    }
                }
            }
            total += 1;
        }
        assert_eq!(total, 100, "expected 100 validation FENs, got {total}");

        eprintln!("=== §2.6.2 soft metrics (n={total}, Stockfish depth 15) ===");
        for (i, elo) in elos.iter().enumerate() {
            let mean_prob = prob_sum[i] / total as f64;
            let top3 = 100.0 * top3_hits[i] as f64 / total as f64;
            eprintln!(
                "elo {elo}: mean P(SF move) = {mean_prob:.4}, top-3 agreement = {top3:.1}%"
            );
        }

        // Sanity check on the Elo wiring: top-3 at 1100 vs 1900 for 3
        // sample positions, so a human can eyeball that the distributions
        // differ meaningfully.
        for fen in fens.iter().take(3) {
            let (pos, mirrored) = prepare_position(fen).unwrap();
            let boards = encode_board(&pos);
            let legal = legal_moves_indexed(&pos);
            eprintln!("--- sample: {fen}");
            for elo in [1100i32, 1900] {
                let cat = elo_category(elo);
                let logits = infer_logits(&mut session, boards.clone(), cat, cat).unwrap();
                let mut probs = policy_probabilities(&legal, &logits);
                if mirrored {
                    for (u, _) in probs.iter_mut() {
                        *u = mirror_move(u);
                    }
                }
                probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let top3: Vec<String> = probs
                    .iter()
                    .take(3)
                    .map(|(u, p)| format!("{u} {p:.3}"))
                    .collect();
                eprintln!("  elo {elo} top-3: {}", top3.join(", "));
            }
        }
    }
}
