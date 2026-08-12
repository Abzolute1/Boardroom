//! Time-model module: loads a small ONNX network that predicts how long a
//! human of a given Elo bracket thinks on a move, and samples raw think
//! times from its 10-quantile output (piecewise-linear interpolation of the
//! learned quantile function — see training/config.py for why the quantile
//! head replaced the original log-normal one).
//!
//! The model is produced by a separate Python training pipeline and copied
//! into `{app_data_dir}/models/` via `time_model_install`. Absence of the
//! model is a NORMAL condition (feature flag): every command works without
//! it, and `time_model_sample` returns Err("time model not installed") so
//! callers can fall back.
//!
//! Two model versions are supported side by side, sharing the SAME output
//! contract (`quantiles` float32 [1, 10], strictly increasing think seconds
//! on the QUANTILE_GRID below); only the input width differs:
//! - v1 `time_model.onnx`:    input `features` float32 [1, 16]
//!   (see `feature_vector` for the layout)
//! - v2 `time_model_v2.onnx`: input `features` float32 [1, 18] — v1's 16
//!   features plus normalized eval and eval swing (see `feature_vector_v2`)
//! - v3 `time_model_v3.onnx`: same 18-dim input contract as v2 (blank-slate
//!   retrain on 2026-06 data, 2x-width capacity variant — wider hidden
//!   layers are invisible to the runtime: same `features`/`quantiles`
//!   tensors)
//!
//! Session management mirrors maia.rs: DeviceSetting Auto/Cuda/Cpu, CUDA EP
//! with CPU fallback (reason recorded), lazy session under Arc<Mutex<...>>,
//! inference on `spawn_blocking`. v1 and v2 sessions are kept independently;
//! the device setting is shared.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

/// Repo-relative path of the training pipeline's v1 export, copied into the
/// app data dir by `time_model_install`.
const REPO_MODEL_REL: &str = "training/output/time_model.onnx";

/// Repo-relative path of the v2 export (18-dim input, same output contract),
/// copied opportunistically by `time_model_install` when present.
const REPO_MODEL_REL_V2: &str = "training/output/time_model_v2.onnx";

/// Repo-relative path of the v3 export (2026-06 retrain, 2x-width capacity
/// variant — same 18-dim input contract as v2). Installed under the
/// versioned name `time_model_v3.onnx`.
const REPO_MODEL_REL_V3: &str = "training/output/time_model_v3_wide.onnx";

/// Returned by `time_model_sample` when no model is installed; callers key
/// their fallback logic off this exact string.
const NOT_INSTALLED: &str = "time model not installed";

// ---------------------------------------------------------------------------
// Device setting
// ---------------------------------------------------------------------------

/// Requested inference device. Serializes as "auto" | "cuda" | "cpu" so the
/// TS side passes/receives plain lowercase strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceSetting {
    Auto,
    Cuda,
    Cpu,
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

/// Which ONNX model a session/path belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelVersion {
    V1,
    V2,
    V3,
}

/// Per-version session state. v1 and v2 sessions live independently; the
/// device setting is shared at the manager level.
struct VersionState {
    session: Option<Session>,
    /// "cuda" | "cpu" once the session is live.
    active_device: Option<String>,
    /// Why CUDA was not used when the setting asked for it.
    fallback_reason: Option<String>,
    load_state: LoadState,
    error: Option<String>,
}

impl Default for VersionState {
    fn default() -> Self {
        VersionState {
            session: None,
            active_device: None,
            fallback_reason: None,
            load_state: LoadState::Unloaded,
            error: None,
        }
    }
}

impl VersionState {
    /// Drop the session and reset to Unloaded (device change / install /
    /// delete all funnel through this).
    fn reset(&mut self) {
        *self = VersionState::default();
    }
}

struct TimeModelState {
    v1: VersionState,
    v2: VersionState,
    v3: VersionState,
    device_setting: DeviceSetting,
}

impl Default for TimeModelState {
    fn default() -> Self {
        TimeModelState {
            v1: VersionState::default(),
            v2: VersionState::default(),
            v3: VersionState::default(),
            device_setting: DeviceSetting::Auto,
        }
    }
}

impl TimeModelState {
    fn version(&self, v: ModelVersion) -> &VersionState {
        match v {
            ModelVersion::V1 => &self.v1,
            ModelVersion::V2 => &self.v2,
            ModelVersion::V3 => &self.v3,
        }
    }

    fn version_mut(&mut self, v: ModelVersion) -> &mut VersionState {
        match v {
            ModelVersion::V1 => &mut self.v1,
            ModelVersion::V2 => &mut self.v2,
            ModelVersion::V3 => &mut self.v3,
        }
    }
}

/// Tauri-managed time-model state. Cloneable so inference work can move into
/// `spawn_blocking` tasks.
#[derive(Clone)]
pub struct TimeModelManager {
    state: Arc<Mutex<TimeModelState>>,
}

impl Default for TimeModelManager {
    fn default() -> Self {
        TimeModelManager {
            state: Arc::new(Mutex::new(TimeModelState::default())),
        }
    }
}

impl TimeModelManager {
    fn lock(&self) -> std::sync::MutexGuard<'_, TimeModelState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// Which model version would serve `time_model_sample` (v3 preferred).
/// Serializes as "v1" | "v2" | "v3".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ActiveVersion {
    V1,
    V2,
    V3,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TimeModelStatus {
    /// Any model file present (v1/v2/v3) — the feature-flag signal callers
    /// use to decide whether the model path is available at all.
    pub present: bool,
    /// v1 model file size in bytes.
    pub size_bytes: Option<u64>,
    pub v1_present: bool,
    pub v2_present: bool,
    pub v3_present: bool,
    /// "v3" when installed (preferred), else "v2", else "v1", else null.
    pub active_version: Option<ActiveVersion>,
    /// The requested device setting.
    pub device: DeviceSetting,
    /// "cuda" | "cpu" — the provider actually in use, once loaded.
    pub active_device: Option<String>,
    pub fallback_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SampleContext {
    /// Elo bracket 0..=7 (600-1000, 1000-1200, ..., 2200+); clamped if >= 8.
    pub bracket: u8,
    pub initial_clock_s: f64,
    pub clock_remaining_s: f64,
    pub increment_s: f64,
    pub move_number: u32,
    pub legal_moves: u32,
    pub pieces: u32,
    pub in_check: bool,
    pub captures: u32,
    /// Per-game latent pace factor (g = exp(sigma_pace * z), sampled once per
    /// game by the caller — see training/fit_pace_sigma.py). Multiplies the
    /// sampled think time. None = 1.0 (no adjustment).
    pub pace_factor: Option<f64>,
    /// White-relative eval in centipawns (v2 feature [16]; clamped to
    /// ±1000 and divided by 1000.0). Required (with `eval_swing_cp`) for the
    /// v2 model to be selected; ignored by v1.
    pub eval_cp_normalized: Option<f64>,
    /// White-relative eval swing across the previous move in centipawns
    /// (v2 feature [17]; clamped to ±2000 and divided by 1000.0).
    pub eval_swing_cp: Option<f64>,
}

fn model_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("failed to resolve app data dir: {e}"))?
        .join("models");
    Ok(dir)
}

fn model_path_for(app: &AppHandle, version: ModelVersion) -> Result<PathBuf, String> {
    let name = match version {
        ModelVersion::V1 => "time_model.onnx",
        ModelVersion::V2 => "time_model_v2.onnx",
        ModelVersion::V3 => "time_model_v3.onnx",
    };
    Ok(model_dir(app)?.join(name))
}

fn model_path(app: &AppHandle) -> Result<PathBuf, String> {
    model_path_for(app, ModelVersion::V1)
}

fn model_path_v2(app: &AppHandle) -> Result<PathBuf, String> {
    model_path_for(app, ModelVersion::V2)
}

fn model_path_v3(app: &AppHandle) -> Result<PathBuf, String> {
    model_path_for(app, ModelVersion::V3)
}

/// (present, size_bytes) for a model file on disk. Absence is normal and
/// never an error.
fn file_info(path: &Path) -> (bool, Option<u64>) {
    match std::fs::metadata(path) {
        Ok(meta) => (true, Some(meta.len())),
        Err(_) => (false, None),
    }
}

/// Build a session on the requested device. Auto/CUDA tries the CUDA EP with
/// `error_on_failure` so a missing GPU/driver is a hard, detectable error;
/// on failure the error is logged and a CPU session is built instead, with
/// the reason recorded.
fn build_session(
    path: &Path,
    setting: DeviceSetting,
) -> Result<(Session, &'static str, Option<String>), String> {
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
                    eprintln!("timemodel: CUDA unavailable ({e}); falling back to CPU");
                    if setting == DeviceSetting::Cuda {
                        // Explicit CUDA request: still fall back, but surface why.
                        eprintln!("timemodel: device setting is 'cuda' — using CPU until changed");
                    }
                    let session = cpu_session(path)?;
                    Ok((session, "cpu", Some(e)))
                }
            }
        }
    }
}

/// Ensure the session for `version` is resident, building it lazily on first
/// use. Same Ready/Build/Wait shape as maia.rs `ensure_session`.
async fn ensure_session(
    app: &AppHandle,
    mgr: &TimeModelManager,
    version: ModelVersion,
) -> Result<(), String> {
    let path = model_path_for(app, version)?;
    if !path.exists() {
        let mut st = mgr.lock();
        st.version_mut(version).load_state = LoadState::Unloaded;
        return Err(NOT_INSTALLED.to_string());
    }

    enum Action {
        Ready,
        Build(PathBuf, DeviceSetting),
        Wait,
    }
    let action = {
        let st = mgr.lock();
        let vs = st.version(version);
        match vs.load_state {
            LoadState::Ready if vs.session.is_some() => Action::Ready,
            LoadState::Loading => Action::Wait,
            _ => Action::Build(path.clone(), st.device_setting),
        }
    };

    match action {
        Action::Ready => Ok(()),
        Action::Wait => {
            // Another task is loading; poll until it finishes.
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                let (state, err) = {
                    let st = mgr.lock();
                    let vs = st.version(version);
                    (vs.load_state, vs.error.clone())
                };
                match state {
                    LoadState::Ready => return Ok(()),
                    LoadState::Loading => {
                        if Instant::now() > deadline {
                            return Err("timed out waiting for time model load".to_string());
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                    _ => {
                        return Err(
                            err.unwrap_or_else(|| "time model failed to load".to_string())
                        )
                    }
                }
            }
        }
        Action::Build(path, setting) => {
            {
                let mut st = mgr.lock();
                let vs = st.version_mut(version);
                vs.load_state = LoadState::Loading;
                vs.error = None;
            }
            let mgr2 = mgr.clone();
            let result = tokio::task::spawn_blocking(move || build_session(&path, setting))
                .await
                .map_err(|e| format!("model load task failed: {e}"))?;
            let mut st = mgr2.lock();
            let vs = st.version_mut(version);
            match result {
                Ok((session, device, fallback)) => {
                    eprintln!("timemodel: session ready on {device}");
                    vs.session = Some(session);
                    vs.active_device = Some(device.to_string());
                    vs.fallback_reason = fallback;
                    vs.load_state = LoadState::Ready;
                    vs.error = None;
                    Ok(())
                }
                Err(e) => {
                    eprintln!("timemodel: model load failed: {e}");
                    vs.session = None;
                    vs.active_device = None;
                    vs.load_state = LoadState::Error;
                    vs.error = Some(e.clone());
                    Err(e)
                }
            }
        }
    }
}

/// Pure status assembly (split out of `status_snapshot` so tests can drive it
/// without an AppHandle). Device/fallback fields describe the active version.
fn build_status(
    v1_info: (bool, Option<u64>),
    v2_info: (bool, Option<u64>),
    v3_info: (bool, Option<u64>),
    st: &TimeModelState,
) -> TimeModelStatus {
    let (v1_present, v1_size) = v1_info;
    let (v2_present, _) = v2_info;
    let (v3_present, _) = v3_info;
    let active_version = if v3_present {
        Some(ActiveVersion::V3)
    } else if v2_present {
        Some(ActiveVersion::V2)
    } else if v1_present {
        Some(ActiveVersion::V1)
    } else {
        None
    };
    let vs = match active_version {
        Some(ActiveVersion::V3) => &st.v3,
        Some(ActiveVersion::V2) => &st.v2,
        _ => &st.v1,
    };
    TimeModelStatus {
        present: v1_present || v2_present || v3_present,
        size_bytes: v1_size,
        v1_present,
        v2_present,
        v3_present,
        active_version,
        device: st.device_setting,
        active_device: if vs.load_state == LoadState::Ready {
            vs.active_device.clone()
        } else {
            None
        },
        fallback_reason: vs.fallback_reason.clone(),
    }
}

fn status_snapshot(app: &AppHandle, mgr: &TimeModelManager) -> TimeModelStatus {
    let v1_info = match model_path(app) {
        Ok(path) => file_info(&path),
        Err(_) => (false, None),
    };
    let v2_info = match model_path_v2(app) {
        Ok(path) => file_info(&path),
        Err(_) => (false, None),
    };
    let v3_info = match model_path_v3(app) {
        Ok(path) => file_info(&path),
        Err(_) => (false, None),
    };
    let st = mgr.lock();
    build_status(v1_info, v2_info, v3_info, &st)
}

// ---------------------------------------------------------------------------
// Features / sampling
// ---------------------------------------------------------------------------

/// Pack a `SampleContext` into the model's 16-float feature vector:
/// - [0..7]: Elo bracket one-hot (bracket >= 8 is clamped to bucket 7)
/// - [8]:  ln(1 + initial_clock_s) / 8.0
/// - [9]:  ln(1 + clock_remaining_s) / 8.0
/// - [10]: increment_s / 30.0
/// - [11]: ln(1 + move_number) / 8.0
/// - [12]: legal_move_count / 64.0
/// - [13]: pieces_on_board / 64.0
/// - [14]: in_check ? 1.0 : 0.0
/// - [15]: capture_move_count / 64.0
fn feature_vector(ctx: &SampleContext) -> [f32; 16] {
    let mut f = [0.0f32; 16];
    f[(ctx.bracket as usize).min(7)] = 1.0;
    f[8] = ((1.0 + ctx.initial_clock_s).ln() / 8.0) as f32;
    f[9] = ((1.0 + ctx.clock_remaining_s).ln() / 8.0) as f32;
    f[10] = (ctx.increment_s / 30.0) as f32;
    f[11] = ((1.0 + ctx.move_number as f64).ln() / 8.0) as f32;
    f[12] = ctx.legal_moves as f32 / 64.0;
    f[13] = ctx.pieces as f32 / 64.0;
    f[14] = if ctx.in_check { 1.0 } else { 0.0 };
    f[15] = ctx.captures as f32 / 64.0;
    f
}

/// Pack a `SampleContext` into the v2 model's 18-float feature vector:
/// v1's 16 features plus
/// - [16]: clamp(eval_cp_normalized, -1000, 1000) / 1000.0   (White-relative)
/// - [17]: clamp(eval_swing_cp, -2000, 2000) / 1000.0        (delta across
///   previous move, White-relative)
/// Missing eval fields pack as 0.0 (callers only select v2 when both are
/// present, so this is a defensive default).
fn feature_vector_v2(ctx: &SampleContext) -> [f32; 18] {
    let base = feature_vector(ctx);
    let mut f = [0.0f32; 18];
    f[..16].copy_from_slice(&base);
    f[16] = (ctx.eval_cp_normalized.unwrap_or(0.0).clamp(-1000.0, 1000.0) / 1000.0) as f32;
    f[17] = (ctx.eval_swing_cp.unwrap_or(0.0).clamp(-2000.0, 2000.0) / 1000.0) as f32;
    f
}

/// The model's quantile grid (must match training/config.py QUANTILES).
const QUANTILE_GRID: [f64; 10] = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95];

/// Draw one sample from the learned quantile function: u ~ U(0,1),
/// piecewise-linear interpolation between grid points, clamped to the
/// [q05, q95] ends (no tail extrapolation — same rule as the Python
/// training/validation sampler).
fn sample_from_quantiles(qs: &[f32; 10]) -> f64 {
    let u: f64 = rand::random::<f64>();
    let grid = QUANTILE_GRID;
    if u <= grid[0] {
        return qs[0] as f64;
    }
    if u >= grid[9] {
        return qs[9] as f64;
    }
    for i in 0..9 {
        if u >= grid[i] && u <= grid[i + 1] {
            let t = (u - grid[i]) / (grid[i + 1] - grid[i]);
            return (qs[i] as f64) * (1.0 - t) + (qs[i + 1] as f64) * t;
        }
    }
    qs[9] as f64
}

/// Run one forward pass and return the 10 monotone think-time quantiles
/// (seconds). Input width comes from the feature vector (16 for v1, 18 for
/// v2). Budget: < 5 ms on CPU for these tiny (N→128→128→64→10) graphs.
fn infer_quantiles(session: &mut Session, features: Vec<f32>) -> Result<[f32; 10], String> {
    let dims = vec![1i64, features.len() as i64];
    let features_t = Tensor::from_array((dims, features))
        .map_err(|e| format!("failed to build features tensor: {e}"))?;

    let outputs = session
        .run(ort::inputs!["features" => features_t])
        .map_err(|e| format!("inference failed: {e}"))?;

    let (_, qs) = outputs["quantiles"]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("failed to read quantiles output: {e}"))?;
    if qs.len() != 10 {
        return Err(format!(
            "unexpected quantiles output size: {} (expected 10)",
            qs.len()
        ));
    }
    let mut out = [0.0f32; 10];
    out.copy_from_slice(&qs[..10]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// Current model/device state. Triggers a lazy session build for each model
/// version present but not yet loaded; load failures surface as
/// activeDevice=null + fallbackReason, never as Err.
#[tauri::command]
pub async fn time_model_status(
    app: AppHandle,
    state: tauri::State<'_, TimeModelManager>,
) -> Result<TimeModelStatus, String> {
    for version in [ModelVersion::V1, ModelVersion::V2, ModelVersion::V3] {
        let present = model_path_for(&app, version)
            .map(|p| p.exists())
            .unwrap_or(false);
        let needs_load = {
            let st = state.lock();
            present && st.version(version).load_state == LoadState::Unloaded
        };
        if needs_load {
            // Load errors are reported through the status payload, not as Err.
            let _ = ensure_session(&app, &state, version).await;
        }
    }
    Ok(status_snapshot(&app, &state))
}

/// Change the device setting. Drops both sessions so the next use
/// re-initializes on the new device (same as `maia_set_device`).
#[tauri::command]
pub async fn time_model_set_device(
    app: AppHandle,
    state: tauri::State<'_, TimeModelManager>,
    device: DeviceSetting,
) -> Result<TimeModelStatus, String> {
    {
        let mut st = state.lock();
        st.device_setting = device;
        st.v1.reset();
        st.v2.reset();
        st.v3.reset();
    }
    time_model_status(app, state).await
}

/// Delete installed model file(s) and drop their sessions. `version` is
/// "v1" | "v2" | "v3"; None deletes both. Deleting a model that isn't there
/// is a no-op, not an error.
#[tauri::command]
pub async fn time_model_delete(
    app: AppHandle,
    state: tauri::State<'_, TimeModelManager>,
    version: Option<String>,
) -> Result<(), String> {
    let versions: Vec<ModelVersion> = match version.as_deref() {
        None => vec![ModelVersion::V1, ModelVersion::V2, ModelVersion::V3],
        Some("v1") => vec![ModelVersion::V1],
        Some("v2") => vec![ModelVersion::V2],
        Some("v3") => vec![ModelVersion::V3],
        Some(other) => {
            return Err(format!(
                "invalid version \"{other}\"; expected \"v1\", \"v2\" or \"v3\""
            ))
        }
    };
    {
        let mut st = state.lock();
        for &v in &versions {
            st.version_mut(v).reset();
        }
    }
    for v in versions {
        let path = model_path_for(&app, v)?;
        if path.exists() {
            tokio::fs::remove_file(&path)
                .await
                .map_err(|e| format!("failed to delete {}: {e}", path.display()))?;
        }
    }
    Ok(())
}

/// Candidate locations of a training pipeline export (`rel` is the
/// repo-relative model path), in priority order:
/// $BOARDROOM_REPO, then relative to the current working dir, then relative
/// to the exe dir and its ancestors (up to 4 levels up).
fn repo_model_candidates(rel: &str) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(repo) = std::env::var("BOARDROOM_REPO") {
        candidates.push(PathBuf::from(repo).join(rel));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(rel));
        candidates.push(cwd.join("..").join(rel));
        candidates.push(cwd.join("../..").join(rel));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(Path::to_path_buf);
        for _ in 0..=4 {
            let Some(d) = dir else { break };
            candidates.push(d.join(rel));
            dir = d.parent().map(Path::to_path_buf);
        }
    }
    candidates
}

/// Copy `training/output/time_model.onnx` (required) and, when it exists,
/// `training/output/time_model_v2.onnx` from the repo into
/// `{app_data_dir}/models/`, then drop any existing sessions so the next
/// sample loads the fresh files. The returned status reflects what landed.
#[tauri::command]
pub async fn time_model_install(
    app: AppHandle,
    state: tauri::State<'_, TimeModelManager>,
) -> Result<TimeModelStatus, String> {
    let src = repo_model_candidates(REPO_MODEL_REL)
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| {
            "time model not found in repo (looked in $BOARDROOM_REPO, cwd and exe-dir \
             ancestors for training/output/time_model.onnx) — run the training pipeline first"
                .to_string()
        })?;

    let dir = model_dir(&app)?;
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    let dest = dir.join("time_model.onnx");
    tokio::fs::copy(&src, &dest)
        .await
        .map_err(|e| format!("failed to copy {} to {}: {e}", src.display(), dest.display()))?;
    eprintln!("timemodel: installed {} -> {}", src.display(), dest.display());

    // v2 is optional: copy it only when the training pipeline produced one.
    if let Some(src_v2) = repo_model_candidates(REPO_MODEL_REL_V2)
        .into_iter()
        .find(|p| p.exists())
    {
        let dest_v2 = dir.join("time_model_v2.onnx");
        tokio::fs::copy(&src_v2, &dest_v2).await.map_err(|e| {
            format!("failed to copy {} to {}: {e}", src_v2.display(), dest_v2.display())
        })?;
        eprintln!(
            "timemodel: installed {} -> {}",
            src_v2.display(),
            dest_v2.display()
        );
    }

    // v3 (2026-06 retrain, capacity-winning wide variant) is optional too.
    if let Some(src_v3) = repo_model_candidates(REPO_MODEL_REL_V3)
        .into_iter()
        .find(|p| p.exists())
    {
        let dest_v3 = dir.join("time_model_v3.onnx");
        tokio::fs::copy(&src_v3, &dest_v3).await.map_err(|e| {
            format!("failed to copy {} to {}: {e}", src_v3.display(), dest_v3.display())
        })?;
        eprintln!(
            "timemodel: installed {} -> {}",
            src_v3.display(),
            dest_v3.display()
        );
    }

    {
        let mut st = state.lock();
        st.v1.reset();
        st.v2.reset();
        st.v3.reset();
    }
    time_model_status(app, state).await
}

/// Which model version serves a sample request: v3 (2026-06 retrain)
/// preferred, then v2 — both need the eval features in the context;
/// otherwise v1 when installed; otherwise nothing (caller reports
/// NOT_INSTALLED).
fn select_version(
    v1_present: bool,
    v2_present: bool,
    v3_present: bool,
    ctx: &SampleContext,
) -> Option<ModelVersion> {
    let evals = ctx.eval_cp_normalized.is_some() && ctx.eval_swing_cp.is_some();
    if v3_present && evals {
        Some(ModelVersion::V3)
    } else if v2_present && evals {
        Some(ModelVersion::V2)
    } else if v1_present {
        Some(ModelVersion::V1)
    } else {
        None
    }
}

/// Sample one raw think time in seconds from the learned quantile function
/// (u ~ U(0,1), piecewise-linear interpolation, clamped to [q05, q95]).
/// NOT clamped to the remaining clock — flag/clamp logic lives in the
/// caller. Returns Err("time model not installed") when no model file is
/// present. Uses the v2 (18-dim) model when it is installed and the context
/// carries both eval features; otherwise the v1 (16-dim) model.
#[tauri::command]
pub async fn time_model_sample(
    app: AppHandle,
    state: tauri::State<'_, TimeModelManager>,
    ctx: SampleContext,
) -> Result<f64, String> {
    let v1_present = model_path(&app)?.exists();
    let v2_present = model_path_v2(&app)?.exists();
    let v3_present = model_path_v3(&app)?.exists();
    let version = select_version(v1_present, v2_present, v3_present, &ctx)
        .ok_or_else(|| NOT_INSTALLED.to_string())?;
    ensure_session(&app, &state, version).await?;

    let pace = ctx.pace_factor.unwrap_or(1.0);
    if !(pace.is_finite() && pace > 0.0) {
        return Err("paceFactor must be a positive finite number".to_string());
    }
    let features: Vec<f32> = match version {
        ModelVersion::V1 => feature_vector(&ctx).to_vec(),
        ModelVersion::V2 | ModelVersion::V3 => feature_vector_v2(&ctx).to_vec(),
    };
    let mgr = state.inner().clone();
    let quantiles = tokio::task::spawn_blocking(move || -> Result<[f32; 10], String> {
        let mut st = mgr.lock();
        let session = st
            .version_mut(version)
            .session
            .as_mut()
            .ok_or_else(|| "time model session not loaded".to_string())?;
        infer_quantiles(session, features)
    })
    .await
    .map_err(|e| format!("inference task failed: {e}"))??;

    Ok(sample_from_quantiles(&quantiles) * pace)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> SampleContext {
        SampleContext {
            bracket: 3,
            initial_clock_s: 600.0,
            clock_remaining_s: 300.0,
            increment_s: 5.0,
            move_number: 20,
            legal_moves: 30,
            pieces: 24,
            in_check: true,
            captures: 4,
            pace_factor: None,
            eval_cp_normalized: None,
            eval_swing_cp: None,
        }
    }

    #[test]
    fn feature_vector_matches_contract() {
        let f = feature_vector(&ctx());
        // One-hot bucket 3 only.
        let expected_onehot = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(f[0..8], expected_onehot);
        let ln = |x: f64| ((1.0 + x).ln() / 8.0) as f32;
        assert_eq!(f[8], ln(600.0));
        assert_eq!(f[9], ln(300.0));
        assert!((f[10] - (5.0 / 30.0) as f32).abs() < 1e-7);
        assert_eq!(f[11], ln(20.0));
        assert!((f[12] - 30.0 / 64.0).abs() < 1e-7);
        assert!((f[13] - 24.0 / 64.0).abs() < 1e-7);
        assert_eq!(f[14], 1.0);
        assert!((f[15] - 4.0 / 64.0).abs() < 1e-7);
    }

    #[test]
    fn feature_vector_clamps_out_of_range_bracket() {
        let mut c = ctx();
        c.bracket = 250;
        let f = feature_vector(&c);
        let expected_onehot = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(f[0..8], expected_onehot);
    }

    #[test]
    fn feature_vector_v2_extends_v1_with_eval_features() {
        let mut c = ctx();
        c.eval_cp_normalized = Some(150.0);
        c.eval_swing_cp = Some(-80.0);
        let f = feature_vector_v2(&c);
        assert_eq!(f.len(), 18);
        // The first 16 features are exactly the v1 vector.
        assert_eq!(&f[..16], &feature_vector(&c)[..]);
        assert!((f[16] - 0.15).abs() < 1e-7);
        assert!((f[17] - (-0.08)).abs() < 1e-7);
    }

    #[test]
    fn feature_vector_v2_clamps_eval_ranges() {
        let mut c = ctx();
        c.eval_cp_normalized = Some(5000.0);
        c.eval_swing_cp = Some(-9000.0);
        let f = feature_vector_v2(&c);
        assert_eq!(f[16], 1.0);
        assert_eq!(f[17], -2.0);

        c.eval_cp_normalized = Some(-5000.0);
        c.eval_swing_cp = Some(9000.0);
        let f = feature_vector_v2(&c);
        assert_eq!(f[16], -1.0);
        assert_eq!(f[17], 2.0);
    }

    #[test]
    fn feature_vector_v2_missing_eval_fields_pack_zero() {
        let f = feature_vector_v2(&ctx());
        assert_eq!(f[16], 0.0);
        assert_eq!(f[17], 0.0);
    }

    #[test]
    fn selection_prefers_v3_then_v2_only_with_eval_fields() {
        let mut c = ctx();
        // v3/v2 installed but no eval fields -> v1 path.
        assert_eq!(select_version(true, true, true, &c), Some(ModelVersion::V1));
        // Only one eval field -> still v1.
        c.eval_cp_normalized = Some(0.0);
        assert_eq!(select_version(true, true, true, &c), Some(ModelVersion::V1));
        // Both eval fields -> v3 wins over v2.
        c.eval_swing_cp = Some(0.0);
        assert_eq!(select_version(true, true, true, &c), Some(ModelVersion::V3));
        // v2 when v3 absent.
        assert_eq!(select_version(true, true, false, &c), Some(ModelVersion::V2));
        // v3 chosen even when v1/v2 are absent.
        assert_eq!(select_version(false, false, true, &c), Some(ModelVersion::V3));
        // No v2/v3 file -> v1 regardless of eval fields.
        assert_eq!(select_version(true, false, false, &c), Some(ModelVersion::V1));
        // Nothing installed -> nothing selected.
        assert_eq!(select_version(false, false, false, &c), None);
    }

    #[test]
    fn status_with_no_models_reports_absent() {
        let st = TimeModelState::default();
        let status = build_status((false, None), (false, None), (false, None), &st);
        assert!(!status.present);
        assert_eq!(status.size_bytes, None);
        assert!(!status.v1_present);
        assert!(!status.v2_present);
        assert!(!status.v3_present);
        assert_eq!(status.active_version, None);
        assert_eq!(status.active_device, None);
        assert_eq!(status.fallback_reason, None);
    }

    #[test]
    fn status_prefers_v3_as_active_version() {
        let st = TimeModelState::default();
        let v1_only = build_status((true, Some(123)), (false, None), (false, None), &st);
        assert_eq!(v1_only.active_version, Some(ActiveVersion::V1));
        assert!(v1_only.present && v1_only.v1_present && !v1_only.v2_present);
        let both = build_status((true, Some(123)), (true, Some(456)), (false, None), &st);
        assert_eq!(both.active_version, Some(ActiveVersion::V2));
        let v2_only = build_status((false, None), (true, Some(456)), (false, None), &st);
        assert_eq!(v2_only.active_version, Some(ActiveVersion::V2));
        let all = build_status((true, Some(123)), (true, Some(456)), (true, Some(789)), &st);
        assert_eq!(all.active_version, Some(ActiveVersion::V3));
        assert!(all.v3_present);
        let v3_only = build_status((false, None), (false, None), (true, Some(789)), &st);
        assert_eq!(v3_only.active_version, Some(ActiveVersion::V3));
        // `present` is the any-model feature flag: true whenever any version
        // file exists (v1-only installs keep the original meaning).
        assert!(v2_only.present);
        assert!(v3_only.present);
    }

    #[test]
    fn quantile_sampler_respects_bounds_and_interpolates() {
        let qs = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        for _ in 0..10_000 {
            let s = sample_from_quantiles(&qs);
            assert!(s.is_finite());
            assert!(
                (1.0..=10.0).contains(&s),
                "sample {s} outside [q05, q95]"
            );
        }
    }

    #[test]
    fn quantile_sampler_endpoints() {
        let qs = [2.0f32, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0];
        // Monotonic grid in, monotone quantile function out: min/max are the ends.
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for _ in 0..1_000 {
            let s = sample_from_quantiles(&qs);
            lo = lo.min(s);
            hi = hi.max(s);
        }
        assert!(lo >= 2.0 && hi <= 20.0);
    }

    #[test]
    fn status_of_nonexistent_model_is_absent_without_error() {
        let path = Path::new("definitely/not/a/real/time_model.onnx");
        let (present, size) = file_info(path);
        assert!(!present);
        assert_eq!(size, None);
    }

    // -----------------------------------------------------------------------
    // Model-dependent test (ignored by default). Set TIME_TEST_MODEL to the
    // path of a trained time_model.onnx to run it.
    // -----------------------------------------------------------------------

    fn test_model_path() -> Option<PathBuf> {
        std::env::var("TIME_TEST_MODEL").ok().map(PathBuf::from).and_then(|p| {
            if p.exists() {
                Some(p)
            } else {
                eprintln!("TIME_TEST_MODEL set but {} does not exist; skipping", p.display());
                None
            }
        })
    }

    #[test]
    #[ignore]
    fn model_outputs_finite_monotone_quantiles() {
        let Some(path) = test_model_path() else { return };
        let (mut session, device, _) = build_session(&path, DeviceSetting::Cpu).unwrap();
        eprintln!("test session on {device}");
        for bracket in 0..8u8 {
            let mut c = ctx();
            c.bracket = bracket;
            let qs = infer_quantiles(&mut session, feature_vector(&c).to_vec()).unwrap();
            assert!(qs.iter().all(|q| q.is_finite() && *q > 0.0), "bracket {bracket}");
            assert!(
                qs.windows(2).all(|w| w[1] > w[0]),
                "bracket {bracket}: quantiles must be strictly increasing: {qs:?}"
            );
            let sample = sample_from_quantiles(&qs);
            assert!(sample.is_finite() && sample > 0.0, "bracket {bracket}");
        }
    }

    /// Live smoke test for the v2 graph (18-dim input). Set TIME_TEST_MODEL_V2
    /// to the path of a trained time_model_v2.onnx to run it.
    #[test]
    #[ignore]
    fn model_v2_outputs_finite_monotone_quantiles() {
        let Some(path) = std::env::var("TIME_TEST_MODEL_V2").ok().map(PathBuf::from) else {
            return;
        };
        let (mut session, device, _) = build_session(&path, DeviceSetting::Cpu).unwrap();
        eprintln!("v2 test session on {device}");
        for bracket in 0..8u8 {
            let mut c = ctx();
            c.bracket = bracket;
            c.eval_cp_normalized = Some(-180.0);
            c.eval_swing_cp = Some(220.0);
            let qs = infer_quantiles(&mut session, feature_vector_v2(&c).to_vec()).unwrap();
            assert!(qs.iter().all(|q| q.is_finite() && *q > 0.0), "bracket {bracket}");
            assert!(
                qs.windows(2).all(|w| w[1] > w[0]),
                "bracket {bracket}: quantiles must be strictly increasing: {qs:?}"
            );
            let sample = sample_from_quantiles(&qs);
            assert!(sample.is_finite() && sample > 0.0, "bracket {bracket}");
        }
        // stakes response sanity: a big negative swing for the side to move
        // should not produce degenerate (zero/negative) quantiles
        let mut hot = ctx();
        hot.eval_cp_normalized = Some(-450.0);
        hot.eval_swing_cp = Some(-400.0);
        let qs_hot = infer_quantiles(&mut session, feature_vector_v2(&hot).to_vec()).unwrap();
        let mut quiet = ctx();
        quiet.eval_cp_normalized = Some(0.0);
        quiet.eval_swing_cp = Some(0.0);
        let qs_quiet = infer_quantiles(&mut session, feature_vector_v2(&quiet).to_vec()).unwrap();
        eprintln!("v2 median hot {:.2}s vs quiet {:.2}s", qs_hot[4], qs_quiet[4]);
        assert!(qs_hot[4] > 0.0 && qs_quiet[4] > 0.0);
    }

    /// Live smoke test for the v3 graph (2026-06 retrain, 2x-width — same
    /// 18-dim contract as v2). Set TIME_TEST_MODEL_V3 to the model path.
    #[test]
    #[ignore]
    fn model_v3_outputs_finite_monotone_quantiles() {
        let Some(path) = std::env::var("TIME_TEST_MODEL_V3").ok().map(PathBuf::from) else {
            return;
        };
        let (mut session, device, _) = build_session(&path, DeviceSetting::Cpu).unwrap();
        eprintln!("v3 test session on {device}");
        for bracket in 0..8u8 {
            let mut c = ctx();
            c.bracket = bracket;
            c.eval_cp_normalized = Some(-180.0);
            c.eval_swing_cp = Some(220.0);
            let qs = infer_quantiles(&mut session, feature_vector_v2(&c).to_vec()).unwrap();
            assert!(qs.iter().all(|q| q.is_finite() && *q > 0.0), "bracket {bracket}");
            assert!(
                qs.windows(2).all(|w| w[1] > w[0]),
                "bracket {bracket}: quantiles must be strictly increasing: {qs:?}"
            );
            let sample = sample_from_quantiles(&qs);
            assert!(sample.is_finite() && sample > 0.0, "bracket {bracket}");
        }
    }

    /// §6.4 evidence harness: drive the real model through a scripted blitz
    /// game (3+0) on a live simulated clock and print every sampled think
    /// time — the trajectory must show fast opening moves, slower middlegame
    /// thinks, and acceleration in time trouble. Run with:
    ///   TIME_TEST_MODEL=<path> cargo test game_trajectory_log -- --nocapture --ignored
    #[test]
    #[ignore]
    fn game_trajectory_log() {
        use shakmaty::{Chess, Position, uci::UciMove as Uci};
        let Some(path) = test_model_path() else { return };
        let (mut session, device, _) = build_session(&path, DeviceSetting::Cpu).unwrap();
        eprintln!("trajectory test session on {device}");

        // Morphy's Opera Game (1858), 17 moves, UCI — verified legal.
        const GAME: &str = "e2e4 e7e5 g1f3 d7d6 d2d4 c8g4 d4e5 g4f3 d1f3 d6e5 \
            f1c4 g8f6 f3b3 d8e7 b1c3 c7c6 c1g5 b7b5 c3b5 c6b5 c4b5 b8d7 e1c1 \
            a8d8 d1d7 d8d7 h1d1 e7e6 b5d7 f6d7 b3b8 d7b8 d1d8";
        let mut pos = Chess::default();
        let mut clock = 180.0f64;
        let pace = 1.15f64; // a "deliberate" game style
        let mut samples: Vec<f64> = Vec::new();
        for (ply, uci) in GAME.split_whitespace().enumerate() {
            if ply % 2 != 0 {
                // only simulate one side (White) thinking
                let mv: Uci = uci.parse().expect("uci parse");
                let mv = mv.to_move(&pos).expect("legal");
                pos.play_unchecked(&mv);
                continue;
            }
            let legal = pos.legal_moves();
            let caps = legal.iter().filter(|m| m.is_capture()).count() as u32;
            let c = SampleContext {
                bracket: 3, // 1400-1600
                initial_clock_s: 180.0,
                clock_remaining_s: clock,
                increment_s: 0.0,
                move_number: (ply / 2 + 1) as u32,
                legal_moves: legal.len() as u32,
                pieces: pos.board().occupied().count() as u32,
                in_check: pos.is_check(),
                captures: caps,
                pace_factor: Some(pace),
                eval_cp_normalized: None,
                eval_swing_cp: None,
            };
            let qs = infer_quantiles(&mut session, feature_vector(&c).to_vec()).unwrap();
            let sample = sample_from_quantiles(&qs) * pace;
            samples.push(sample);
            eprintln!(
                "move {:>2} | clock {:>7.1}s | sampled {:>6.2}s",
                ply / 2 + 1,
                clock,
                sample
            );
            clock -= sample;
            let mv: Uci = uci.parse().expect("uci parse");
            let mv = mv.to_move(&pos).expect("legal");
            pos.play_unchecked(&mv);
            if clock <= 0.0 {
                eprintln!("bot flagged on move {}", ply / 2 + 1);
                break;
            }
        }
        assert!(!samples.is_empty());
        // Sanity assertions on the trajectory shape (not vibes):
        let opening = &samples[..samples.len().min(8)];
        let opening_mean = opening.iter().sum::<f64>() / opening.len() as f64;
        let max_sample = samples.iter().cloned().fold(0.0, f64::max);
        assert!(max_sample > opening_mean, "expected at least one think above the opening pace");
        eprintln!(
            "opening mean {:.2}s | max think {:.2}s | final clock {:.1}s",
            opening_mean, max_sample, clock
        );
    }
}
