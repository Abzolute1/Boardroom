mod elo;
mod engine;
mod maia;
mod timemodel;

use engine::EngineManager;
use maia::MaiaManager;
use timemodel::TimeModelManager;
use tauri::Manager;

/// Prepend the bundled CUDA runtime directory so the ONNX Runtime CUDA
/// provider can resolve libraries.
///
/// - **Windows:** `resources/cuda/bin` holds DLLs → prepended to `PATH`.
/// - **Linux:** bundled tree is Windows-only; system CUDA is expected on
///   `LD_LIBRARY_PATH` / default linker path. No-op if no usable dir.
///
/// Candidates cover `tauri dev` (CWD = src-tauri) and packaged layouts.
/// Idempotent; CPU fallback is untouched when CUDA is absent.
fn prepend_cuda_dll_dir_to_path() {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("resources").join("cuda").join("bin"));
        candidates.push(cwd.join("src-tauri").join("resources").join("cuda").join("bin"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("resources").join("cuda").join("bin"));
            candidates.push(dir.join("cuda").join("bin"));
        }
    }

    #[cfg(windows)]
    {
        if let Some(dir) = candidates.into_iter().find(|p| p.is_dir()) {
            let path_var = std::env::var("PATH").unwrap_or_default();
            let dir_str = dir.to_string_lossy();
            if !path_var.split(';').any(|p| p == dir_str) {
                // SAFETY: single-threaded at process startup before other threads.
                std::env::set_var("PATH", format!("{dir_str};{path_var}"));
                eprintln!("cuda: prepended {} to PATH", dir.display());
            }
        }
    }

    #[cfg(not(windows))]
    {
        // Prefer a directory that actually contains Linux shared objects.
        if let Some(dir) = candidates.into_iter().find(|p| {
            p.is_dir()
                && std::fs::read_dir(p).ok().map_or(false, |mut rd| {
                    rd.any(|e| {
                        e.ok()
                            .map(|f| {
                                let n = f.file_name().to_string_lossy().into_owned();
                                n.ends_with(".so") || n.contains(".so.")
                            })
                            .unwrap_or(false)
                    })
                })
        }) {
            let path_var = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let dir_str = dir.to_string_lossy();
            if !path_var.split(':').any(|p| p == dir_str) {
                let new_val = if path_var.is_empty() {
                    dir_str.to_string()
                } else {
                    format!("{dir_str}:{path_var}")
                };
                std::env::set_var("LD_LIBRARY_PATH", new_val);
                eprintln!("cuda: prepended {} to LD_LIBRARY_PATH", dir.display());
            }
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    prepend_cuda_dll_dir_to_path();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_fs::init())
        .manage(EngineManager::default())
        .manage(MaiaManager::default())
        .manage(TimeModelManager::default())
        .invoke_handler(tauri::generate_handler![
            engine::engine_spawn,
            engine::engine_set_option,
            engine::engine_new_game,
            engine::engine_go,
            engine::engine_go_multipv,
            engine::engine_stop,
            engine::engine_quit,
            engine::engine_verify,
            maia::maia_status,
            maia::maia_download,
            maia::maia_cancel_download,
            maia::maia_delete_model,
            maia::maia_set_device,
            maia::maia_move,
            timemodel::time_model_status,
            timemodel::time_model_set_device,
            timemodel::time_model_delete,
            timemodel::time_model_install,
            timemodel::time_model_sample,
            elo::estimate_elo,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|handle, event| {
        // Kill all engine processes on exit — no zombie stockfish.exe, ever.
        // kill_all drains the map, so handling both events is idempotent.
        match event {
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit => {
                handle.state::<EngineManager>().kill_all();
            }
            _ => {}
        }
    });
}
