//! Post-game Elo estimate via the warm CUDA Python server (preferred) or
//! one-shot CLI fallback. Default device is CUDA.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde::Serialize;
use tauri::Manager;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EstimateEloResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

fn project_root(app: &tauri::AppHandle) -> PathBuf {
    if let Ok(env_root) = std::env::var("BOARDROOM_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("tools/elo_estimator/estimate_elo.py").is_file() {
            return p;
        }
    }

    // Walk up from the running executable (release/debug builds)
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..8 {
            if let Some(ref dir) = cur {
                if dir.join("tools/elo_estimator/estimate_elo.py").is_file() {
                    return dir.clone();
                }
                // target/release -> src-tauri -> boardroom
                if dir.join("../tools/elo_estimator/estimate_elo.py").is_file() {
                    return dir.join("..").canonicalize().unwrap_or_else(|_| dir.join(".."));
                }
                if dir
                    .join("../../tools/elo_estimator/estimate_elo.py")
                    .is_file()
                {
                    return dir
                        .join("../..")
                        .canonicalize()
                        .unwrap_or_else(|_| dir.join("../.."));
                }
                cur = dir.parent().map(|p| p.to_path_buf());
            }
        }
    }

    if let Ok(res) = app.path().resource_dir() {
        for c in [res.join(".."), res.join("../.."), res.clone()] {
            let tools = c.join("tools").join("elo_estimator").join("estimate_elo.py");
            if tools.is_file() {
                return c.canonicalize().unwrap_or(c);
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for c in [cwd.clone(), cwd.join(".."), cwd.join("../..")] {
            let tools = c.join("tools").join("elo_estimator").join("estimate_elo.py");
            if tools.is_file() {
                return c.canonicalize().unwrap_or(c);
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn find_python(root: &Path) -> Option<PathBuf> {
    // Prefer project venvs; Linux uses bin/python, Windows uses Scripts/python.exe.
    let candidates = [
        root.join("training/.venv/bin/python"),
        root.join("training/.venv/bin/python3"),
        root.join("tools/elo_estimator/.venv/bin/python"),
        root.join("tools/elo_estimator/.venv/bin/python3"),
        root.join("training/.venv/Scripts/python.exe"),
        root.join("tools/elo_estimator/.venv/Scripts/python.exe"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    // System interpreters as last resort (Unix). Windows uses `py -3` in run_cli.
    #[cfg(unix)]
    {
        for name in ["python3", "python"] {
            if let Ok(out) = Command::new("sh")
                .args(["-c", &format!("command -v {name}")])
                .output()
            {
                if out.status.success() {
                    let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if !p.is_empty() {
                        let path = PathBuf::from(&p);
                        if path.is_file() {
                            return Some(path);
                        }
                    }
                }
            }
        }
    }
    None
}

fn elo_port() -> u16 {
    std::env::var("BOARDROOM_ELO_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(18765)
}

fn elo_device() -> String {
    std::env::var("BOARDROOM_ELO_DEVICE")
        .or_else(|_| std::env::var("ELO_DEVICE"))
        .unwrap_or_else(|_| "cuda".into())
}

/// Tiny HTTP/1.1 POST without pulling the whole app through async runtime.
fn http_post_json(host: &str, port: u16, path: &str, body: &str, timeout: Duration) -> Result<String, String> {
    let addr = format!("{host}:{port}");
    let mut stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;

    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;

    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&buf);
    // Split headers / body
    if let Some(idx) = text.find("\r\n\r\n") {
        Ok(text[idx + 4..].trim().to_string())
    } else {
        Err("malformed HTTP response from Elo server".into())
    }
}

fn try_warm_server(pgn: &str, color: &str) -> Option<EstimateEloResponse> {
    let port = elo_port();
    let body = serde_json::json!({ "pgn": pgn, "color": color }).to_string();
    // Inference on GPU is usually <1s once warm; allow headroom for first load.
    let timeout = Duration::from_secs(120);
    match http_post_json("127.0.0.1", port, "/estimate", &body, timeout) {
        Ok(raw) => match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) => {
                let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
                if ok {
                    Some(EstimateEloResponse {
                        ok: true,
                        result: v.get("result").cloned(),
                        error: None,
                        device: v
                            .get("device")
                            .and_then(|d| d.as_str())
                            .map(|s| s.to_string()),
                    })
                } else {
                    Some(EstimateEloResponse {
                        ok: false,
                        result: None,
                        error: Some(
                            v.get("error")
                                .and_then(|e| e.as_str())
                                .unwrap_or("Elo server error")
                                .to_string(),
                        ),
                        device: None,
                    })
                }
            }
            Err(e) => Some(EstimateEloResponse {
                ok: false,
                result: None,
                error: Some(format!("Elo server bad JSON: {e}; body={raw}")),
                device: None,
            }),
        },
        Err(_) => None, // server not up — fall through to CLI
    }
}

fn run_cli(root: &Path, pgn: &str, color: &str) -> EstimateEloResponse {
    let script = root
        .join("tools")
        .join("elo_estimator")
        .join("estimate_elo.py");
    if !script.is_file() {
        return EstimateEloResponse {
            ok: false,
            result: None,
            error: Some(format!(
                "Elo estimator script not found at {}",
                script.display()
            )),
            device: None,
        };
    }

    let device = elo_device();
    let py = find_python(root);

    let mut cmd = if let Some(ref p) = py {
        let mut c = Command::new(p);
        c.arg(&script);
        c
    } else {
        // Windows: `py -3`; Linux/macOS: `python3`
        #[cfg(windows)]
        {
            let mut c = Command::new("py");
            c.arg("-3").arg(&script);
            c
        }
        #[cfg(not(windows))]
        {
            let mut c = Command::new("python3");
            c.arg(&script);
            c
        }
    };

    cmd.arg("--pgn-text")
        .arg(pgn)
        .arg("--color")
        .arg(color)
        .arg("--device")
        .arg(&device)
        .current_dir(root)
        .env(
            "PYTHONPATH",
            root.join("tools").join("elo_estimator").join("src"),
        )
        .env("BOARDROOM_ELO_DEVICE", &device)
        .env("ELO_DEVICE", &device);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    match cmd.output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if !out.status.success() {
                return EstimateEloResponse {
                    ok: false,
                    result: None,
                    error: Some(if !stderr.is_empty() {
                        stderr
                    } else if !stdout.is_empty() {
                        stdout
                    } else {
                        format!("estimate_elo exited with {}", out.status)
                    }),
                    device: Some(device),
                };
            }
            match serde_json::from_str::<serde_json::Value>(&stdout) {
                Ok(v) => {
                    let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
                    if ok {
                        EstimateEloResponse {
                            ok: true,
                            result: v.get("result").cloned(),
                            error: None,
                            device: v
                                .get("device")
                                .and_then(|d| d.as_str())
                                .map(|s| s.to_string())
                                .or(Some(device)),
                        }
                    } else {
                        EstimateEloResponse {
                            ok: false,
                            result: None,
                            error: Some(
                                v.get("error")
                                    .and_then(|e| e.as_str())
                                    .unwrap_or("Elo estimate failed")
                                    .to_string(),
                            ),
                            device: Some(device),
                        }
                    }
                }
                Err(e) => EstimateEloResponse {
                    ok: false,
                    result: None,
                    error: Some(format!(
                        "Invalid JSON from estimator: {e}; stdout={stdout}; stderr={stderr}"
                    )),
                    device: Some(device),
                },
            }
        }
        Err(e) => EstimateEloResponse {
            ok: false,
            result: None,
            error: Some(format!(
                "Failed to launch Python for Elo estimate: {e}. Run ./launch-boardroom.sh (Linux) or launch-boardroom.bat (Windows) so the Elo server and venv are set up."
            )),
            device: Some(device),
        },
    }
}

#[tauri::command]
pub async fn estimate_elo(
    app: tauri::AppHandle,
    pgn: String,
    color: Option<String>,
) -> EstimateEloResponse {
    let color = color.unwrap_or_else(|| "both".into());

    // Prefer the warm CUDA server (model already on GPU).
    if let Some(resp) = try_warm_server(&pgn, &color) {
        return resp;
    }

    // Fallback: one-shot CLI with --device cuda
    let root = project_root(&app);
    run_cli(&root, &pgn, &color)
}
