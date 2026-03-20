use serde::{Deserialize, Serialize};
use base64::{engine::general_purpose, Engine as _};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

// Learn more about Tauri commands at https://tauri.app/develop/calling-rust/
#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! You've been greeted from Rust!", name)
}

#[derive(Serialize)]
struct MediaFileEntry {
    id: String,
    name: String,
    path: String,
    file_type: String,
    size: u64,
    modified_ms: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct SupportingPlaneRequest {
    xs: Vec<f64>,
    ys: Vec<f64>,
    z: Vec<Vec<Option<f64>>>,
    center_x: f64,
    center_y: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct SupportingPlaneResult {
    a: f64,
    b: f64,
    c: f64,
    center_x: f64,
    center_y: f64,
    center_z: f64,
    point_count: usize,
    min_clearance: f64,
    max_clearance: f64,
    mean_clearance: f64,
    touch_count: usize,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct OptimalLevelingPlaneRequest {
    xs: Vec<f64>,
    ys: Vec<f64>,
    z: Vec<Vec<Option<f64>>>,
    center_x: f64,
    center_y: f64,
    tolerance_mm: f64,
    cut_cost: f64,
    fill_cost: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct OptimalLevelingPlaneResult {
    a: f64,
    b: f64,
    c: f64,
    center_x: f64,
    center_y: f64,
    center_z: f64,
    point_count: usize,
    tolerance_mm: f64,
    cut_cost: f64,
    fill_cost: f64,
    objective_cost: f64,
    total_cut_mm: f64,
    total_fill_mm: f64,
    max_cut_mm: f64,
    max_fill_mm: f64,
    cut_grid_mm: Vec<Vec<Option<f64>>>,
    fill_grid_mm: Vec<Vec<Option<f64>>>,
}

#[derive(Deserialize)]
struct PythonErrorPayload {
    error: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct ArucoDetectRequest {
    image_path: String,
    marker_size_mm: Option<f64>,
    gap_mm: Option<f64>,
    expected_markers: Option<i64>,
    aruco_dict_name: Option<String>,
}

#[tauri::command]
fn list_media_files(folder_path: &str) -> Result<Vec<MediaFileEntry>, String> {
    let path = Path::new(folder_path);
    if !path.exists() {
        return Err(format!("Папка не найдена: {}", folder_path));
    }
    if !path.is_dir() {
        return Err(format!("Это не папка: {}", folder_path));
    }

    let mut files = Vec::new();
    let allowed = [
        "mp4", "mov", "avi", "mkv", "webm", "jpg", "jpeg", "png", "bmp", "webp",
    ];

    for entry in fs::read_dir(path).map_err(|e| format!("Не удалось прочитать папку: {}", e))? {
        let entry = entry.map_err(|e| format!("Ошибка чтения элемента папки: {}", e))?;
        let entry_path = entry.path();
        if !entry_path.is_file() {
            continue;
        }

        let ext = entry_path
            .extension()
            .and_then(|v| v.to_str())
            .unwrap_or("")
            .to_lowercase();
        if !allowed.contains(&ext.as_str()) {
            continue;
        }

        let file_type = match ext.as_str() {
            "mp4" | "mov" | "avi" | "mkv" | "webm" => "video",
            _ => "photo",
        };

        let metadata =
            fs::metadata(&entry_path).map_err(|e| format!("Не удалось прочитать metadata: {}", e))?;
        let modified_ms = metadata
            .modified()
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        files.push(MediaFileEntry {
            id: entry_path.to_string_lossy().to_string(),
            name: entry.file_name().to_string_lossy().to_string(),
            path: entry_path.to_string_lossy().to_string(),
            file_type: file_type.to_string(),
            size: metadata.len(),
            modified_ms,
        });
    }

    files.sort_by(|a, b| b.modified_ms.cmp(&a.modified_ms));
    Ok(files)
}

fn candidate_cv_videos_dirs() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let rel = PathBuf::from("openCV").join("videos");

    if let Ok(cwd) = std::env::current_dir() {
        paths.push(cwd.join(&rel));
        paths.push(cwd.join("src-tauri").join(&rel));
        if let Some(parent) = cwd.parent() {
            paths.push(parent.join(&rel));
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            paths.push(exe_dir.join(&rel));
            paths.push(exe_dir.join("resources").join(&rel));
            paths.push(exe_dir.join("..").join("resources").join(&rel));
        }
    }

    // repo root (.. from src-tauri -> floorviz-tauri, then .. -> repo root)
    paths.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(&rel),
    );

    let mut unique = Vec::new();
    for path in paths {
        if !unique.iter().any(|p: &PathBuf| p == &path) {
            unique.push(path);
        }
    }
    unique
}

fn resolve_cv_videos_dir() -> Result<PathBuf, String> {
    let checked = candidate_cv_videos_dirs();
    for path in &checked {
        if path.is_dir() {
            return Ok(path.clone());
        }
    }

    Err(format!(
        "Не найдена папка openCV/videos. Проверено: {}",
        checked
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect::<Vec<_>>()
            .join(" | ")
    ))
}

#[tauri::command]
fn list_cv_videos() -> Result<Vec<MediaFileEntry>, String> {
    let dir = resolve_cv_videos_dir()?;
    let mut files = Vec::new();

    for entry in fs::read_dir(&dir).map_err(|e| format!("Не удалось прочитать папку: {}", e))? {
        let entry = entry.map_err(|e| format!("Ошибка чтения элемента папки: {}", e))?;
        let entry_path = entry.path();
        if !entry_path.is_file() {
            continue;
        }

        let metadata =
            fs::metadata(&entry_path).map_err(|e| format!("Не удалось прочитать metadata: {}", e))?;
        let modified_ms = metadata
            .modified()
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        files.push(MediaFileEntry {
            id: entry_path.to_string_lossy().to_string(),
            name: entry.file_name().to_string_lossy().to_string(),
            path: entry_path.to_string_lossy().to_string(),
            file_type: "file".to_string(),
            size: metadata.len(),
            modified_ms,
        });
    }

    files.sort_by(|a, b| b.modified_ms.cmp(&a.modified_ms));
    Ok(files)
}

fn candidate_script_paths(script_filename: &str) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let script_name = PathBuf::from("python").join(script_filename);

    if let Ok(cwd) = std::env::current_dir() {
        paths.push(cwd.join(&script_name));
        paths.push(cwd.join("src-tauri").join(&script_name));
        if let Some(parent) = cwd.parent() {
            paths.push(parent.join(&script_name));
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            paths.push(exe_dir.join(&script_name));
            paths.push(exe_dir.join("resources").join(&script_name));
            paths.push(exe_dir.join("..").join("resources").join(&script_name));
        }
    }

    paths.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join(&script_name),
    );

    let mut unique = Vec::new();
    for path in paths {
        if !unique.iter().any(|p: &PathBuf| p == &path) {
            unique.push(path);
        }
    }
    unique
}

fn resolve_python_script(script_filename: &str) -> Result<PathBuf, String> {
    let checked = candidate_script_paths(script_filename);
    for path in &checked {
        if path.is_file() {
            return Ok(path.clone());
        }
    }
    Err(format!(
        "Не найден python/{}. Проверено путей: {}",
        script_filename,
        checked
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect::<Vec<_>>()
            .join(" | ")
    ))
}

fn run_python_script(script_path: &Path, payload: &str) -> Result<String, String> {
    let candidates: Vec<(&str, Vec<&str>)> = vec![
        ("python", vec![]),
        ("python3", vec![]),
        ("py", vec!["-3"]),
    ];
    let mut errors = Vec::new();

    for (program, args) in candidates {
        let mut command = Command::new(program);
        for arg in &args {
            command.arg(arg);
        }
        command
            .arg(script_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let spawn = command.spawn();
        let mut child = match spawn {
            Ok(child) => child,
            Err(e) => {
                errors.push(format!("{program}: не удалось запустить ({e})"));
                continue;
            }
        };

        if let Some(stdin) = child.stdin.as_mut() {
            stdin
                .write_all(payload.as_bytes())
                .map_err(|e| format!("Не удалось передать данные в python: {}", e))?;
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("Ошибка ожидания завершения python: {}", e))?;

        if output.status.success() {
            return String::from_utf8(output.stdout)
                .map_err(|e| format!("Python вернул невалидный UTF-8: {}", e));
        }

        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if let Ok(payload) = serde_json::from_str::<PythonErrorPayload>(&stdout) {
            payload.error
        } else if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            format!("код {}", output.status)
        };
        errors.push(format!("{program}: {detail}"));
    }

    Err(format!("Не удалось запустить Python solver. {}", errors.join(" | ")))
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvAnalyzeFrame {
    #[serde(default)]
    raw_frame_path: String,
    debug_frame_path: String,
    debug_mask_path: String,
    label: String,
    #[serde(default)]
    roi_x0: Option<i64>,
    #[serde(default)]
    roi_x1: Option<i64>,
    #[serde(default)]
    y_weighted_exg: Option<f64>,
    #[serde(default)]
    y_ridge_mean: Option<f64>,
    #[serde(default)]
    y_mask_median: Option<f64>,
    #[serde(default)]
    y_gauss_subpixel: Option<f64>,
    #[serde(default)]
    line_k: Option<f64>,
    #[serde(default)]
    line_b: Option<f64>,
    #[serde(default)]
    line_center_x: Option<f64>,
    #[serde(default)]
    line_center_y: Option<f64>,
    #[serde(default)]
    bbox_x0: Option<f64>,
    #[serde(default)]
    bbox_y0: Option<f64>,
    #[serde(default)]
    bbox_x1: Option<f64>,
    #[serde(default)]
    bbox_y1: Option<f64>,
}

#[derive(Deserialize)]
struct CvAnalyzeManifest {
    #[serde(default)]
    frames: Vec<CvAnalyzeFrame>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvAnalyzeResult {
    run_id: String,
    out_dir: String,
    frames: Vec<CvAnalyzeFrame>,
}

fn resolve_cv_root_dir() -> Result<PathBuf, String> {
    let videos_dir = resolve_cv_videos_dir()?;
    videos_dir
        .parent()
        .map(|p| p.to_path_buf())
        .ok_or_else(|| "Не удалось определить корневую папку openCV (нет parent у openCV/videos).".to_string())
}

fn is_path_inside_dir(candidate: &Path, dir: &Path) -> bool {
    let Ok(candidate) = candidate.canonicalize() else {
        return false;
    };
    let Ok(dir) = dir.canonicalize() else {
        return false;
    };
    candidate.starts_with(dir)
}

fn run_python_script_in_dir(script_path: &Path, payload: &str, work_dir: &Path) -> Result<String, String> {
    let candidates: Vec<(&str, Vec<&str>)> = vec![("python", vec![]), ("python3", vec![]), ("py", vec!["-3"])];
    let mut errors = Vec::new();

    for (program, args) in candidates {
        let mut command = Command::new(program);
        for arg in &args {
            command.arg(arg);
        }
        command
            .arg(script_path)
            .current_dir(work_dir)
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let spawn = command.spawn();
        let mut child = match spawn {
            Ok(child) => child,
            Err(e) => {
                errors.push(format!("{program}: не удалось запустить ({e})"));
                continue;
            }
        };

        if let Some(stdin) = child.stdin.as_mut() {
            // Script may ignore stdin; we still send payload for future-proofing.
            stdin
                .write_all(payload.as_bytes())
                .map_err(|e| format!("Не удалось передать данные в python: {}", e))?;
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("Ошибка ожидания завершения python: {}", e))?;

        if output.status.success() {
            return String::from_utf8(output.stdout)
                .map_err(|e| format!("Python вернул невалидный UTF-8: {}", e));
        }

        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if let Ok(payload) = serde_json::from_str::<PythonErrorPayload>(&stdout) {
            payload.error
        } else if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            format!("код {}", output.status)
        };
        errors.push(format!("{program}: {detail}"));
    }

    Err(format!("Не удалось запустить Python solver. {}", errors.join(" | ")))
}

fn try_link_or_copy(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Не удалось создать папку: {}", e))?;
    }
    match fs::hard_link(src, dst) {
        Ok(_) => Ok(()),
        Err(_) => fs::copy(src, dst)
            .map(|_| ())
            .map_err(|e| format!("Не удалось скопировать файл: {}", e)),
    }
}

fn list_debug_frames(out_dir: &Path) -> Result<Vec<CvAnalyzeFrame>, String> {
    let manifest_path = out_dir.join("analysis_manifest.json");
    if manifest_path.is_file() {
        let raw =
            fs::read_to_string(&manifest_path).map_err(|e| format!("Не удалось прочитать manifest: {}", e))?;
        let parsed: CvAnalyzeManifest =
            serde_json::from_str(&raw).map_err(|e| format!("Не удалось разобрать manifest: {}", e))?;
        if !parsed.frames.is_empty() {
            let absolutize = |p: &str| -> String {
                if p.is_empty() {
                    return String::new();
                }
                let pb = PathBuf::from(p);
                if pb.is_absolute() {
                    return p.to_string();
                }
                out_dir.join(pb).to_string_lossy().to_string()
            };

            let mut frames = parsed.frames;
            for f in &mut frames {
                f.raw_frame_path = absolutize(&f.raw_frame_path);
                f.debug_frame_path = absolutize(&f.debug_frame_path);
                f.debug_mask_path = absolutize(&f.debug_mask_path);
            }
            let frames = frames
                .into_iter()
                .filter(|f| !f.debug_frame_path.is_empty())
                .collect::<Vec<_>>();
            return Ok(frames);
        }
    }

    let frames_dir = out_dir.join("debug_frames_fixed").join("frames");
    let masks_dir = out_dir.join("debug_frames_fixed").join("masks");
    if !frames_dir.is_dir() {
        return Ok(vec![]);
    }

    let mut entries: Vec<PathBuf> = fs::read_dir(&frames_dir)
        .map_err(|e| format!("Не удалось прочитать debug frames: {}", e))?
        .filter_map(|e| e.ok().map(|v| v.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|v| v.to_str())
                    .unwrap_or("")
                    .to_lowercase()
                    .ends_with("_frame_debug.png")
        })
        .collect();

    entries.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

    let mut frames = Vec::new();
    for p in entries {
        let file_name = p.file_name().and_then(|v| v.to_str()).unwrap_or("").to_string();
        let label = file_name
            .strip_suffix("_frame_debug.png")
            .unwrap_or(&file_name)
            .to_string();
        let raw_name = file_name.replace("_frame_debug.png", "_frame_raw.png");
        let raw_path = frames_dir.join(raw_name);
        let mask_name = file_name.replace("_frame_debug.png", "_frame_mask.png");
        let mask_path = masks_dir.join(mask_name);
        frames.push(CvAnalyzeFrame {
            raw_frame_path: if raw_path.is_file() {
                raw_path.to_string_lossy().to_string()
            } else {
                String::new()
            },
            debug_frame_path: p.to_string_lossy().to_string(),
            debug_mask_path: mask_path.to_string_lossy().to_string(),
            label,
            roi_x0: None,
            roi_x1: None,
            y_weighted_exg: None,
            y_ridge_mean: None,
            y_mask_median: None,
            y_gauss_subpixel: None,
            line_k: None,
            line_b: None,
            line_center_x: None,
            line_center_y: None,
            bbox_x0: None,
            bbox_y0: None,
            bbox_x1: None,
            bbox_y1: None,
        });
    }
    Ok(frames)
}

#[tauri::command]
fn analyze_cv_videos(selected_paths: Vec<String>) -> Result<CvAnalyzeResult, String> {
    if selected_paths.is_empty() {
        return Err("Нужно выбрать хотя бы один файл.".to_string());
    }

    let videos_dir = resolve_cv_videos_dir()?;
    let cv_root = resolve_cv_root_dir()?;

    // Validate inputs: must be files inside openCV/videos
    let mut inputs = Vec::<String>::new();
    for path_str in selected_paths {
        let path = PathBuf::from(&path_str);
        if !path.is_file() {
            return Err(format!("Файл не найден: {}", path_str));
        }
        if !is_path_inside_dir(&path, &videos_dir) {
            return Err(format!("Файл не из openCV/videos: {}", path_str));
        }
        inputs.push(path.to_string_lossy().to_string());
    }

    // Create run folder: openCV/.runs/cv/<run_id>/
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let run_id = format!("cv_{}", now_ms);
    let out_dir = cv_root.join(".runs").join("cv").join(&run_id);
    fs::create_dir_all(&out_dir).map_err(|e| format!("Не удалось создать папку результата: {}", e))?;

    let script_path = resolve_python_script("cv_analyze_selected.py")?;
    // Create isolated videos/ folder containing ONLY selected inputs.
    let isolated_videos_dir = out_dir.join("videos");
    fs::create_dir_all(&isolated_videos_dir)
        .map_err(|e| format!("Не удалось создать папку videos для запуска: {}", e))?;
    for input in &inputs {
        let src = PathBuf::from(input);
        let name = src
            .file_name()
            .and_then(|v| v.to_str())
            .ok_or_else(|| "Не удалось прочитать имя файла.".to_string())?;
        let dst = isolated_videos_dir.join(name);
        try_link_or_copy(&src, &dst)?;
    }

    // Payload is ignored by current script, but kept for forward compatibility.
    let payload = serde_json::to_string(&serde_json::json!({
        "inputs": inputs,
        "outDir": out_dir.to_string_lossy().to_string()
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let _raw = run_python_script_in_dir(&script_path, &payload, &out_dir)?;

    let frames = list_debug_frames(&out_dir)?;
    Ok(CvAnalyzeResult {
        run_id,
        out_dir: out_dir.to_string_lossy().to_string(),
        frames,
    })
}

#[tauri::command]
fn read_image_data_url(path: &str) -> Result<String, String> {
    let cv_root = resolve_cv_root_dir()?;
    let p = PathBuf::from(path);
    if !p.is_file() {
        return Err("Файл картинки не найден.".to_string());
    }
    if !is_path_inside_dir(&p, &cv_root) {
        return Err("Запрещено читать файлы вне openCV/.".to_string());
    }

    let ext = p
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_lowercase();
    let mime = match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        _ => "application/octet-stream",
    };

    let bytes = fs::read(&p).map_err(|e| format!("Не удалось прочитать файл: {}", e))?;
    let b64 = general_purpose::STANDARD.encode(bytes);
    Ok(format!("data:{};base64,{}", mime, b64))
}

#[tauri::command]
fn detect_aruco_on_frame(request: ArucoDetectRequest) -> Result<serde_json::Value, String> {
    let cv_root = resolve_cv_root_dir()?;
    let image_path = PathBuf::from(&request.image_path);
    if !image_path.is_file() {
        return Err("Файл кадра не найден.".to_string());
    }
    if !is_path_inside_dir(&image_path, &cv_root) {
        return Err("Запрещено читать файлы вне openCV/.".to_string());
    }

    let marker_size_mm = request.marker_size_mm.unwrap_or(30.0);
    let gap_mm = request.gap_mm.unwrap_or(60.0);
    let expected_markers = request.expected_markers.unwrap_or(4).max(1);
    let aruco_dict_name = request
        .aruco_dict_name
        .unwrap_or_else(|| "DICT_4X4_50".to_string());

    let script_path = resolve_python_script("aruco_calibration.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "mode": "image",
        "imagePath": image_path.to_string_lossy().to_string(),
        "markerSizeMm": marker_size_mm,
        "gapMm": gap_mm,
        "expectedMarkers": expected_markers,
        "arucoDictName": aruco_dict_name
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script(&script_path, &payload)?;
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    Ok(parsed)
}

#[tauri::command]
fn compute_supporting_plane(request: SupportingPlaneRequest) -> Result<SupportingPlaneResult, String> {
    if request.xs.len() < 2 || request.ys.len() < 2 {
        return Err("Нужно минимум 2 значения X и 2 значения Y.".to_string());
    }
    if request.z.len() != request.ys.len() {
        return Err("Размер z не совпадает с ys.".to_string());
    }
    if request.z.iter().any(|row| row.len() != request.xs.len()) {
        return Err("Каждая строка z должна совпадать по длине с xs.".to_string());
    }

    let script_path = resolve_python_script("supporting_plane.py")?;
    let payload = serde_json::to_string(&request)
        .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;
    let raw = run_python_script(&script_path, &payload)?;
    let parsed: SupportingPlaneResult = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    Ok(parsed)
}

#[tauri::command]
fn compute_optimal_leveling_plane(
    request: OptimalLevelingPlaneRequest,
) -> Result<OptimalLevelingPlaneResult, String> {
    if request.xs.len() < 2 || request.ys.len() < 2 {
        return Err("Нужно минимум 2 значения X и 2 значения Y.".to_string());
    }
    if request.z.len() != request.ys.len() {
        return Err("Размер z не совпадает с ys.".to_string());
    }
    if request.z.iter().any(|row| row.len() != request.xs.len()) {
        return Err("Каждая строка z должна совпадать по длине с xs.".to_string());
    }

    let script_path = resolve_python_script("optimal_leveling_plane.py")?;
    let payload = serde_json::to_string(&request)
        .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;
    let raw = run_python_script(&script_path, &payload)?;
    let parsed: OptimalLevelingPlaneResult = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    Ok(parsed)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![
            greet,
            list_media_files,
            list_cv_videos,
            analyze_cv_videos,
            read_image_data_url,
            detect_aruco_on_frame,
            compute_supporting_plane,
            compute_optimal_leveling_plane
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
