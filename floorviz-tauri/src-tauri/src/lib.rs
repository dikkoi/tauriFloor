use chrono::Local;
use serde::{Deserialize, Serialize};
use base64::{engine::general_purpose, Engine as _};
use rust_xlsxwriter::Workbook;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::Emitter;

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

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvRunManifestEntry {
    run_id: String,
    manifest_path: String,
    events_count: usize,
    manifest_version: String,
    created_ms: u64,
    modified_ms: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvRunViewerEntry {
    run_id: String,
    run_dir: String,
    has_manifest: bool,
    frames_count: usize,
    created_ms: u64,
    modified_ms: u64,
}

/// Папка прогона без `analysis_manifest.json` (возможный обрыв / перезапуск UI во время анализа).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvIncompleteRunEntry {
    run_id: String,
    run_dir: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvManifestImportRequest {
    manifest_paths: Vec<String>,
    measure_type: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvManifestImportRow {
    run_id: String,
    name: String,
    points: usize,
    values: Vec<f64>,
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
    #[serde(default = "default_optimal_tolerance_mode")]
    tolerance_mode: String,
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
    tolerance_mode: String,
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
#[serde(rename_all = "camelCase")]
struct ExportLevelingTablesXlsxRequest {
    path: String,
    project_name: String,
    ref_mode: String,
    tolerance_mode: String,
    tolerance_mm: f64,
    xs: Vec<f64>,
    ys: Vec<f64>,
    current_measured_grid: Vec<Vec<Option<f64>>>,
    ideal_plane_grid: Vec<Vec<Option<f64>>>,
    work_plan_grid: Vec<Vec<Option<f64>>>,
    z_units: String,
    value_unit: String,
}

fn default_optimal_tolerance_mode() -> String {
    "symmetric".to_string()
}

fn write_leveling_sheet(
    workbook: &mut Workbook,
    sheet_name: &str,
    xs: &[f64],
    ys: &[f64],
    grid: &[Vec<Option<f64>>],
) -> Result<(), String> {
    let worksheet = workbook.add_worksheet();
    worksheet
        .set_name(sheet_name)
        .map_err(|e| format!("Не удалось задать имя листа {}: {}", sheet_name, e))?;

    worksheet
        .write_string(0, 0, "Y\\X")
        .map_err(|e| format!("Не удалось записать заголовок листа {}: {}", sheet_name, e))?;

    for (idx, x) in xs.iter().enumerate() {
        worksheet
            .write_number(0, (idx + 1) as u16, *x)
            .map_err(|e| format!("Не удалось записать X на листе {}: {}", sheet_name, e))?;
    }

    for (j, y) in ys.iter().enumerate() {
        let row_idx = (j + 1) as u32;
        worksheet
            .write_number(row_idx, 0, *y)
            .map_err(|e| format!("Не удалось записать Y на листе {}: {}", sheet_name, e))?;
        for (i, value) in grid[j].iter().enumerate() {
            if let Some(v) = value {
                worksheet
                    .write_number(row_idx, (i + 1) as u16, *v)
                    .map_err(|e| format!("Не удалось записать значение на листе {}: {}", sheet_name, e))?;
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct PythonErrorPayload {
    error: String,
}

#[derive(Clone, Copy)]
struct CalibrationProfile {
    marker_size_mm: f64,
    gap_mm: f64,
    expected_markers: i32,
    aruco_dict_name: &'static str,
}

impl CalibrationProfile {
    const fn app_default() -> Self {
        Self {
            marker_size_mm: 30.0,
            gap_mm: 60.0,
            expected_markers: 4,
            aruco_dict_name: "DICT_4X4_50",
        }
    }
}

fn default_calibration_profile() -> CalibrationProfile {
    CalibrationProfile::app_default()
}

/// Параметры анализа видео из UI → JSON stdin для `cv_analyze_selected.py`.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvAnalyzeVideosRequest {
    selected_paths: Vec<String>,
    #[serde(default = "default_frame_stride")]
    frame_stride: i32,
    #[serde(default = "default_roi_center_width_pct")]
    roi_center_width_percent: f64,
    #[serde(default)]
    roi_y_start_percent: f64,
    #[serde(default = "default_roi_y_end_pct")]
    roi_y_end_percent: f64,
    #[serde(default = "default_min_g")]
    min_g: i32,
    #[serde(default = "default_exg_threshold")]
    exg_threshold: i32,
    #[serde(default = "default_min_mask_pixels")]
    min_mask_pixels: i32,
    #[serde(default = "default_max_gap_frames")]
    max_gap_frames: i32,
    #[serde(default = "default_min_event_frames")]
    min_event_frames: i32,
    #[serde(default = "default_min_good_frames")]
    min_good_frames: i32,
    #[serde(default = "default_true")]
    save_debug_png_ok: bool,
    #[serde(default = "default_true")]
    save_debug_png_bad: bool,
    #[serde(default = "default_true")]
    save_debug_mask: bool,
    #[serde(default)]
    save_debug_video: bool,
    #[serde(default = "default_marker_size_mm")]
    marker_size_mm: f64,
    #[serde(default = "default_calibration_gap_mm")]
    gap_mm: f64,
    #[serde(default = "default_aruco_dict_name")]
    aruco_dict_name: String,
    #[serde(default = "default_calibration_expected_markers")]
    expected_markers: i32,
    #[serde(default = "default_initial_cal_frames")]
    initial_calibration_frame_count: i32,
    #[serde(default = "default_max_mae_mm")]
    max_mean_abs_error_center_distance_mm: f64,
    /// Пользовательское булево правило маски лазера.
    #[serde(default)]
    laser_pixel_rule: String,
    /// Запасное текстовое правило, если основное пустое или не применилось.
    #[serde(default)]
    laser_fallback_rule: String,
}

fn default_roi_center_width_pct() -> f64 {
    40.0
}
fn default_frame_stride() -> i32 {
    1
}
fn default_roi_y_end_pct() -> f64 {
    100.0
}
fn default_min_g() -> i32 {
    60
}
fn default_exg_threshold() -> i32 {
    60
}
fn default_min_mask_pixels() -> i32 {
    120
}
fn default_max_gap_frames() -> i32 {
    1
}
fn default_min_event_frames() -> i32 {
    2
}
fn default_min_good_frames() -> i32 {
    3
}
fn default_true() -> bool {
    true
}
fn default_marker_size_mm() -> f64 {
    default_calibration_profile().marker_size_mm
}
fn default_calibration_gap_mm() -> f64 {
    default_calibration_profile().gap_mm
}
fn default_aruco_dict_name() -> String {
    default_calibration_profile().aruco_dict_name.to_string()
}
fn default_calibration_expected_markers() -> i32 {
    default_calibration_profile().expected_markers
}
fn default_initial_cal_frames() -> i32 {
    20
}
fn default_max_mae_mm() -> f64 {
    0.01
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

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ArucoVideoSampleRequest {
    video_paths: Vec<String>,
    #[serde(default)]
    frame_stride: Option<u32>,
    marker_size_mm: Option<f64>,
    gap_mm: Option<f64>,
    expected_markers: Option<i64>,
    aruco_dict_name: Option<String>,
    /// If set, full JSON is written here (must be under openCV/).
    #[serde(default)]
    output_json_path: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveCvTunerPointsRequest {
    out_dir: String,
    run_id: Option<String>,
    frame_stride: Option<i32>,
    roi_center_width_percent: Option<f64>,
    roi_y_start_percent: Option<f64>,
    roi_y_end_percent: Option<f64>,
    video_paths: Vec<String>,
    frames: Vec<SaveCvTunerFrameInput>,
    polygons: Vec<SaveCvTunerPolygonInput>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveCvTunerFrameInput {
    frame_key: String,
    label: String,
    raw_frame_path: String,
    video_file: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveCvTunerPolygonInput {
    frame_key: String,
    is_complete: bool,
    points: Vec<SaveCvTunerPointInput>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SaveCvTunerPointInput {
    x: f64,
    y: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SaveCvTunerPointsResponse {
    output_path: String,
    frames_count: usize,
    polygons_count: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvPointsAnalysisRequest {
    run_dir: String,
    run_id: Option<String>,
    #[serde(default)]
    annotations_file_name: Option<String>,
    #[serde(default)]
    output_file_name: Option<String>,
    /// Размер батча записи Parquet для `cv_points_metrics_to_parquet.py` (None = дефолт в Python).
    #[serde(default)]
    write_batch_size: Option<i64>,
    /// Если false — кадры без полигона не попадают в parquet (меняет выборку фона).
    #[serde(default = "default_true")]
    include_background_only_frames: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvPointsAnalysisResponse {
    output_path: String,
    rows_count: usize,
    annotations_path: String,
    frames_total: usize,
    frames_with_laser: usize,
    frames_background: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvHistogramRequest {
    run_dir: String,
    #[serde(default)]
    parquet_file_name: Option<String>,
    #[serde(default)]
    metric: Option<String>,
    #[serde(default)]
    bins: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvHistogramResponse {
    parquet_path: String,
    bins: usize,
    edges: Vec<f64>,
    laser_counts: Vec<u64>,
    bg_counts: Vec<u64>,
    laser_n: usize,
    bg_n: usize,
    min_exg: f64,
    max_exg: f64,
    min_value: Option<f64>,
    max_value: Option<f64>,
    histogram_available: bool,
    single_series: bool,
    reason: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvParquetStatResponse {
    path: String,
    size_bytes: u64,
    modified_ms: i64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvHistogramBatchRequest {
    run_dir: String,
    #[serde(default)]
    parquet_file_name: Option<String>,
    #[serde(default)]
    metrics: Option<Vec<String>>,
    bins: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvHistogramBatchMetricResult {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<CvHistogramResponse>,
    error: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvHistogramBatchResponse {
    parquet_path: String,
    bins: usize,
    results: HashMap<String, CvHistogramBatchMetricResult>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvDistributionPlotRequest {
    run_dir: String,
    #[serde(default)]
    parquet_file_name: Option<String>,
    #[serde(default)]
    metric: Option<String>,
    #[serde(default)]
    plot_type: Option<String>,
    #[serde(default)]
    max_points_per_class: Option<u32>,
    #[serde(default)]
    seed: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvDistributionPlotResponse {
    parquet_path: String,
    metric: String,
    plot_type: String,
    plot_available: bool,
    supported_plot_types: Vec<String>,
    single_series: bool,
    scalar_only: bool,
    reason_code: Option<String>,
    reason_message: String,
    laser_values: Vec<f64>,
    bg_values: Vec<f64>,
    laser_n_raw: usize,
    bg_n_raw: usize,
    laser_n_sampled: usize,
    bg_n_sampled: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvDistributionBatchRequest {
    run_dir: String,
    #[serde(default)]
    parquet_file_name: Option<String>,
    #[serde(default)]
    metrics: Option<Vec<String>>,
    #[serde(default)]
    max_points_per_class: Option<u32>,
    #[serde(default)]
    seed: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvDistributionBatchMetricResult {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<CvDistributionPlotResponse>,
    error: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvDistributionBatchResponse {
    parquet_path: String,
    plot_type: String,
    max_points_per_class: u32,
    results: HashMap<String, CvDistributionBatchMetricResult>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvScatter2dRequest {
    run_dir: String,
    #[serde(default)]
    parquet_file_name: Option<String>,
    x_metric: String,
    y_metric: String,
    #[serde(default)]
    max_points_per_class: Option<u32>,
    #[serde(default)]
    seed: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvScatter2dResponse {
    parquet_path: String,
    plot_available: bool,
    reason_code: Option<String>,
    reason_message: String,
    x_metric: String,
    y_metric: String,
    laser_points: Vec<Vec<f64>>,
    bg_points: Vec<Vec<f64>>,
    laser_n_raw: usize,
    bg_n_raw: usize,
    laser_n_sampled: usize,
    bg_n_sampled: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvMetricsRocPrRequest {
    run_dir: String,
    #[serde(default)]
    parquet_file_name: Option<String>,
    #[serde(default)]
    seed: Option<u32>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct CvMetricRocPrRow {
    metric: String,
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    auc: Option<f64>,
    #[serde(default)]
    auc_raw: Option<f64>,
    #[serde(default)]
    youden_threshold: Option<f64>,
    #[serde(default)]
    otsu_threshold: Option<f64>,
    #[serde(default)]
    polarity: String,
    #[serde(default)]
    subsampled: Option<bool>,
    #[serde(default)]
    n_laser: Option<usize>,
    #[serde(default)]
    n_bg: Option<usize>,
    #[serde(default)]
    precision: Vec<f64>,
    #[serde(default)]
    recall: Vec<f64>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct CvMetricsRocPrResponse {
    ok: bool,
    #[serde(default)]
    parquet_path: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    metrics: Vec<CvMetricRocPrRow>,
    #[serde(default)]
    subsampled_global: Option<bool>,
    #[serde(default)]
    max_samples_per_class: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvDecisionTreeRequest {
    run_dir: String,
    #[serde(default)]
    parquet_file_name: Option<String>,
    #[serde(default)]
    seed: Option<u32>,
    metrics: Vec<String>,
    #[serde(default)]
    max_depth: Option<u32>,
    #[serde(default)]
    min_samples_leaf: Option<u32>,
    #[serde(default)]
    max_samples_per_class: Option<u32>,
    #[serde(default)]
    class_weight: Option<String>,
    #[serde(default)]
    min_leaf_precision: Option<f64>,
    #[serde(default)]
    min_leaf_support: Option<u32>,
    #[serde(default)]
    max_rules: Option<u32>,
    #[serde(default)]
    rule_selection_mode: Option<String>,
    #[serde(default)]
    min_precision: Option<f64>,
    #[serde(default)]
    min_recall: Option<f64>,
    #[serde(default)]
    baseline_filter: Option<bool>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct CvDecisionTreeCondition {
    metric: String,
    op: String,
    threshold: f64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct CvDecisionTreeScoreBreakdown {
    precision: f64,
    recall: f64,
    support: i64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct CvDecisionTreeRule {
    rule_index: i32,
    text: String,
    conditions: Vec<CvDecisionTreeCondition>,
    leaf_precision: f64,
    leaf_recall: f64,
    support: i64,
    #[serde(default)]
    score: Option<f64>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    ranking_explanation: Option<String>,
    #[serde(default)]
    score_breakdown: Option<CvDecisionTreeScoreBreakdown>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct CvDecisionTreeResponse {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    parquet_path: Option<String>,
    #[serde(default)]
    metrics: Vec<String>,
    #[serde(default)]
    max_depth_used: Option<i32>,
    #[serde(default)]
    min_samples_leaf_used: Option<i32>,
    #[serde(default)]
    class_weight: Option<String>,
    #[serde(default)]
    n_train: Option<i64>,
    #[serde(default)]
    n_test: Option<i64>,
    #[serde(default)]
    eval_split: Option<String>,
    #[serde(default)]
    accuracy: Option<f64>,
    #[serde(default)]
    precision: Option<f64>,
    #[serde(default)]
    recall: Option<f64>,
    #[serde(default)]
    f1: Option<f64>,
    #[serde(default)]
    length_mismatch_frames: Option<i32>,
    #[serde(default)]
    aligned_rows: Option<i64>,
    #[serde(default)]
    skipped_empty_segments: Option<i32>,
    #[serde(default)]
    subsampled: Option<bool>,
    #[serde(default)]
    max_samples_per_class: Option<i64>,
    #[serde(default)]
    rule_selection_mode: Option<String>,
    #[serde(default)]
    rules: Vec<CvDecisionTreeRule>,
    #[serde(default)]
    rules_dropped_count: Option<i32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CvEvaluateRuleRequest {
    run_dir: String,
    #[serde(default)]
    parquet_file_name: Option<String>,
    #[serde(default)]
    seed: Option<u32>,
    rule_text: String,
    #[serde(default)]
    max_samples_per_class: Option<u32>,
    #[serde(default)]
    eval_split: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct CvEvaluateRuleResponse {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    error_pos: Option<i32>,
    #[serde(default)]
    parquet_path: Option<String>,
    #[serde(default)]
    metrics_used: Option<Vec<String>>,
    #[serde(default)]
    eval_split: Option<String>,
    #[serde(default)]
    subsampled: Option<bool>,
    #[serde(default)]
    max_samples_per_class: Option<i64>,
    #[serde(default)]
    length_mismatch_frames: Option<i32>,
    #[serde(default)]
    aligned_rows: Option<i64>,
    #[serde(default)]
    skipped_empty_segments: Option<i32>,
    #[serde(default)]
    precision: Option<f64>,
    #[serde(default)]
    recall: Option<f64>,
    #[serde(default)]
    accuracy: Option<f64>,
    #[serde(default)]
    f1: Option<f64>,
    #[serde(default)]
    n_samples: Option<i64>,
    #[serde(default)]
    n_positive: Option<i64>,
    #[serde(default)]
    n_predicted_positive: Option<i64>,
    #[serde(default)]
    tp: Option<i64>,
    #[serde(default)]
    fp: Option<i64>,
    #[serde(default, rename = "fn")]
    fn_: Option<i64>,
    #[serde(default)]
    tn: Option<i64>,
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

#[tauri::command]
fn list_cv_run_manifests() -> Result<Vec<CvRunManifestEntry>, String> {
    let cv_root = resolve_cv_root_dir()?;
    let runs_dir = cv_root.join(".runs").join("cv");
    if !runs_dir.is_dir() {
        return Ok(vec![]);
    }

    let mut out: Vec<CvRunManifestEntry> = Vec::new();
    for entry in fs::read_dir(&runs_dir).map_err(|e| format!("Не удалось прочитать папку runs/cv: {}", e))? {
        let entry = entry.map_err(|e| format!("Ошибка чтения элемента runs/cv: {}", e))?;
        let run_dir = entry.path();
        if !run_dir.is_dir() {
            continue;
        }

        let manifest_path = run_dir.join("analysis_manifest.json");
        if !manifest_path.is_file() {
            continue;
        }

        let metadata = match fs::metadata(&manifest_path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let modified_ms = metadata
            .modified()
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let run_created_ms = fs::metadata(&run_dir)
            .ok()
            .and_then(|m| m.created().ok().or_else(|| m.modified().ok()))
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(modified_ms);

        let mut events_count: usize = 0;
        let mut manifest_version = String::new();
        if let Ok(raw) = fs::read_to_string(&manifest_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                events_count = v
                    .get("events")
                    .and_then(|x| x.as_array())
                    .map(|arr| arr.len())
                    .unwrap_or(0);
                manifest_version = v
                    .get("manifestVersion")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
            }
        }

        let run_id = run_dir
            .file_name()
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_string();
        out.push(CvRunManifestEntry {
            run_id,
            manifest_path: manifest_path.to_string_lossy().to_string(),
            events_count,
            manifest_version,
            created_ms: run_created_ms,
            modified_ms,
        });
    }

    out.sort_by(|a, b| b.created_ms.cmp(&a.created_ms));
    Ok(out)
}

#[tauri::command]
fn list_cv_runs_for_viewer() -> Result<Vec<CvRunViewerEntry>, String> {
    let cv_root = resolve_cv_root_dir()?;
    let runs_dir = cv_root.join(".runs").join("cv");
    if !runs_dir.is_dir() {
        return Ok(vec![]);
    }

    let mut out: Vec<CvRunViewerEntry> = Vec::new();
    for entry in fs::read_dir(&runs_dir).map_err(|e| format!("Не удалось прочитать папку runs/cv: {}", e))? {
        let entry = entry.map_err(|e| format!("Ошибка чтения элемента runs/cv: {}", e))?;
        let run_dir = entry.path();
        if !run_dir.is_dir() {
            continue;
        }

        let run_id = run_dir
            .file_name()
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_string();
        if run_id.is_empty() {
            continue;
        }

        let manifest_path = run_dir.join("analysis_manifest.json");
        let has_manifest = manifest_path.is_file();

        let metadata_target = if has_manifest { &manifest_path } else { &run_dir };
        let metadata = match fs::metadata(metadata_target) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let modified_ms = metadata
            .modified()
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let created_ms = fs::metadata(&run_dir)
            .ok()
            .and_then(|m| m.created().ok().or_else(|| m.modified().ok()))
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(modified_ms);

        let mut frames_count = 0usize;
        if has_manifest {
            if let Ok(raw) = fs::read_to_string(&manifest_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                    frames_count = v
                        .get("events")
                        .and_then(|x| x.as_array())
                        .map(|arr| arr.len())
                        .unwrap_or(0);
                }
            }
        }
        if frames_count == 0 {
            let frames_dir = run_dir.join("debug_frames_fixed").join("frames");
            if frames_dir.is_dir() {
                frames_count = fs::read_dir(&frames_dir)
                    .ok()
                    .into_iter()
                    .flat_map(|rd| rd.filter_map(Result::ok))
                    .filter(|e| {
                        e.path()
                            .file_name()
                            .and_then(|v| v.to_str())
                            .map(|n| {
                                let nl = n.to_lowercase();
                                nl.ends_with("_frame_raw.png") || nl.ends_with("_frame_debug.png")
                            })
                            .unwrap_or(false)
                    })
                    .count();
            }
        }

        if !has_manifest && frames_count == 0 {
            continue;
        }

        out.push(CvRunViewerEntry {
            run_id,
            run_dir: run_dir.to_string_lossy().to_string(),
            has_manifest,
            frames_count,
            created_ms,
            modified_ms,
        });
    }

    out.sort_by(|a, b| b.created_ms.cmp(&a.created_ms));
    Ok(out)
}

#[tauri::command]
fn list_cv_incomplete_runs() -> Result<Vec<CvIncompleteRunEntry>, String> {
    let cv_root = resolve_cv_root_dir()?;
    let runs_dir = cv_root.join(".runs").join("cv");
    if !runs_dir.is_dir() {
        return Ok(vec![]);
    }

    let mut out: Vec<CvIncompleteRunEntry> = Vec::new();
    for entry in fs::read_dir(&runs_dir).map_err(|e| format!("Не удалось прочитать runs/cv: {}", e))? {
        let entry = entry.map_err(|e| format!("Ошибка чтения runs/cv: {}", e))?;
        let run_dir = entry.path();
        if !run_dir.is_dir() {
            continue;
        }
        let manifest_path = run_dir.join("analysis_manifest.json");
        if manifest_path.is_file() {
            continue;
        }
        let run_id = run_dir
            .file_name()
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_string();
        if run_id.is_empty() {
            continue;
        }
        out.push(CvIncompleteRunEntry {
            run_id: run_id.clone(),
            run_dir: run_dir.to_string_lossy().to_string(),
        });
    }

    out.sort_by(|a, b| a.run_id.cmp(&b.run_id));
    Ok(out)
}

fn get_nested_number(root: &serde_json::Value, path: &str) -> Option<f64> {
    let mut cur = root;
    for key in path.split('.') {
        cur = cur.get(key)?;
    }
    cur.as_f64()
}

#[tauri::command]
fn build_cv_manifest_import_rows(request: CvManifestImportRequest) -> Result<Vec<CvManifestImportRow>, String> {
    if request.manifest_paths.is_empty() {
        return Ok(vec![]);
    }
    let cv_root = resolve_cv_root_dir()?;
    let runs_dir = cv_root.join(".runs").join("cv");
    let mut out: Vec<CvManifestImportRow> = Vec::new();
    for p in &request.manifest_paths {
        let manifest_path = PathBuf::from(p);
        if !manifest_path.is_file() {
            continue;
        }
        if !is_path_inside_dir(&manifest_path, &runs_dir) {
            continue;
        }
        let raw = match fs::read_to_string(&manifest_path) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let v: serde_json::Value = match serde_json::from_str(&raw) {
            Ok(x) => x,
            Err(_) => continue,
        };
        let events = v
            .get("events")
            .and_then(|x| x.as_array())
            .cloned()
            .unwrap_or_default();
        let mut values: Vec<f64> = Vec::new();
        for ev in &events {
            if let Some(x) = get_nested_number(ev, &format!("result.{}", request.measure_type)) {
                if x.is_finite() {
                    values.push(x);
                }
            }
        }
        let run_id = manifest_path
            .parent()
            .and_then(|x| x.file_name())
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_string();
        let name = format!("CV {} ({})", run_id, request.measure_type);
        out.push(CvManifestImportRow {
            run_id,
            name,
            points: values.len(),
            values,
        });
    }
    Ok(out)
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
        ("python3", vec![]),
        ("py", vec!["-3"]),
        ("python", vec![]),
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
            stderr.clone()
        } else if !stdout.is_empty() {
            stdout.clone()
        } else {
            format!("код {}", output.status)
        };
        errors.push(format!("{program}: {detail}"));
    }

    Err(format!("Не удалось запустить Python solver. {}", errors.join(" | ")))
}

#[derive(Clone, Default, Deserialize)]
struct CvAnalyzeFrameRaw {
    #[serde(default, alias = "rawFramePath")]
    raw_frame_path: String,
    #[serde(default, alias = "debugFramePath")]
    debug_frame_path: String,
    #[serde(default, alias = "debugMaskPath")]
    debug_mask_path: String,
    label: String,
    /// Имя исходного видеофайла (для группировки кадров при bulk-анализе).
    #[serde(default, alias = "videoFile")]
    video_file: Option<String>,
    #[serde(default, alias = "roiX0")]
    roi_x0: Option<i64>,
    #[serde(default, alias = "roiX1")]
    roi_x1: Option<i64>,
    #[serde(default, alias = "roiY0")]
    roi_y0: Option<i64>,
    #[serde(default, alias = "roiY1")]
    roi_y1: Option<i64>,
    #[serde(default, alias = "yWeightedExg")]
    y_weighted_exg: Option<f64>,
    #[serde(default, alias = "yRidgeMean")]
    y_ridge_mean: Option<f64>,
    #[serde(default, alias = "yMaskMedian")]
    y_mask_median: Option<f64>,
    #[serde(default, alias = "yGaussSubpixel")]
    y_gauss_subpixel: Option<f64>,
    #[serde(default, alias = "lineK")]
    line_k: Option<f64>,
    #[serde(default, alias = "lineB")]
    line_b: Option<f64>,
    #[serde(default, alias = "lineCenterX")]
    line_center_x: Option<f64>,
    #[serde(default, alias = "lineCenterY")]
    line_center_y: Option<f64>,
    #[serde(default, alias = "lineCenterXMm")]
    line_center_x_mm: Option<f64>,
    #[serde(default, alias = "lineCenterYMm")]
    line_center_y_mm: Option<f64>,
    #[serde(default, alias = "floorHeightA")]
    floor_height_a: Option<f64>,
    #[serde(default, alias = "floorHeightB")]
    floor_height_b: Option<f64>,
    #[serde(default, alias = "floorHeightC")]
    floor_height_c: Option<f64>,
    #[serde(default, alias = "yWeightedExgFloorMm")]
    y_weighted_exg_floor_mm: Option<f64>,
    #[serde(default, alias = "yRidgeMeanFloorMm")]
    y_ridge_mean_floor_mm: Option<f64>,
    #[serde(default, alias = "yMaskMedianFloorMm")]
    y_mask_median_floor_mm: Option<f64>,
    #[serde(default, alias = "yGaussSubpixelFloorMm")]
    y_gauss_subpixel_floor_mm: Option<f64>,
    #[serde(default, alias = "lineCenterFloorMm")]
    line_center_floor_mm: Option<f64>,
    #[serde(default, alias = "homographyOk")]
    homography_ok: Option<bool>,
    #[serde(default, alias = "calibrationFrameIdx")]
    calibration_frame_idx: Option<i64>,
    #[serde(default, alias = "calibrationMaeMm")]
    calibration_mae_mm: Option<f64>,
    #[serde(default, alias = "calibrationMethod")]
    calibration_method: Option<String>,
    #[serde(default, alias = "calibrationFailureReason")]
    calibration_failure_reason: Option<String>,
    #[serde(default, alias = "homographyImageToWorld")]
    homography_image_to_world: Option<Vec<Vec<f64>>>,
    #[serde(default, alias = "hSource")]
    h_source: Option<String>,
    #[serde(default, alias = "bboxX0")]
    bbox_x0: Option<f64>,
    #[serde(default, alias = "bboxY0")]
    bbox_y0: Option<f64>,
    #[serde(default, alias = "bboxX1")]
    bbox_x1: Option<f64>,
    #[serde(default, alias = "bboxY1")]
    bbox_y1: Option<f64>,
    #[serde(default, alias = "eventId")]
    event_id: String,
    #[serde(default, alias = "eventStatus")]
    event_status: String,
    /// Среднее между startTimeS и endTimeS в tech.timing (секунды по видео), если есть.
    #[serde(default, alias = "videoTimeS")]
    video_time_s: Option<f64>,
}

#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct CvAnalyzeFrameDto {
    #[serde(default)]
    raw_frame_path: String,
    #[serde(default)]
    debug_frame_path: String,
    #[serde(default)]
    debug_mask_path: String,
    label: String,
    /// Имя исходного видеофайла (для группировки кадров при bulk-анализе).
    #[serde(default)]
    video_file: Option<String>,
    #[serde(default)]
    roi_x0: Option<i64>,
    #[serde(default)]
    roi_x1: Option<i64>,
    #[serde(default)]
    roi_y0: Option<i64>,
    #[serde(default)]
    roi_y1: Option<i64>,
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
    line_center_x_mm: Option<f64>,
    #[serde(default)]
    line_center_y_mm: Option<f64>,
    #[serde(default)]
    floor_height_a: Option<f64>,
    #[serde(default)]
    floor_height_b: Option<f64>,
    #[serde(default)]
    floor_height_c: Option<f64>,
    #[serde(default)]
    y_weighted_exg_floor_mm: Option<f64>,
    #[serde(default)]
    y_ridge_mean_floor_mm: Option<f64>,
    #[serde(default)]
    y_mask_median_floor_mm: Option<f64>,
    #[serde(default)]
    y_gauss_subpixel_floor_mm: Option<f64>,
    #[serde(default)]
    line_center_floor_mm: Option<f64>,
    #[serde(default)]
    homography_ok: Option<bool>,
    #[serde(default)]
    calibration_frame_idx: Option<i64>,
    #[serde(default)]
    calibration_mae_mm: Option<f64>,
    #[serde(default)]
    calibration_method: Option<String>,
    #[serde(default)]
    calibration_failure_reason: Option<String>,
    #[serde(default)]
    homography_image_to_world: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    h_source: Option<String>,
    #[serde(default)]
    bbox_x0: Option<f64>,
    #[serde(default)]
    bbox_y0: Option<f64>,
    #[serde(default)]
    bbox_x1: Option<f64>,
    #[serde(default)]
    bbox_y1: Option<f64>,
    #[serde(default)]
    event_id: String,
    #[serde(default)]
    event_status: String,
    #[serde(default)]
    video_time_s: Option<f64>,
}

impl From<CvAnalyzeFrameRaw> for CvAnalyzeFrameDto {
    fn from(raw: CvAnalyzeFrameRaw) -> Self {
        Self {
            raw_frame_path: raw.raw_frame_path,
            debug_frame_path: raw.debug_frame_path,
            debug_mask_path: raw.debug_mask_path,
            label: raw.label,
            video_file: raw.video_file,
            roi_x0: raw.roi_x0,
            roi_x1: raw.roi_x1,
            roi_y0: raw.roi_y0,
            roi_y1: raw.roi_y1,
            y_weighted_exg: raw.y_weighted_exg,
            y_ridge_mean: raw.y_ridge_mean,
            y_mask_median: raw.y_mask_median,
            y_gauss_subpixel: raw.y_gauss_subpixel,
            line_k: raw.line_k,
            line_b: raw.line_b,
            line_center_x: raw.line_center_x,
            line_center_y: raw.line_center_y,
            line_center_x_mm: raw.line_center_x_mm,
            line_center_y_mm: raw.line_center_y_mm,
            floor_height_a: raw.floor_height_a,
            floor_height_b: raw.floor_height_b,
            floor_height_c: raw.floor_height_c,
            y_weighted_exg_floor_mm: raw.y_weighted_exg_floor_mm,
            y_ridge_mean_floor_mm: raw.y_ridge_mean_floor_mm,
            y_mask_median_floor_mm: raw.y_mask_median_floor_mm,
            y_gauss_subpixel_floor_mm: raw.y_gauss_subpixel_floor_mm,
            line_center_floor_mm: raw.line_center_floor_mm,
            homography_ok: raw.homography_ok,
            calibration_frame_idx: raw.calibration_frame_idx,
            calibration_mae_mm: raw.calibration_mae_mm,
            calibration_method: raw.calibration_method,
            calibration_failure_reason: raw.calibration_failure_reason,
            homography_image_to_world: raw.homography_image_to_world,
            h_source: raw.h_source,
            bbox_x0: raw.bbox_x0,
            bbox_y0: raw.bbox_y0,
            bbox_x1: raw.bbox_x1,
            bbox_y1: raw.bbox_y1,
            event_id: raw.event_id,
            event_status: raw.event_status,
            video_time_s: raw.video_time_s,
        }
    }
}

fn as_i64_opt(v: Option<&serde_json::Value>) -> Option<i64> {
    v.and_then(|x| x.as_i64())
}

fn as_f64_opt(v: Option<&serde_json::Value>) -> Option<f64> {
    v.and_then(|x| x.as_f64())
}

fn as_str_opt(v: Option<&serde_json::Value>) -> Option<String> {
    v.and_then(|x| x.as_str()).map(|s| s.to_string())
}

fn as_bool_opt(v: Option<&serde_json::Value>) -> Option<bool> {
    v.and_then(|x| x.as_bool())
}

fn as_mat_f64_opt(v: Option<&serde_json::Value>) -> Option<Vec<Vec<f64>>> {
    let rows = v?.as_array()?;
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        let cols = r.as_array()?;
        let mut row = Vec::with_capacity(cols.len());
        for c in cols {
            row.push(c.as_f64()?);
        }
        out.push(row);
    }
    Some(out)
}

fn parse_manifest_v2_frames(value: &serde_json::Value) -> Vec<CvAnalyzeFrameRaw> {
    let Some(events) = value.get("events").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let calibration = value.get("calibration");
    let cal_ok = as_bool_opt(calibration.and_then(|c| c.get("ok")));
    let cal_frame_idx = as_i64_opt(calibration.and_then(|c| c.get("frameIndex")));
    let cal_mae_mm = as_f64_opt(calibration.and_then(|c| c.get("maeMm")));
    let cal_failure_reason = as_str_opt(calibration.and_then(|c| c.get("failureReason")));
    let homography = as_mat_f64_opt(calibration.and_then(|c| c.get("homographyImageToWorld")));
    let floor_plane = calibration.and_then(|c| c.get("floorPlane"));
    let floor_a = as_f64_opt(floor_plane.and_then(|f| f.get("a")));
    let floor_b = as_f64_opt(floor_plane.and_then(|f| f.get("b")));
    let floor_c = as_f64_opt(floor_plane.and_then(|f| f.get("c")));

    let mut out = Vec::with_capacity(events.len());
    for ev in events {
        let event_id = as_str_opt(ev.get("eventId")).unwrap_or_default();
        let status = as_str_opt(ev.get("status")).unwrap_or_else(|| "ok".to_string());
        let label = if !event_id.is_empty() {
            format!("{}_{}", event_id, status)
        } else {
            String::new()
        };
        let tech = ev.get("tech");
        let result = ev.get("result");
        let artifacts = tech.and_then(|t| t.get("artifacts"));
        let roi = tech.and_then(|t| t.get("roi"));
        let bbox = tech.and_then(|t| t.get("bbox"));
        let line = tech.and_then(|t| t.get("line"));
        let timing = tech.and_then(|t| t.get("timing"));
        let start_ts = as_f64_opt(timing.and_then(|t| t.get("startTimeS")));
        let end_ts = as_f64_opt(timing.and_then(|t| t.get("endTimeS")));
        let video_time_s = match (start_ts, end_ts) {
            (Some(s), Some(e)) if s.is_finite() && e.is_finite() => Some(0.5 * (s + e)),
            (Some(s), _) if s.is_finite() => Some(s),
            (_, Some(e)) if e.is_finite() => Some(e),
            _ => None,
        };

        let weighted = result.and_then(|r| r.get("weightedExg"));
        let mask_median = result.and_then(|r| r.get("maskMedian"));
        let line_center = result.and_then(|r| r.get("lineCenter"));

        let line_center_pixel = line_center.and_then(|x| x.get("pixel"));
        let line_center_world = line_center.and_then(|x| x.get("worldMm"));

        out.push(CvAnalyzeFrameRaw {
            raw_frame_path: as_str_opt(artifacts.and_then(|a| a.get("rawFrame"))).unwrap_or_default(),
            debug_frame_path: as_str_opt(artifacts.and_then(|a| a.get("debugFrame"))).unwrap_or_default(),
            debug_mask_path: as_str_opt(artifacts.and_then(|a| a.get("mask"))).unwrap_or_default(),
            label,
            video_file: as_str_opt(ev.get("videoFile")).or_else(|| as_str_opt(value.get("videoFile"))),
            roi_x0: as_i64_opt(roi.and_then(|r| r.get("x0"))),
            roi_x1: as_i64_opt(roi.and_then(|r| r.get("x1"))),
            roi_y0: as_i64_opt(roi.and_then(|r| r.get("y0"))),
            roi_y1: as_i64_opt(roi.and_then(|r| r.get("y1"))),
            y_weighted_exg: as_f64_opt(weighted.and_then(|p| p.get("pixel")).and_then(|p| p.get("y"))),
            y_ridge_mean: None,
            y_mask_median: as_f64_opt(mask_median.and_then(|p| p.get("pixel")).and_then(|p| p.get("y"))),
            y_gauss_subpixel: None,
            line_k: as_f64_opt(line.and_then(|l| l.get("k"))),
            line_b: as_f64_opt(line.and_then(|l| l.get("b"))),
            line_center_x: as_f64_opt(line_center_pixel.and_then(|p| p.get("x"))),
            line_center_y: as_f64_opt(line_center_pixel.and_then(|p| p.get("y"))),
            line_center_x_mm: as_f64_opt(line_center_world.and_then(|p| p.get("x"))),
            line_center_y_mm: as_f64_opt(line_center_world.and_then(|p| p.get("y"))),
            floor_height_a: floor_a,
            floor_height_b: floor_b,
            floor_height_c: floor_c,
            y_weighted_exg_floor_mm: as_f64_opt(weighted.and_then(|p| p.get("floorMm"))),
            y_ridge_mean_floor_mm: None,
            y_mask_median_floor_mm: as_f64_opt(mask_median.and_then(|p| p.get("floorMm"))),
            y_gauss_subpixel_floor_mm: None,
            line_center_floor_mm: as_f64_opt(line_center.and_then(|p| p.get("floorMm"))),
            homography_ok: cal_ok,
            calibration_frame_idx: cal_frame_idx,
            calibration_mae_mm: cal_mae_mm,
            calibration_method: Some("centers".to_string()),
            calibration_failure_reason: cal_failure_reason.clone(),
            homography_image_to_world: homography.clone(),
            h_source: Some("centers".to_string()),
            bbox_x0: as_f64_opt(bbox.and_then(|b| b.get("x0"))),
            bbox_y0: as_f64_opt(bbox.and_then(|b| b.get("y0"))),
            bbox_x1: as_f64_opt(bbox.and_then(|b| b.get("x1"))),
            bbox_y1: as_f64_opt(bbox.and_then(|b| b.get("y1"))),
            event_id: event_id.clone(),
            event_status: status.clone(),
            video_time_s,
        });
    }
    out
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvAnalyzeResult {
    run_id: String,
    out_dir: String,
    frames: Vec<CvAnalyzeFrameDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    saved_annotations: Option<serde_json::Value>,
}

/// Быстрый ответ UI: прогон создаётся, Python стартует в фоне; прогресс — событие `cv-analysis-progress`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CvAnalysisStarted {
    run_id: String,
    out_dir: String,
}

/// Префикс строки stdout от Python с JSON UI-события (остальной stdout игнорируется при разборе).
const CV_UI_STDOUT_PREFIX: &str = "__FLOORVIZ_CV__";
const CV_PROGRESS_EVENT: &str = "cv-analysis-progress";

static CV_ANALYSIS_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

struct CvAnalysisJobFinishGuard;

impl Drop for CvAnalysisJobFinishGuard {
    fn drop(&mut self) {
        CV_ANALYSIS_IN_FLIGHT.store(false, Ordering::SeqCst);
    }
}

fn collect_cv_analyze_input_paths(request: &CvAnalyzeVideosRequest) -> Result<Vec<String>, String> {
    if request.selected_paths.is_empty() {
        return Err("Нужно выбрать хотя бы один файл.".to_string());
    }
    let videos_dir = resolve_cv_videos_dir()?;
    let mut inputs = Vec::<String>::new();
    for path_str in &request.selected_paths {
        let path = PathBuf::from(path_str);
        if !path.is_file() {
            return Err(format!("Файл не найден: {}", path_str));
        }
        if !is_path_inside_dir(&path, &videos_dir) {
            return Err(format!("Файл не из openCV/videos: {}", path_str));
        }
        inputs.push(path.to_string_lossy().to_string());
    }
    Ok(inputs)
}

fn build_cv_analyze_payload_json(
    run_id: &str,
    out_dir: &Path,
    inputs: &[String],
    request: &CvAnalyzeVideosRequest,
) -> Result<String, String> {
    serde_json::to_string(&serde_json::json!({
        "runId": run_id,
        "inputs": inputs,
        "outDir": out_dir.to_string_lossy().to_string(),
        "frameStride": request.frame_stride,
        "markerSizeMm": request.marker_size_mm,
        "gapMm": request.gap_mm,
        "arucoDictName": request.aruco_dict_name,
        "expectedMarkers": request.expected_markers,
        "initialCalibrationFrameCount": request.initial_calibration_frame_count,
        "maxMeanAbsErrorCenterDistanceMm": request.max_mean_abs_error_center_distance_mm,
        "roiCenterWidthPercent": request.roi_center_width_percent,
        "roiYStartPercent": request.roi_y_start_percent,
        "roiYEndPercent": request.roi_y_end_percent,
        "minG": request.min_g,
        "exgThreshold": request.exg_threshold,
        "minMaskPixels": request.min_mask_pixels,
        "maxGapFrames": request.max_gap_frames,
        "minEventFrames": request.min_event_frames,
        "minGoodFrames": request.min_good_frames,
        "saveDebugPngOk": request.save_debug_png_ok,
        "saveDebugPngBad": request.save_debug_png_bad,
        "saveDebugMask": request.save_debug_mask,
        "saveDebugVideo": request.save_debug_video,
        "laserPixelRule": request.laser_pixel_rule,
        "laserFallbackRule": request.laser_fallback_rule,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))
}

fn truncate_utf8(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let tail: String = s.chars().rev().take(max_chars).collect::<Vec<_>>().into_iter().rev().collect();
        format!("…{}", tail)
    }
}

/// Хвост stderr: последние `max_lines` строк, затем обрезка по символам (длинные строки OpenCV).
fn stderr_tail_lines(s: &str, max_lines: usize, max_chars: usize) -> String {
    let s = s.trim();
    if s.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = s.lines().collect();
    let body = if lines.len() <= max_lines {
        s.to_string()
    } else {
        let skip = lines.len() - max_lines;
        format!(
            "…({} строк выше пропущено)\n{}",
            skip,
            lines[skip..].join("\n")
        )
    };
    if body.chars().count() <= max_chars {
        body
    } else {
        truncate_utf8(&body, max_chars)
    }
}

const CV_STDERR_TAIL_LINES: usize = 80;
const CV_STDERR_TAIL_MAX_CHARS: usize = 24_000;

/// Фон: читает префиксные JSON-строки из stdout, по завершении процесса шлёт финальное событие с кадрами.
fn run_cv_analysis_job_worker(
    app: tauri::AppHandle,
    script_path: PathBuf,
    payload: String,
    out_dir: PathBuf,
    run_id: String,
) {
    let _finish = CvAnalysisJobFinishGuard;

    let emit = |v: serde_json::Value| {
        let _ = app.emit(CV_PROGRESS_EVENT, v);
    };

    let candidates: Vec<(&str, Vec<&str>)> = vec![("python3", vec![]), ("py", vec!["-3"]), ("python", vec![])];
    let mut spawn_errors: Vec<String> = Vec::new();

    for (program, extra_args) in candidates {
        let mut command = Command::new(program);
        for a in &extra_args {
            command.arg(a);
        }
        command
            .arg(&script_path)
            .current_dir(&out_dir)
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUTF8", "1")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = match command.spawn() {
            Ok(c) => c,
            Err(e) => {
                spawn_errors.push(format!("{program}: {e}"));
                continue;
            }
        };

        let mut stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                spawn_errors.push(format!("{program}: нет stdin"));
                continue;
            }
        };
        if let Err(e) = stdin.write_all(payload.as_bytes()) {
            let _ = child.kill();
            spawn_errors.push(format!("{program}: запись stdin: {e}"));
            continue;
        }
        drop(stdin);

        let stderr_pipe = child.stderr.take();
        let stderr_handle = thread::spawn(move || -> String {
            let mut buf = String::new();
            if let Some(mut err) = stderr_pipe {
                let _ = err.read_to_string(&mut buf);
            }
            buf
        });

        let stdout_pipe = match child.stdout.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = stderr_handle.join();
                spawn_errors.push(format!("{program}: нет stdout"));
                continue;
            }
        };

        let reader = BufReader::new(stdout_pipe);
        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
            let Some(rest) = line.strip_prefix(CV_UI_STDOUT_PREFIX) else {
                continue;
            };
            let trimmed = rest.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(mut v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(obj) = v.as_object_mut() {
                    // Всегда подставляем runId потока — иначе рассинхрон с JS срывает completed/failed.
                    obj.insert(
                        "runId".to_string(),
                        serde_json::Value::String(run_id.clone()),
                    );
                }
                emit(v);
            }
        }

        let status = match child.wait() {
            Ok(s) => s,
            Err(e) => {
                let stderr_text = stderr_handle.join().unwrap_or_default();
                emit(serde_json::json!({
                    "schemaVersion": 1,
                    "channel": "cv-progress",
                    "runId": &run_id,
                    "status": "failed",
                    "message": format!("Ошибка ожидания процесса Python: {}", e),
                    "error": { "code": "WAIT_FAILED", "message": e.to_string() },
                    "exitCode": serde_json::Value::Null,
                    "stderrTail": stderr_tail_lines(&stderr_text, CV_STDERR_TAIL_LINES, CV_STDERR_TAIL_MAX_CHARS),
                    "tsMs": now_ms_u64(),
                }));
                return;
            }
        };

        let stderr_text = stderr_handle.join().unwrap_or_default();
        let exit_code = status.code();
        let success = status.success();

        let frames_result = list_debug_frames(&out_dir);
        let frames_json = match frames_result {
            Ok(frames) => serde_json::to_value(&frames).unwrap_or(serde_json::json!([])),
            Err(e) => {
                emit(serde_json::json!({
                    "schemaVersion": 1,
                    "channel": "cv-progress",
                    "runId": &run_id,
                    "status": "failed",
                    "message": format!("Не удалось прочитать кадры после анализа: {}", e),
                    "error": { "code": "FRAMES_LIST_FAILED", "message": e },
                    "exitCode": exit_code,
                    "stderrTail": stderr_tail_lines(&stderr_text, CV_STDERR_TAIL_LINES, CV_STDERR_TAIL_MAX_CHARS),
                    "tsMs": now_ms_u64(),
                }));
                return;
            }
        };

        let stderr_tail = stderr_tail_lines(&stderr_text, CV_STDERR_TAIL_LINES, CV_STDERR_TAIL_MAX_CHARS);
        if success {
            emit(serde_json::json!({
                "schemaVersion": 1,
                "channel": "cv-progress",
                "runId": &run_id,
                "status": "completed",
                "outDir": out_dir.to_string_lossy().to_string(),
                "message": "Анализ завершён",
                "frames": frames_json,
                "exitCode": exit_code,
                "stderrTail": stderr_tail,
                "tsMs": now_ms_u64(),
            }));
        } else {
            let detail = if !stderr_text.trim().is_empty() {
                truncate_utf8(stderr_text.trim(), 600)
            } else {
                format!("Python завершился с кодом {:?}", exit_code)
            };
            emit(serde_json::json!({
                "schemaVersion": 1,
                "channel": "cv-progress",
                "runId": &run_id,
                "status": "failed",
                "message": detail,
                "error": { "code": "PYTHON_EXIT", "message": detail },
                "exitCode": exit_code,
                "frames": frames_json,
                "stderrTail": stderr_tail,
                "tsMs": now_ms_u64(),
            }));
        }
        return;
    }

    emit(serde_json::json!({
        "schemaVersion": 1,
        "channel": "cv-progress",
        "runId": &run_id,
        "status": "failed",
        "message": format!("Не удалось запустить Python: {}", spawn_errors.join(" | ")),
        "error": { "code": "SPAWN_FAILED", "message": spawn_errors.join(" | ") },
        "tsMs": now_ms_u64(),
    }));
}

#[tauri::command]
fn start_cv_analysis(app: tauri::AppHandle, request: CvAnalyzeVideosRequest) -> Result<CvAnalysisStarted, String> {
    let inputs = collect_cv_analyze_input_paths(&request)?;
    let cv_root = resolve_cv_root_dir()?;
    let (run_id, out_dir) = create_unique_cv_run_dir(&cv_root, &inputs)?;
    let payload = build_cv_analyze_payload_json(&run_id, &out_dir, &inputs, &request)?;
    let script_path = resolve_python_script("cv_analyze_selected.py")?;

    if CV_ANALYSIS_IN_FLIGHT
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err(
            "Уже выполняется анализ. Дождитесь завершения или перезапустите приложение.".to_string(),
        );
    }

    let app_clone = app.clone();
    let run_id_thread = run_id.clone();
    let out_dir_thread = out_dir.clone();
    thread::Builder::new()
        .name("floorviz-cv-analysis".to_string())
        .spawn(move || {
            run_cv_analysis_job_worker(
                app_clone,
                script_path,
                payload,
                out_dir_thread,
                run_id_thread,
            );
        })
        .map_err(|e| {
            CV_ANALYSIS_IN_FLIGHT.store(false, Ordering::SeqCst);
            format!("Не удалось запустить поток анализа: {}", e)
        })?;

    Ok(CvAnalysisStarted {
        run_id,
        out_dir: out_dir.to_string_lossy().to_string(),
    })
}

#[tauri::command]
fn start_cv_tuner(app: tauri::AppHandle, request: CvAnalyzeVideosRequest) -> Result<CvAnalysisStarted, String> {
    let inputs = collect_cv_analyze_input_paths(&request)?;
    let cv_root = resolve_cv_root_dir()?;
    let (run_id, out_dir) = create_unique_cv_run_dir(&cv_root, &inputs)?;
    let payload = build_cv_analyze_payload_json(&run_id, &out_dir, &inputs, &request)?;
    let script_path = resolve_python_script("cv_tuner_extract_frames.py")?;

    if CV_ANALYSIS_IN_FLIGHT
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err(
            "Уже выполняется анализ. Дождитесь завершения или перезапустите приложение.".to_string(),
        );
    }

    let app_clone = app.clone();
    let run_id_thread = run_id.clone();
    let out_dir_thread = out_dir.clone();
    thread::Builder::new()
        .name("floorviz-cv-tuner".to_string())
        .spawn(move || {
            run_cv_analysis_job_worker(
                app_clone,
                script_path,
                payload,
                out_dir_thread,
                run_id_thread,
            );
        })
        .map_err(|e| {
            CV_ANALYSIS_IN_FLIGHT.store(false, Ordering::SeqCst);
            format!("Не удалось запустить поток раскадровки: {}", e)
        })?;

    Ok(CvAnalysisStarted {
        run_id,
        out_dir: out_dir.to_string_lossy().to_string(),
    })
}

fn resolve_cv_root_dir() -> Result<PathBuf, String> {
    let videos_dir = resolve_cv_videos_dir()?;
    videos_dir
        .parent()
        .map(|p| p.to_path_buf())
        .ok_or_else(|| "Не удалось определить корневую папку openCV (нет parent у openCV/videos).".to_string())
}

/// Проверка, что путь (или существующий префикс-предок) лежит внутри `dir` (для новых файлов).
fn path_is_under_dir(out_path: &Path, dir: &Path) -> bool {
    let Ok(root) = dir.canonicalize() else {
        return false;
    };
    let mut base = out_path;
    while let Some(p) = base.parent() {
        if p.as_os_str().is_empty() {
            break;
        }
        if let Ok(can) = p.canonicalize() {
            return can.starts_with(&root);
        }
        base = p;
    }
    false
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

/// Имя папки прогона: для одного файла `<stem>__HHMMSS`, для нескольких — `bulk_HHMMSS` (локальное время).
fn cv_local_hhmmss() -> String {
    Local::now().format("%H%M%S").to_string()
}

fn sanitize_cv_run_file_stem(stem: &str) -> String {
    const INVALID: &[char] = &['<', '>', ':', '"', '/', '\\', '|', '?', '*'];
    let s: String = stem
        .chars()
        .map(|c| if INVALID.contains(&c) { '_' } else { c })
        .filter(|c| !c.is_control())
        .collect();
    let s = s.trim().trim_end_matches('.');
    if s.is_empty() {
        "video".to_string()
    } else {
        s.to_string()
    }
}

fn make_cv_run_id(inputs: &[String]) -> String {
    let hhmmss = cv_local_hhmmss();
    if inputs.len() == 1 {
        let path = Path::new(&inputs[0]);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let base = sanitize_cv_run_file_stem(stem);
        format!("{}__{}", base, hhmmss)
    } else {
        format!("bulk_{}", hhmmss)
    }
}

/// Создаёт уникальную папку `openCV/.runs/cv/<run_id>/`. При коллизии добавляет суффикс `_1`, `_2`, …
fn create_unique_cv_run_dir(cv_root: &Path, inputs: &[String]) -> Result<(String, PathBuf), String> {
    let base_id = make_cv_run_id(inputs);
    let runs_cv = cv_root.join(".runs").join("cv");
    fs::create_dir_all(&runs_cv)
        .map_err(|e| format!("Не удалось создать каталог .runs/cv: {}", e))?;

    let mut run_id = base_id.clone();
    for n in 0u32..100_000 {
        if n > 0 {
            run_id = format!("{}_{}", base_id, n);
        }
        let out_dir = runs_cv.join(&run_id);
        if out_dir.exists() {
            continue;
        }
        fs::create_dir(&out_dir).map_err(|e| {
            format!(
                "Не удалось создать папку результата {}: {}",
                out_dir.display(),
                e
            )
        })?;
        return Ok((run_id, out_dir));
    }
    Err("Не удалось выделить уникальное имя папки прогона.".to_string())
}

fn now_ms_u64() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Папка прогона CV: родитель с `analysis_manifest.json` (например `openCV/.runs/cv/<stem>__HHMMSS/` или `bulk_HHMMSS/`).
fn find_cv_run_dir_with_manifest(frame_path: &Path) -> Option<PathBuf> {
    let mut dir = frame_path.parent()?.to_path_buf();
    loop {
        if dir.join("analysis_manifest.json").is_file() {
            return Some(dir);
        }
        if !dir.pop() {
            break;
        }
    }
    None
}

fn lookup_frame_label_from_manifest(run_dir: &Path, raw_path: &Path) -> String {
    let manifest_path = run_dir.join("analysis_manifest.json");
    let Ok(text) = fs::read_to_string(&manifest_path) else {
        return String::new();
    };
    let Ok(manifest_value): Result<serde_json::Value, _> = serde_json::from_str(&text) else {
        return String::new();
    };
    let frames = parse_manifest_v2_frames(&manifest_value);
    let raw_str = raw_path.to_string_lossy().to_string();
    let raw_canon = raw_path.canonicalize().ok();
    for frame in &frames {
        if frame.raw_frame_path == raw_str {
            return frame.label.clone();
        }
        if let (Some(ref a), Ok(b)) = (&raw_canon, PathBuf::from(&frame.raw_frame_path).canonicalize()) {
            if a == &b {
                return frame.label.clone();
            }
        }
    }
    String::new()
}

#[derive(Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct ArucoCalibrationStore {
    #[serde(default = "aruco_store_version_default")]
    version: u32,
    updated_at_ms: u64,
    #[serde(default)]
    frames: BTreeMap<String, ArucoCalibrationFrameRecord>,
}

fn aruco_store_version_default() -> u32 {
    1
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ArucoCalibrationFrameRecord {
    label: String,
    raw_frame_path: String,
    saved_at_ms: u64,
    result: serde_json::Value,
}

fn csv_escape_cell(s: &str) -> String {
    let needs = s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r');
    if needs {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn json_array_to_csv_string(arr: Option<&serde_json::Value>) -> String {
    let Some(a) = arr.and_then(|v| v.as_array()) else {
        return String::new();
    };
    a.iter()
        .filter_map(|v| v.as_i64().map(|n| n.to_string()).or_else(|| v.as_f64().map(|n| n.to_string())))
        .collect::<Vec<_>>()
        .join(";")
}

fn json_array_f64_csv(arr: Option<&serde_json::Value>) -> String {
    let Some(a) = arr.and_then(|v| v.as_array()) else {
        return String::new();
    };
    a.iter()
        .map(|v| {
            if v.is_null() {
                return String::new();
            }
            v.as_f64()
                .map(|x| format!("{:.3}", x))
                .or_else(|| v.as_i64().map(|n| n.to_string()))
                .unwrap_or_default()
        })
        .collect::<Vec<_>>()
        .join(";")
}

fn write_aruco_calibration_csv(path: &Path, store: &ArucoCalibrationStore) -> Result<(), String> {
    let mut lines: Vec<String> = Vec::new();
    lines.push(
        "saved_at_ms,frame_label,raw_frame_path,ok,message,detected_ids,ordered_ids,marker_size_mm,gap_mm,frame_w,frame_h,marker_id,bbox_width_px,bbox_height_px,mean_edge_px,edges_px,angles_deg,center_x,center_y".to_string(),
    );

    for rec in store.frames.values() {
        let result = &rec.result;
        let ok = result.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let message = result
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let detected = json_array_to_csv_string(result.get("detected_ids"));
        let ordered = json_array_to_csv_string(result.get("ordered_ids_tl_tr_br_bl"));
        let ms = result
            .get("marker_size_mm")
            .and_then(|v| v.as_f64())
            .map(|x| format!("{:.3}", x))
            .unwrap_or_default();
        let gap = result
            .get("gap_mm")
            .and_then(|v| v.as_f64())
            .map(|x| format!("{:.3}", x))
            .unwrap_or_default();
        let (fw, fh) = match result.get("first_frame_size").and_then(|v| v.as_array()) {
            Some(a) if a.len() >= 2 => (
                a[0].as_i64().map(|n| n.to_string()).unwrap_or_default(),
                a[1].as_i64().map(|n| n.to_string()).unwrap_or_default(),
            ),
            _ => (String::new(), String::new()),
        };

        let markers = result.get("markers").and_then(|v| v.as_array());
        let Some(markers) = markers else {
            let row = format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                rec.saved_at_ms,
                csv_escape_cell(&rec.label),
                csv_escape_cell(&rec.raw_frame_path),
                ok,
                csv_escape_cell(message),
                csv_escape_cell(&detected),
                csv_escape_cell(&ordered),
                ms,
                gap,
                fw,
                fh,
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                ""
            );
            lines.push(row);
            continue;
        };

        if markers.is_empty() {
            let row = format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                rec.saved_at_ms,
                csv_escape_cell(&rec.label),
                csv_escape_cell(&rec.raw_frame_path),
                ok,
                csv_escape_cell(message),
                csv_escape_cell(&detected),
                csv_escape_cell(&ordered),
                ms,
                gap,
                fw,
                fh,
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                ""
            );
            lines.push(row);
            continue;
        }

        for m in markers {
            let mid = m
                .get("id")
                .and_then(|v| v.as_i64())
                .map(|n| n.to_string())
                .unwrap_or_default();
            let bw = m
                .get("bbox_width_px")
                .and_then(|v| v.as_f64())
                .map(|x| format!("{:.3}", x))
                .unwrap_or_default();
            let bh = m
                .get("bbox_height_px")
                .and_then(|v| v.as_f64())
                .map(|x| format!("{:.3}", x))
                .unwrap_or_default();
            let me = m
                .get("mean_edge_px")
                .and_then(|v| v.as_f64())
                .map(|x| format!("{:.3}", x))
                .unwrap_or_default();
            let edges = json_array_f64_csv(m.get("edges_px"));
            let angles = json_array_f64_csv(m.get("angles_deg"));
            let (cx, cy) = match m.get("center_px").and_then(|v| v.as_array()) {
                Some(a) if a.len() >= 2 => (
                    a[0].as_f64().map(|x| format!("{:.3}", x)).unwrap_or_default(),
                    a[1].as_f64().map(|x| format!("{:.3}", x)).unwrap_or_default(),
                ),
                _ => (String::new(), String::new()),
            };

            let row = format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                rec.saved_at_ms,
                csv_escape_cell(&rec.label),
                csv_escape_cell(&rec.raw_frame_path),
                ok,
                csv_escape_cell(message),
                csv_escape_cell(&detected),
                csv_escape_cell(&ordered),
                ms,
                gap,
                fw,
                fh,
                csv_escape_cell(&mid),
                csv_escape_cell(&bw),
                csv_escape_cell(&bh),
                csv_escape_cell(&me),
                csv_escape_cell(&edges),
                csv_escape_cell(&angles),
                csv_escape_cell(&cx),
                csv_escape_cell(&cy)
            );
            lines.push(row);
        }
    }

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&[0xEF, 0xBB, 0xBF]); // UTF-8 BOM for Excel
    out.extend_from_slice(lines.join("\n").as_bytes());
    out.push(b'\n');
    fs::write(path, out).map_err(|e| format!("Не удалось записать CSV: {}", e))?;
    Ok(())
}

fn json_eval_summary_num(summary: Option<&serde_json::Map<String, serde_json::Value>>, key: &str) -> String {
    summary
        .and_then(|m| m.get(key))
        .and_then(|v| {
            v.as_f64()
                .map(|x| format!("{:.8}", x))
                .or_else(|| v.as_i64().map(|n| n.to_string()))
        })
        .unwrap_or_default()
}

fn write_aruco_evaluation_csv(path: &Path, store: &ArucoCalibrationStore) -> Result<(), String> {
    let mut lines: Vec<String> = Vec::new();
    lines.push(
        "saved_at_ms,frame_label,raw_frame_path,method,mean_abs_error_width_mm,mean_abs_error_height_mm,mean_abs_error_center_distance_mm,rms_error_width_mm,rms_error_height_mm,rms_error_center_distance_mm,comparison_overall".to_string(),
    );

    for rec in store.frames.values() {
        let result = &rec.result;
        let Some(ev) = result.get("evaluation").and_then(|v| v.as_object()) else {
            continue;
        };
        let comp = ev
            .get("comparison")
            .and_then(|c| c.get("overall"))
            .and_then(|v| v.as_str())
            .unwrap_or("");

        for (method_key, method_label) in [("from_centers", "from_centers"), ("from_corners", "from_corners")] {
            let part = ev.get(method_key).and_then(|v| v.as_object());
            let summary = part.and_then(|p| p.get("summary")).and_then(|s| s.as_object());
            let row = format!(
                "{},{},{},{},{},{},{},{},{},{},{}",
                rec.saved_at_ms,
                csv_escape_cell(&rec.label),
                csv_escape_cell(&rec.raw_frame_path),
                method_label,
                json_eval_summary_num(summary, "mean_abs_error_width_mm"),
                json_eval_summary_num(summary, "mean_abs_error_height_mm"),
                json_eval_summary_num(summary, "mean_abs_error_center_distance_mm"),
                json_eval_summary_num(summary, "rms_error_width_mm"),
                json_eval_summary_num(summary, "rms_error_height_mm"),
                json_eval_summary_num(summary, "rms_error_center_distance_mm"),
                csv_escape_cell(comp)
            );
            lines.push(row);
        }
    }

    if lines.len() <= 1 {
        return Ok(());
    }

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
    out.extend_from_slice(lines.join("\n").as_bytes());
    out.push(b'\n');
    fs::write(path, out).map_err(|e| format!("Не удалось записать aruco_evaluation.csv: {}", e))?;
    Ok(())
}

fn save_aruco_calibration_to_run_dir(
    run_dir: &Path,
    raw_path: &Path,
    label: &str,
    result: serde_json::Value,
) -> Result<(), String> {
    let json_path = run_dir.join("aruco_calibration.json");
    let csv_path = run_dir.join("aruco_calibration.csv");

    let key = raw_path
        .canonicalize()
        .unwrap_or_else(|_| raw_path.to_path_buf())
        .to_string_lossy()
        .to_string();

    let mut store: ArucoCalibrationStore = if json_path.is_file() {
        let text = fs::read_to_string(&json_path).map_err(|e| format!("Не удалось прочитать aruco_calibration.json: {}", e))?;
        serde_json::from_str(&text).unwrap_or_else(|_| ArucoCalibrationStore {
            version: 1,
            updated_at_ms: 0,
            frames: BTreeMap::new(),
        })
    } else {
        ArucoCalibrationStore {
            version: 1,
            updated_at_ms: 0,
            frames: BTreeMap::new(),
        }
    };

    let ts = now_ms_u64();
    store.updated_at_ms = ts;
    store.frames.insert(
        key,
        ArucoCalibrationFrameRecord {
            label: label.to_string(),
            raw_frame_path: raw_path.to_string_lossy().to_string(),
            saved_at_ms: ts,
            result,
        },
    );

    let json_text = serde_json::to_string_pretty(&store)
        .map_err(|e| format!("Не удалось сериализовать aruco_calibration.json: {}", e))?;
    fs::write(&json_path, json_text).map_err(|e| format!("Не удалось записать aruco_calibration.json: {}", e))?;

    write_aruco_calibration_csv(&csv_path, &store)?;
    let eval_path = run_dir.join("aruco_evaluation.csv");
    write_aruco_evaluation_csv(&eval_path, &store)?;
    Ok(())
}

fn run_python_script_in_dir(script_path: &Path, payload: &str, work_dir: &Path) -> Result<String, String> {
    let candidates: Vec<(&str, Vec<&str>)> = vec![("python3", vec![]), ("py", vec!["-3"]), ("python", vec![])];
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
            .env("PYTHONUNBUFFERED", "1")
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

fn list_debug_frames(out_dir: &Path) -> Result<Vec<CvAnalyzeFrameDto>, String> {
    let manifest_path = out_dir.join("analysis_manifest.json");
    if manifest_path.is_file() {
        let raw =
            fs::read_to_string(&manifest_path).map_err(|e| format!("Не удалось прочитать manifest: {}", e))?;
        let parsed_value: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("Не удалось разобрать manifest: {}", e))?;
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

        let mut frames = parse_manifest_v2_frames(&parsed_value);
        for f in &mut frames {
            f.raw_frame_path = absolutize(&f.raw_frame_path);
            f.debug_frame_path = absolutize(&f.debug_frame_path);
            f.debug_mask_path = absolutize(&f.debug_mask_path);
        }
        let frames: Vec<_> = frames
            .into_iter()
            .filter(|f| !f.label.is_empty())
            .map(CvAnalyzeFrameDto::from)
            .collect();

        if !frames.is_empty() {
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
            if !p.is_file() {
                return false;
            }
            let name = p
                .file_name()
                .and_then(|v| v.to_str())
                .unwrap_or("")
                .to_lowercase();
            name.ends_with("_frame_debug.png") || name.ends_with("_frame_raw.png")
        })
        .collect();

    entries.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

    let mut frames = Vec::new();
    for p in entries {
        let file_name = p.file_name().and_then(|v| v.to_str()).unwrap_or("").to_string();
        let lower = file_name.to_lowercase();
        let is_debug = lower.ends_with("_frame_debug.png");
        let label = if is_debug {
            file_name
                .strip_suffix("_frame_debug.png")
                .unwrap_or(&file_name)
                .to_string()
        } else {
            file_name
                .strip_suffix("_frame_raw.png")
                .unwrap_or(&file_name)
                .to_string()
        };
        let raw_name = if is_debug {
            file_name.replace("_frame_debug.png", "_frame_raw.png")
        } else {
            file_name.clone()
        };
        let raw_path = frames_dir.join(raw_name);
        let mask_name = if is_debug {
            file_name.replace("_frame_debug.png", "_frame_mask.png")
        } else {
            file_name.replace("_frame_raw.png", "_frame_mask.png")
        };
        let mask_path = masks_dir.join(mask_name);
        let debug_path = if is_debug {
            p.to_string_lossy().to_string()
        } else {
            String::new()
        };
        frames.push(CvAnalyzeFrameDto {
            raw_frame_path: if raw_path.is_file() {
                raw_path.to_string_lossy().to_string()
            } else {
                String::new()
            },
            debug_frame_path: debug_path,
            debug_mask_path: mask_path.to_string_lossy().to_string(),
            label,
            video_file: None,
            roi_x0: None,
            roi_x1: None,
            roi_y0: None,
            roi_y1: None,
            y_weighted_exg: None,
            y_ridge_mean: None,
            y_mask_median: None,
            y_gauss_subpixel: None,
            line_k: None,
            line_b: None,
            line_center_x: None,
            line_center_y: None,
            line_center_x_mm: None,
            line_center_y_mm: None,
            floor_height_a: None,
            floor_height_b: None,
            floor_height_c: None,
            y_weighted_exg_floor_mm: None,
            y_ridge_mean_floor_mm: None,
            y_mask_median_floor_mm: None,
            y_gauss_subpixel_floor_mm: None,
            line_center_floor_mm: None,
            homography_ok: None,
            calibration_frame_idx: None,
            calibration_mae_mm: None,
            calibration_method: None,
            calibration_failure_reason: None,
            homography_image_to_world: None,
            h_source: None,
            bbox_x0: None,
            bbox_y0: None,
            bbox_x1: None,
            bbox_y1: None,
            event_id: String::new(),
            event_status: String::new(),
            video_time_s: None,
        });
    }
    Ok(frames)
}

/// Пиксели → мм в плоскости мишени (как cv2.perspectiveTransform с H image→world).
fn cv_pixel_to_world_mm(h: &[[f64; 3]; 3], x: f64, y: f64) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let xp = h[0][0] * x + h[0][1] * y + h[0][2];
    let yp = h[1][0] * x + h[1][1] * y + h[1][2];
    let wp = h[2][0] * x + h[2][1] * y + h[2][2];
    if !wp.is_finite() || wp.abs() < 1e-12 {
        return None;
    }
    Some((xp / wp, yp / wp))
}

fn homography_to_mat3(h: &Vec<Vec<f64>>) -> Option<[[f64; 3]; 3]> {
    if h.len() != 3 {
        return None;
    }
    let mut m = [[0f64; 3]; 3];
    for i in 0..3 {
        let row = h.get(i)?.as_slice();
        if row.len() != 3 {
            return None;
        }
        for j in 0..3 {
            m[i][j] = row[j];
        }
    }
    Some(m)
}

fn floor_height_mm_plane(a: f64, b: f64, c: f64, x_mm: f64, y_mm: f64) -> Option<f64> {
    if !x_mm.is_finite() || !y_mm.is_finite() {
        return None;
    }
    let h = a * x_mm + b * y_mm + c;
    if h.is_finite() {
        Some(h)
    } else {
        None
    }
}

fn backup_analysis_manifest(manifest_path: &std::path::Path) -> Result<(), String> {
    if !manifest_path.is_file() {
        return Ok(());
    }
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let backup = manifest_path.with_file_name(format!(
        "analysis_manifest.backup.{}.json",
        ts
    ));
    fs::copy(manifest_path, &backup).map_err(|e| format!("Не удалось создать backup manifest: {}", e))?;
    Ok(())
}

fn write_json_atomic(path: &std::path::Path, value: &serde_json::Value) -> Result<(), String> {
    let serialized = serde_json::to_string_pretty(value).map_err(|e| format!("JSON: {}", e))?;
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, serialized).map_err(|e| format!("Запись tmp: {}", e))?;
    #[cfg(unix)]
    {
        fs::rename(&tmp, path).map_err(|e| format!("rename: {}", e))?;
    }
    #[cfg(not(unix))]
    {
        if path.exists() {
            fs::remove_file(path).map_err(|e| format!("remove old: {}", e))?;
        }
        fs::rename(&tmp, path).map_err(|e| format!("rename: {}", e))?;
    }
    Ok(())
}

fn patch_result_block_y_world_floor(
    block: &mut serde_json::Value,
    y_new: f64,
    h3: Option<&[[f64; 3]; 3]>,
    floor_abc: Option<(f64, f64, f64)>,
) {
    let Some(pixel) = block.get_mut("pixel").and_then(|p| p.as_object_mut()) else {
        return;
    };
    let x = pixel.get("x").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
    if !x.is_finite() || !y_new.is_finite() {
        return;
    }
    pixel.insert("y".to_string(), serde_json::json!(y_new));

    let world = match h3 {
        Some(h) => match cv_pixel_to_world_mm(h, x, y_new) {
            Some((xmm, ymm)) => serde_json::json!({ "x": xmm, "y": ymm }),
            None => serde_json::json!({ "x": serde_json::Value::Null, "y": serde_json::Value::Null }),
        },
        None => serde_json::json!({ "x": serde_json::Value::Null, "y": serde_json::Value::Null }),
    };
    if let Some(o) = block.as_object_mut() {
        o.insert("worldMm".to_string(), world);
    }

    let floor_v = match (h3, floor_abc) {
        (Some(h), Some((a, b, c))) => {
            if let Some((xmm, ymm)) = cv_pixel_to_world_mm(h, x, y_new) {
                floor_height_mm_plane(a, b, c, xmm, ymm)
                    .map(serde_json::Value::from)
                    .unwrap_or(serde_json::Value::Null)
            } else {
                serde_json::Value::Null
            }
        }
        _ => serde_json::Value::Null,
    };
    if let Some(o) = block.as_object_mut() {
        o.insert("floorMm".to_string(), floor_v);
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PatchCvEventCenterYRequest {
    run_id: String,
    event_id: String,
    /// JS: manualYpx
    #[serde(rename = "manualYpx")]
    manual_y_px: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PatchCvEventStatusRequest {
    run_id: String,
    event_id: String,
    /// "ok" | "bad" (как в manifest)
    status: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DeleteCvEventRequest {
    run_id: String,
    event_id: String,
}

#[tauri::command]
fn patch_cv_manifest_event_center_y(request: PatchCvEventCenterYRequest) -> Result<(), String> {
    let rid = request.run_id.trim();
    let eid = request.event_id.trim();
    if rid.is_empty() || eid.is_empty() {
        return Err("Пустой runId или eventId.".to_string());
    }
    if !request.manual_y_px.is_finite() {
        return Err("manualY_px должно быть конечным числом.".to_string());
    }
    let cv_root = resolve_cv_root_dir()?;
    let runs_dir = cv_root.join(".runs").join("cv");
    let out_dir = runs_dir.join(rid);
    if !is_path_inside_dir(&out_dir, &runs_dir) {
        return Err("Некорректный прогон.".to_string());
    }
    let manifest_path = out_dir.join("analysis_manifest.json");
    if !manifest_path.is_file() {
        return Err("analysis_manifest.json не найден.".to_string());
    }
    let raw = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
    let mut root: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("manifest JSON: {}", e))?;
    let calibration = root.get("calibration");
    let h_mat = calibration
        .and_then(|c| c.get("homographyImageToWorld"))
        .and_then(|v| v.as_array())
        .and_then(|rows| {
            let mut v = Vec::new();
            for r in rows {
                let row = r.as_array()?;
                let mut rr = Vec::new();
                for x in row {
                    rr.push(x.as_f64()?);
                }
                v.push(rr);
            }
            Some(v)
        });
    let h3 = h_mat.as_ref().and_then(|m| homography_to_mat3(m));

    let floor_plane = calibration.and_then(|c| c.get("floorPlane"));
    let floor_abc = floor_plane.and_then(|fp| {
        let a = fp.get("a")?.as_f64()?;
        let b = fp.get("b")?.as_f64()?;
        let c = fp.get("c")?.as_f64()?;
        Some((a, b, c))
    });

    let Some(events) = root.get_mut("events").and_then(|e| e.as_array_mut()) else {
        return Err("manifest: нет events[].".to_string());
    };

    let mut found = false;
    for ev in events.iter_mut() {
        let ev_id = ev
            .get("eventId")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if ev_id != eid {
            continue;
        }
        found = true;
        let Some(result) = ev.get_mut("result").and_then(|r| r.as_object_mut()) else {
            return Err("Событие без result.".to_string());
        };
        for key in ["weightedExg", "maskMedian", "lineCenter"] {
            if let Some(block) = result.get_mut(key) {
                patch_result_block_y_world_floor(
                    block,
                    request.manual_y_px,
                    h3.as_ref(),
                    floor_abc,
                );
            }
        }
        break;
    }
    if !found {
        return Err(format!("Событие {} не найдено.", eid));
    }

    backup_analysis_manifest(&manifest_path)?;
    write_json_atomic(&manifest_path, &root)?;
    Ok(())
}

#[tauri::command]
fn patch_cv_manifest_event_status(request: PatchCvEventStatusRequest) -> Result<(), String> {
    let rid = request.run_id.trim();
    let eid = request.event_id.trim();
    if rid.is_empty() || eid.is_empty() {
        return Err("Пустой runId или eventId.".to_string());
    }
    let st = request.status.trim().to_lowercase();
    if st != "ok" && st != "bad" {
        return Err("status должен быть ok или bad.".to_string());
    }
    let cv_root = resolve_cv_root_dir()?;
    let runs_dir = cv_root.join(".runs").join("cv");
    let out_dir = runs_dir.join(rid);
    if !is_path_inside_dir(&out_dir, &runs_dir) {
        return Err("Некорректный прогон.".to_string());
    }
    let manifest_path = out_dir.join("analysis_manifest.json");
    if !manifest_path.is_file() {
        return Err("analysis_manifest.json не найден.".to_string());
    }
    let raw = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
    let mut root: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("manifest JSON: {}", e))?;
    let Some(events) = root.get_mut("events").and_then(|e| e.as_array_mut()) else {
        return Err("manifest: нет events[].".to_string());
    };
    let mut found = false;
    for ev in events.iter_mut() {
        let ev_id = ev
            .get("eventId")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if ev_id != eid {
            continue;
        }
        found = true;
        if let Some(obj) = ev.as_object_mut() {
            obj.insert("status".to_string(), serde_json::json!(st));
        }
        break;
    }
    if !found {
        return Err(format!("Событие {} не найдено.", eid));
    }
    backup_analysis_manifest(&manifest_path)?;
    write_json_atomic(&manifest_path, &root)?;
    Ok(())
}

#[tauri::command]
fn delete_cv_manifest_event(request: DeleteCvEventRequest) -> Result<(), String> {
    let rid = request.run_id.trim();
    let eid = request.event_id.trim();
    if rid.is_empty() || eid.is_empty() {
        return Err("Пустой runId или eventId.".to_string());
    }
    let cv_root = resolve_cv_root_dir()?;
    let runs_dir = cv_root.join(".runs").join("cv");
    let out_dir = runs_dir.join(rid);
    if !is_path_inside_dir(&out_dir, &runs_dir) {
        return Err("Некорректный прогон.".to_string());
    }
    let manifest_path = out_dir.join("analysis_manifest.json");
    if !manifest_path.is_file() {
        return Err("analysis_manifest.json не найден.".to_string());
    }
    let raw = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
    let mut root: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("manifest JSON: {}", e))?;
    let Some(events) = root.get_mut("events").and_then(|e| e.as_array_mut()) else {
        return Err("manifest: нет events[].".to_string());
    };
    let before = events.len();
    events.retain(|ev| {
        ev.get("eventId")
            .and_then(|v| v.as_str())
            .map(|s| s != eid)
            .unwrap_or(true)
    });
    if events.len() == before {
        return Err(format!("Событие {} не найдено.", eid));
    }
    backup_analysis_manifest(&manifest_path)?;
    write_json_atomic(&manifest_path, &root)?;
    Ok(())
}

#[tauri::command]
fn analyze_cv_videos(request: CvAnalyzeVideosRequest) -> Result<CvAnalyzeResult, String> {
    let inputs = collect_cv_analyze_input_paths(&request)?;
    let cv_root = resolve_cv_root_dir()?;
    let (run_id, out_dir) = create_unique_cv_run_dir(&cv_root, &inputs)?;

    let script_path = resolve_python_script("cv_analyze_selected.py")?;
    let payload = build_cv_analyze_payload_json(&run_id, &out_dir, &inputs, &request)?;

    let _raw = run_python_script_in_dir(&script_path, &payload, &out_dir)?;

    let frames = list_debug_frames(&out_dir)?;
    Ok(CvAnalyzeResult {
        run_id,
        out_dir: out_dir.to_string_lossy().to_string(),
        frames,
        saved_annotations: None,
    })
}

#[tauri::command]
fn load_cv_run_frames(run_id: String) -> Result<CvAnalyzeResult, String> {
    let rid = run_id.trim();
    if rid.is_empty() {
        return Err("Пустой runId.".to_string());
    }
    if rid.contains('/') || rid.contains('\\') || rid.contains("..") {
        return Err("Некорректный runId.".to_string());
    }
    let cv_root = resolve_cv_root_dir()?;
    let runs_dir = cv_root.join(".runs").join("cv");
    let out_dir = runs_dir.join(rid);
    if !out_dir.is_dir() {
        return Err(format!("Прогон не найден: {}", rid));
    }
    if !is_path_inside_dir(&out_dir, &runs_dir) {
        return Err("Путь прогона вне openCV/.runs/cv.".to_string());
    }
    let frames = list_debug_frames(&out_dir)?;
    let annotations_path = out_dir.join("tuner_points_annotations.json");
    let saved_annotations = if annotations_path.is_file() {
        fs::read_to_string(&annotations_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
    } else {
        None
    };
    Ok(CvAnalyzeResult {
        run_id: rid.to_string(),
        out_dir: out_dir.to_string_lossy().to_string(),
        frames,
        saved_annotations,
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

    let calibration = default_calibration_profile();
    let marker_size_mm = request.marker_size_mm.unwrap_or(calibration.marker_size_mm);
    let gap_mm = request.gap_mm.unwrap_or(calibration.gap_mm);
    let expected_markers = request
        .expected_markers
        .unwrap_or(i64::from(calibration.expected_markers))
        .max(1);
    let aruco_dict_name = request
        .aruco_dict_name
        .unwrap_or_else(|| calibration.aruco_dict_name.to_string());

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

    if let Some(run_dir) = find_cv_run_dir_with_manifest(&image_path) {
        let label = lookup_frame_label_from_manifest(&run_dir, &image_path);
        if let Err(e) = save_aruco_calibration_to_run_dir(&run_dir, &image_path, &label, parsed.clone()) {
            eprintln!("[floorviz] aruco_calibration save: {}", e);
        }
    }

    Ok(parsed)
}

#[tauri::command]
fn detect_aruco_video_sampled(request: ArucoVideoSampleRequest) -> Result<serde_json::Value, String> {
    let cv_root = resolve_cv_root_dir()?;
    if request.video_paths.is_empty() {
        return Err("Нужен хотя бы один путь к видео.".to_string());
    }
    for vp in &request.video_paths {
        let p = PathBuf::from(vp);
        if !p.is_file() {
            return Err(format!("Видео не найдено: {}", vp));
        }
        if !is_path_inside_dir(&p, &cv_root) {
            return Err(format!("Запрещено: файл вне openCV/: {}", vp));
        }
    }

    let calibration = default_calibration_profile();
    let marker_size_mm = request.marker_size_mm.unwrap_or(calibration.marker_size_mm);
    let gap_mm = request.gap_mm.unwrap_or(calibration.gap_mm);
    let expected_markers = request
        .expected_markers
        .unwrap_or(i64::from(calibration.expected_markers))
        .max(1);
    let aruco_dict_name = request
        .aruco_dict_name
        .clone()
        .unwrap_or_else(|| calibration.aruco_dict_name.to_string());
    let frame_stride = request.frame_stride.unwrap_or(10).max(1);

    let script_path = resolve_python_script("aruco_calibration.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "mode": "video_sample",
        "videoPaths": request.video_paths,
        "frameStride": frame_stride,
        "markerSizeMm": marker_size_mm,
        "gapMm": gap_mm,
        "expectedMarkers": expected_markers,
        "arucoDictName": aruco_dict_name
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script(&script_path, &payload)?;
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;

    if let Some(ref out_str) = request.output_json_path {
        let out_path = PathBuf::from(out_str);
        if !path_is_under_dir(&out_path, &cv_root) {
            return Err("outputJsonPath должен быть внутри openCV/.".to_string());
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("Не удалось создать папку для JSON: {}", e))?;
        }
        let pretty = serde_json::to_string_pretty(&parsed)
            .map_err(|e| format!("Не удалось сериализовать JSON: {}", e))?;
        fs::write(&out_path, pretty).map_err(|e| format!("Не удалось записать aruco JSON: {}", e))?;
    }

    Ok(parsed)
}

#[tauri::command]
fn save_cv_tuner_points_json(request: SaveCvTunerPointsRequest) -> Result<SaveCvTunerPointsResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    if request.out_dir.trim().is_empty() {
        return Err("Пустой outDir.".to_string());
    }
    let out_dir = PathBuf::from(request.out_dir.trim());
    if !path_is_under_dir(&out_dir, &cv_root) {
        return Err("outDir должен быть внутри openCV/.".to_string());
    }
    if !out_dir.is_dir() {
        return Err(format!("Папка outDir не найдена: {}", out_dir.to_string_lossy()));
    }

    #[derive(Clone)]
    struct FrameMerged {
        frame_key: String,
        label: Option<String>,
        raw_frame_path: Option<String>,
        video_path: Option<String>,
    }
    #[derive(Clone)]
    struct PolygonMerged {
        frame_key: String,
        is_complete: bool,
        points: Vec<(f64, f64)>,
    }

    let resolve_video_path = |video_file: Option<&str>| -> Option<String> {
        let vf = video_file?.trim();
        if vf.is_empty() {
            return None;
        }
        for vp in &request.video_paths {
            let vpt = vp.trim();
            if vpt.is_empty() {
                continue;
            }
            if vpt == vf {
                return Some(vpt.to_string());
            }
            let name = Path::new(vpt)
                .file_name()
                .and_then(|v| v.to_str())
                .unwrap_or("");
            if name == vf {
                return Some(vpt.to_string());
            }
        }
        Some(vf.to_string())
    };

    let mut merged_frames: BTreeMap<String, FrameMerged> = BTreeMap::new();
    let mut merged_polygons: BTreeMap<String, PolygonMerged> = BTreeMap::new();

    let out_path = out_dir.join("tuner_points_annotations.json");
    if out_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&out_path) {
            if let Ok(existing) = serde_json::from_str::<serde_json::Value>(&raw) {
                let mut old_videos_by_id: BTreeMap<usize, String> = BTreeMap::new();
                if let Some(videos) = existing.get("videos").and_then(|v| v.as_array()) {
                    for v in videos {
                        let id = v.get("id").and_then(|x| x.as_u64()).map(|x| x as usize);
                        let path = v.get("path").and_then(|x| x.as_str()).map(|s| s.to_string());
                        if let (Some(idv), Some(pathv)) = (id, path) {
                            old_videos_by_id.insert(idv, pathv);
                        }
                    }
                }

                let mut old_frame_key_by_id: BTreeMap<usize, String> = BTreeMap::new();
                if let Some(frames) = existing.get("frames").and_then(|v| v.as_array()) {
                    for f in frames {
                        let Some(frame_key) = f.get("frameKey").and_then(|x| x.as_str()) else {
                            continue;
                        };
                        let fk = frame_key.trim().to_string();
                        if fk.is_empty() {
                            continue;
                        }
                        let fid = f.get("id").and_then(|x| x.as_u64()).map(|x| x as usize);
                        if let Some(fidv) = fid {
                            old_frame_key_by_id.insert(fidv, fk.clone());
                        }
                        let label = f.get("label").and_then(|x| x.as_str()).map(|s| s.to_string());
                        let raw_frame_path = f
                            .get("rawFramePath")
                            .and_then(|x| x.as_str())
                            .map(|s| s.to_string());
                        let video_path = f
                            .get("videoId")
                            .and_then(|x| x.as_u64())
                            .and_then(|x| old_videos_by_id.get(&(x as usize)).cloned());
                        merged_frames.insert(
                            fk.clone(),
                            FrameMerged {
                                frame_key: fk,
                                label,
                                raw_frame_path,
                                video_path,
                            },
                        );
                    }
                }

                if let Some(polygons) = existing.get("polygons").and_then(|v| v.as_array()) {
                    for p in polygons {
                        let Some(frame_id) = p.get("frameId").and_then(|x| x.as_u64()) else {
                            continue;
                        };
                        let Some(frame_key) = old_frame_key_by_id.get(&(frame_id as usize)).cloned() else {
                            continue;
                        };
                        let mut pts: Vec<(f64, f64)> = Vec::new();
                        if let Some(arr) = p.get("points").and_then(|x| x.as_array()) {
                            for pp in arr {
                                if let Some(pair) = pp.as_array() {
                                    if pair.len() >= 2 {
                                        let x = pair[0].as_f64().unwrap_or(f64::NAN);
                                        let y = pair[1].as_f64().unwrap_or(f64::NAN);
                                        if x.is_finite() && y.is_finite() {
                                            pts.push((x, y));
                                        }
                                    }
                                }
                            }
                        }
                        if pts.is_empty() {
                            continue;
                        }
                        merged_polygons.insert(
                            frame_key.clone(),
                            PolygonMerged {
                                frame_key,
                                is_complete: p.get("isComplete").and_then(|x| x.as_bool()).unwrap_or(false),
                                points: pts,
                            },
                        );
                    }
                }
            }
        }
    }

    for f in &request.frames {
        let fk = f.frame_key.trim();
        if fk.is_empty() {
            continue;
        }
        merged_frames.insert(
            fk.to_string(),
            FrameMerged {
                frame_key: fk.to_string(),
                label: Some(f.label.clone()),
                raw_frame_path: Some(f.raw_frame_path.clone()),
                video_path: resolve_video_path(f.video_file.as_deref()),
            },
        );
    }

    for poly in &request.polygons {
        let fk = poly.frame_key.trim();
        if fk.is_empty() {
            continue;
        }
        let pts: Vec<(f64, f64)> = poly
            .points
            .iter()
            .filter(|p| p.x.is_finite() && p.y.is_finite())
            .map(|p| (p.x, p.y))
            .collect();
        if pts.is_empty() {
            continue;
        }
        merged_polygons.insert(
            fk.to_string(),
            PolygonMerged {
                frame_key: fk.to_string(),
                is_complete: poly.is_complete,
                points: pts,
            },
        );
    }

    let mut video_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut videos_json: Vec<serde_json::Value> = Vec::new();
    for p in &request.video_paths {
        let key = p.trim().to_string();
        if key.is_empty() || video_index.contains_key(&key) {
            continue;
        }
        let idx = videos_json.len();
        let name = Path::new(&key)
            .file_name()
            .and_then(|v| v.to_str())
            .unwrap_or("")
            .to_string();
        videos_json.push(serde_json::json!({
            "id": idx,
            "name": name,
            "path": key,
        }));
        video_index.insert(key, idx);
    }
    for f in merged_frames.values() {
        let Some(vp) = f.video_path.as_ref() else {
            continue;
        };
        if video_index.contains_key(vp) {
            continue;
        }
        let idx = videos_json.len();
        let name = Path::new(vp)
            .file_name()
            .and_then(|v| v.to_str())
            .unwrap_or("")
            .to_string();
        videos_json.push(serde_json::json!({
            "id": idx,
            "name": name,
            "path": vp,
        }));
        video_index.insert(vp.clone(), idx);
    }

    let mut frame_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut frames_json: Vec<serde_json::Value> = Vec::new();
    for f in merged_frames.values() {
        let frame_id = frames_json.len();
        frame_index.insert(f.frame_key.clone(), frame_id);
        let video_id = f
            .video_path
            .as_ref()
            .and_then(|vp| video_index.get(vp).copied());
        frames_json.push(serde_json::json!({
            "id": frame_id,
            "frameKey": f.frame_key,
            "label": f.label.clone().unwrap_or_else(|| f.frame_key.clone()),
            "rawFramePath": f.raw_frame_path.clone().unwrap_or_default(),
            "videoId": video_id,
        }));
    }

    let mut polygons_json: Vec<serde_json::Value> = Vec::new();
    for p in merged_polygons.values() {
        let Some(frame_id) = frame_index.get(&p.frame_key).copied() else {
            continue;
        };
        let pts: Vec<serde_json::Value> = p
            .points
            .iter()
            .map(|(x, y)| serde_json::json!([x, y]))
            .collect();
        if pts.is_empty() {
            continue;
        }
        polygons_json.push(serde_json::json!({
            "frameId": frame_id,
            "isComplete": p.is_complete,
            "points": pts,
        }));
    }

    let payload = serde_json::json!({
        "schemaVersion": 1,
        "kind": "cv_tuner_points",
        "meta": {
            "createdAtMs": now_ms_u64(),
            "runId": request.run_id,
            "frameStride": request.frame_stride.unwrap_or(1).max(1),
            "roi": {
                "centerWidthPercent": request.roi_center_width_percent.unwrap_or(40.0),
                "yStartPercent": request.roi_y_start_percent.unwrap_or(0.0),
                "yEndPercent": request.roi_y_end_percent.unwrap_or(100.0),
                "centerWidthFrac": (request.roi_center_width_percent.unwrap_or(40.0) / 100.0),
                "yStartFrac": (request.roi_y_start_percent.unwrap_or(0.0) / 100.0),
                "yEndFrac": (request.roi_y_end_percent.unwrap_or(100.0) / 100.0),
            }
        },
        "videos": videos_json,
        "frames": frames_json,
        "polygons": polygons_json,
    });

    let pretty = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Не удалось сериализовать JSON разметки: {}", e))?;
    fs::write(&out_path, pretty).map_err(|e| format!("Не удалось записать JSON разметки: {}", e))?;

    Ok(SaveCvTunerPointsResponse {
        output_path: out_path.to_string_lossy().to_string(),
        frames_count: payload
            .get("frames")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0),
        polygons_count: payload
            .get("polygons")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0),
    })
}

#[tauri::command]
fn export_cv_points_analysis_parquet(
    request: CvPointsAnalysisRequest,
) -> Result<CvPointsAnalysisResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }

    let run_id = request
        .run_id
        .unwrap_or_else(|| {
            run_dir
                .file_name()
                .and_then(|v| v.to_str())
                .unwrap_or("")
                .to_string()
        })
        .trim()
        .to_string();
    let annotations_name = request
        .annotations_file_name
        .unwrap_or_else(|| "tuner_points_annotations.json".to_string());
    let output_name = request
        .output_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());

    let script_path = resolve_python_script("cv_points_metrics_to_parquet.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "runId": run_id,
        "annotationsFileName": annotations_name,
        "outputFileName": output_name,
        "writeBatchSize": request.write_batch_size,
        "includeBackgroundOnlyFrames": request.include_background_only_frames,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    let ok = parsed
        .get("ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ok {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка экспорта Parquet.");
        return Err(err.to_string());
    }

    let output_path = parsed
        .get("outputPath")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let annotations_path = parsed
        .get("annotationsPath")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let rows_count = parsed
        .get("rowsCount")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(0);
    let frames_total = parsed
        .get("framesTotal")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(0);
    let frames_with_laser = parsed
        .get("framesWithLaser")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(0);
    let frames_background = parsed
        .get("framesBackground")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(0);

    Ok(CvPointsAnalysisResponse {
        output_path,
        rows_count,
        annotations_path,
        frames_total,
        frames_with_laser,
        frames_background,
    })
}

fn parse_histogram_value(parsed: &serde_json::Value) -> Result<CvHistogramResponse, String> {
    let ok = parsed
        .get("ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ok {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка построения гистограммы.");
        return Err(err.to_string());
    }

    let parquet_path = parsed
        .get("parquetPath")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let bins = parsed
        .get("bins")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let edges = parsed
        .get("edges")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>())
        .unwrap_or_default();
    let laser_counts = parsed
        .get("laserCounts")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_u64()).collect::<Vec<_>>())
        .unwrap_or_default();
    let bg_counts = parsed
        .get("bgCounts")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_u64()).collect::<Vec<_>>())
        .unwrap_or_default();
    let laser_n = parsed
        .get("laserN")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let bg_n = parsed
        .get("bgN")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let min_exg = parsed
        .get("minExg")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let max_exg = parsed
        .get("maxExg")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let min_value = parsed.get("minValue").and_then(|v| v.as_f64());
    let max_value = parsed.get("maxValue").and_then(|v| v.as_f64());
    let histogram_available = parsed
        .get("histogramAvailable")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let single_series = parsed
        .get("singleSeries")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let reason = parsed
        .get("reason")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Ok(CvHistogramResponse {
        parquet_path,
        bins,
        edges,
        laser_counts,
        bg_counts,
        laser_n,
        bg_n,
        min_exg,
        max_exg,
        min_value,
        max_value,
        histogram_available,
        single_series,
        reason,
    })
}

#[tauri::command]
fn stat_cv_parquet_file(
    run_dir: String,
    parquet_file_name: Option<String>,
) -> Result<CvParquetStatResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }
    let parquet_name = parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let parquet_path = run_dir.join(&parquet_name);
    if !parquet_path.is_file() {
        return Err(format!(
            "Файл не найден: {}",
            parquet_path.to_string_lossy()
        ));
    }
    let meta = fs::metadata(&parquet_path)
        .map_err(|e| format!("Не удалось прочитать метаданные: {}", e))?;
    let size_bytes = meta.len();
    let modified_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);

    Ok(CvParquetStatResponse {
        path: parquet_path.to_string_lossy().to_string(),
        size_bytes,
        modified_ms,
    })
}

#[tauri::command]
fn build_cv_exg_histogram(request: CvHistogramRequest) -> Result<CvHistogramResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }

    let parquet_name = request
        .parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let metric = request
        .metric
        .unwrap_or_else(|| "exg".to_string());
    let bins = request.bins.unwrap_or(128).clamp(8, 1024);

    let script_path = resolve_python_script("cv_parquet_histogram.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "parquetFileName": parquet_name,
        "metric": metric,
        "bins": bins,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let raw_len = raw.len();
    if raw_len > 2_000_000 {
        eprintln!(
            "[build_cv_exg_histogram] большой ответ Python: {} байт",
            raw_len
        );
    }
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    parse_histogram_value(&parsed)
}

#[tauri::command]
fn build_cv_histograms_batch(request: CvHistogramBatchRequest) -> Result<CvHistogramBatchResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }

    let parquet_name = request
        .parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let bins = request.bins.unwrap_or(128).clamp(8, 1024);

    let script_path = resolve_python_script("cv_parquet_histogram.py")?;
    let metrics_json = serde_json::to_value(&request.metrics)
        .map_err(|e| format!("metrics: {}", e))?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "parquetFileName": parquet_name,
        "bins": bins,
        "batch": true,
        "metrics": metrics_json,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let raw_len = raw.len();
    if raw_len > 2_000_000 {
        eprintln!(
            "[build_cv_histograms_batch] большой ответ Python: {} байт",
            raw_len
        );
    }
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    let ok = parsed
        .get("ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ok {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка пакетного построения гистограмм.");
        return Err(err.to_string());
    }

    let parquet_path = parsed
        .get("parquetPath")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let bins_out = parsed
        .get("bins")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(bins as usize);

    let mut results: HashMap<String, CvHistogramBatchMetricResult> = HashMap::new();
    if let Some(map) = parsed.get("results").and_then(|v| v.as_object()) {
        for (metric_key, val) in map.iter() {
            let metric_lower = metric_key.to_lowercase();
            let ok_m = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(true);
            if !ok_m {
                let err = val
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("ошибка метрики")
                    .to_string();
                results.insert(
                    metric_lower,
                    CvHistogramBatchMetricResult {
                        ok: false,
                        data: None,
                        error: err,
                    },
                );
                continue;
            }
            match parse_histogram_value(val) {
                Ok(data) => {
                    results.insert(
                        metric_lower,
                        CvHistogramBatchMetricResult {
                            ok: true,
                            data: Some(data),
                            error: String::new(),
                        },
                    );
                }
                Err(e) => {
                    results.insert(
                        metric_lower,
                        CvHistogramBatchMetricResult {
                            ok: false,
                            data: None,
                            error: e,
                        },
                    );
                }
            }
        }
    }

    Ok(CvHistogramBatchResponse {
        parquet_path,
        bins: bins_out,
        results,
    })
}

fn parse_distribution_plot_value(parsed: &serde_json::Value) -> Result<CvDistributionPlotResponse, String> {
    if let Some(false) = parsed.get("ok").and_then(|v| v.as_bool()) {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка построения распределения.");
        return Err(err.to_string());
    }

    let parquet_path = parsed
        .get("parquetPath")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let metric = parsed
        .get("metric")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let plot_type = parsed
        .get("plotType")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let plot_available = parsed
        .get("plotAvailable")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let supported_plot_types = parsed
        .get("supportedPlotTypes")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect::<Vec<_>>())
        .unwrap_or_default();
    let single_series = parsed
        .get("singleSeries")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let scalar_only = parsed
        .get("scalarOnly")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let reason_code = parsed
        .get("reasonCode")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let reason_message = parsed
        .get("reasonMessage")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let laser_values = parsed
        .get("laserValues")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>())
        .unwrap_or_default();
    let bg_values = parsed
        .get("bgValues")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>())
        .unwrap_or_default();
    let laser_n_raw = parsed
        .get("laserNRaw")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let bg_n_raw = parsed
        .get("bgNRaw")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let laser_n_sampled = parsed
        .get("laserNSampled")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let bg_n_sampled = parsed
        .get("bgNSampled")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);

    Ok(CvDistributionPlotResponse {
        parquet_path,
        metric,
        plot_type,
        plot_available,
        supported_plot_types,
        single_series,
        scalar_only,
        reason_code,
        reason_message,
        laser_values,
        bg_values,
        laser_n_raw,
        bg_n_raw,
        laser_n_sampled,
        bg_n_sampled,
    })
}

#[tauri::command]
fn build_cv_distribution_plot(request: CvDistributionPlotRequest) -> Result<CvDistributionPlotResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }

    let parquet_name = request
        .parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let metric = request.metric.unwrap_or_else(|| "exg".to_string());
    let plot_type = request.plot_type.unwrap_or_else(|| "box".to_string());
    let default_max_points = if plot_type.eq_ignore_ascii_case("violin") {
        100_000
    } else {
        120_000
    };
    let max_points_per_class = request
        .max_points_per_class
        .unwrap_or(default_max_points)
        .clamp(1_000, 200_000);
    let seed = request.seed.unwrap_or(42);

    let script_path = resolve_python_script("cv_parquet_distribution_plot.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "parquetFileName": parquet_name,
        "metric": metric,
        "plotType": plot_type,
        "maxPointsPerClass": max_points_per_class,
        "seed": seed,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    parse_distribution_plot_value(&parsed)
}

#[tauri::command]
fn build_cv_distribution_batch(request: CvDistributionBatchRequest) -> Result<CvDistributionBatchResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }

    let parquet_name = request
        .parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let max_points_per_class = request.max_points_per_class.unwrap_or(120_000).clamp(1_000, 200_000);
    let seed = request.seed.unwrap_or(42);

    let metrics_json = serde_json::to_value(&request.metrics)
        .map_err(|e| format!("metrics: {}", e))?;
    let script_path = resolve_python_script("cv_parquet_distribution_plot.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "parquetFileName": parquet_name,
        "batch": true,
        "metrics": metrics_json,
        "maxPointsPerClass": max_points_per_class,
        "seed": seed,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let raw_len = raw.len();
    if raw_len > 2_000_000 {
        eprintln!(
            "[build_cv_distribution_batch] большой ответ Python: {} байт",
            raw_len
        );
    }
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    let ok = parsed
        .get("ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ok {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка пакетного построения распределений.");
        return Err(err.to_string());
    }

    let parquet_path = parsed
        .get("parquetPath")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let plot_type = parsed
        .get("plotType")
        .and_then(|v| v.as_str())
        .unwrap_or("box")
        .to_string();
    let max_out = parsed
        .get("maxPointsPerClass")
        .and_then(|v| v.as_u64())
        .map(|x| x as u32)
        .unwrap_or(max_points_per_class);

    let arr = parsed
        .get("metrics")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Ответ batch: нет массива metrics".to_string())?;

    let mut results: HashMap<String, CvDistributionBatchMetricResult> = HashMap::new();
    for item in arr {
        let metric = item
            .get("metric")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_lowercase();
        if metric.is_empty() {
            continue;
        }
        if let Some(false) = item.get("ok").and_then(|v| v.as_bool()) {
            let err = item
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("ошибка метрики")
                .to_string();
            results.insert(
                metric,
                CvDistributionBatchMetricResult {
                    ok: false,
                    data: None,
                    error: err,
                },
            );
            continue;
        }
        match parse_distribution_plot_value(item) {
            Ok(data) => {
                results.insert(
                    metric,
                    CvDistributionBatchMetricResult {
                        ok: true,
                        data: Some(data),
                        error: String::new(),
                    },
                );
            }
            Err(e) => {
                results.insert(
                    metric,
                    CvDistributionBatchMetricResult {
                        ok: false,
                        data: None,
                        error: e,
                    },
                );
            }
        }
    }

    Ok(CvDistributionBatchResponse {
        parquet_path,
        plot_type,
        max_points_per_class: max_out,
        results,
    })
}

#[tauri::command]
fn build_cv_scatter2d(request: CvScatter2dRequest) -> Result<CvScatter2dResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }
    if request.x_metric.trim().is_empty() || request.y_metric.trim().is_empty() {
        return Err("xMetric/yMetric обязательны.".to_string());
    }

    let parquet_name = request
        .parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let max_points_per_class = request
        .max_points_per_class
        .unwrap_or(100_000)
        .clamp(1_000, 150_000);
    let seed = request.seed.unwrap_or(42);

    let script_path = resolve_python_script("cv_parquet_scatter2d.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "parquetFileName": parquet_name,
        "xMetric": request.x_metric,
        "yMetric": request.y_metric,
        "maxPointsPerClass": max_points_per_class,
        "seed": seed,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    let ok = parsed
        .get("ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ok {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка построения scatter2d.");
        return Err(err.to_string());
    }

    let parquet_path = parsed
        .get("parquetPath")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let plot_available = parsed
        .get("plotAvailable")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let reason_code = parsed
        .get("reasonCode")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let reason_message = parsed
        .get("reasonMessage")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let x_metric = parsed
        .get("xMetric")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let y_metric = parsed
        .get("yMetric")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let laser_points = parsed
        .get("laserPoints")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|row| row.as_array())
                .map(|row| row.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>())
                .filter(|row| row.len() >= 2)
                .map(|row| vec![row[0], row[1]])
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let bg_points = parsed
        .get("bgPoints")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|row| row.as_array())
                .map(|row| row.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>())
                .filter(|row| row.len() >= 2)
                .map(|row| vec![row[0], row[1]])
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let laser_n_raw = parsed
        .get("laserNRaw")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let bg_n_raw = parsed
        .get("bgNRaw")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let laser_n_sampled = parsed
        .get("laserNSampled")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);
    let bg_n_sampled = parsed
        .get("bgNSampled")
        .and_then(|v| v.as_u64())
        .map(|x| x as usize)
        .unwrap_or(0);

    Ok(CvScatter2dResponse {
        parquet_path,
        plot_available,
        reason_code,
        reason_message,
        x_metric,
        y_metric,
        laser_points,
        bg_points,
        laser_n_raw,
        bg_n_raw,
        laser_n_sampled,
        bg_n_sampled,
    })
}

#[tauri::command]
fn build_cv_metrics_roc_pr(request: CvMetricsRocPrRequest) -> Result<CvMetricsRocPrResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }

    let parquet_name = request
        .parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let seed = request.seed.unwrap_or(42);

    let script_path = resolve_python_script("cv_parquet_metrics_roc_pr.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "parquetFileName": parquet_name,
        "seed": seed,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let raw_len = raw.len();
    if raw_len > 2_000_000 {
        eprintln!(
            "[build_cv_metrics_roc_pr] большой ответ Python: {} байт",
            raw_len
        );
    }
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    let ok = parsed
        .get("ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ok {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка ROC/PR.");
        return Err(err.to_string());
    }

    serde_json::from_value(parsed)
        .map_err(|e| format!("Не удалось разобрать структуру ROC/PR: {}", e))
}

#[tauri::command]
fn build_cv_decision_tree(request: CvDecisionTreeRequest) -> Result<CvDecisionTreeResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }

    let parquet_name = request
        .parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let seed = request.seed.unwrap_or(42);

    let script_path = resolve_python_script("cv_parquet_decision_tree.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "parquetFileName": parquet_name,
        "seed": seed,
        "metrics": request.metrics,
        "maxDepth": request.max_depth,
        "minSamplesLeaf": request.min_samples_leaf,
        "maxSamplesPerClass": request.max_samples_per_class,
        "classWeight": request.class_weight,
        "minLeafPrecision": request.min_leaf_precision,
        "minLeafSupport": request.min_leaf_support,
        "maxRules": request.max_rules,
        "ruleSelectionMode": request.rule_selection_mode,
        "minPrecision": request.min_precision,
        "minRecall": request.min_recall,
        "baselineFilter": request.baseline_filter,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let raw_len = raw.len();
    if raw_len > 2_000_000 {
        eprintln!(
            "[build_cv_decision_tree] большой ответ Python: {} байт",
            raw_len
        );
    }
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    let ok = parsed
        .get("ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ok {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка дерева решений.");
        return Err(err.to_string());
    }

    serde_json::from_value(parsed)
        .map_err(|e| format!("Не удалось разобрать структуру дерева решений: {}", e))
}

#[tauri::command]
fn evaluate_cv_parquet_rule(request: CvEvaluateRuleRequest) -> Result<CvEvaluateRuleResponse, String> {
    let cv_root = resolve_cv_root_dir()?;
    let run_dir_str = request.run_dir.trim();
    if run_dir_str.is_empty() {
        return Err("Пустой runDir.".to_string());
    }
    let run_dir = PathBuf::from(run_dir_str);
    if !run_dir.is_dir() {
        return Err(format!("Папка runDir не найдена: {}", run_dir.to_string_lossy()));
    }
    if !path_is_under_dir(&run_dir, &cv_root) {
        return Err("runDir должен быть внутри openCV/.".to_string());
    }

    let parquet_name = request
        .parquet_file_name
        .unwrap_or_else(|| "points_analysis.parquet".to_string());
    let seed = request.seed.unwrap_or(42);
    let eval_split = request
        .eval_split
        .clone()
        .unwrap_or_else(|| "full".to_string());

    let script_path = resolve_python_script("cv_parquet_evaluate_rule.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "runDir": run_dir.to_string_lossy().to_string(),
        "parquetFileName": parquet_name,
        "seed": seed,
        "ruleText": request.rule_text,
        "maxSamplesPerClass": request.max_samples_per_class,
        "evalSplit": eval_split,
    }))
    .map_err(|e| format!("Не удалось сериализовать запрос к python: {}", e))?;

    let raw = run_python_script_in_dir(&script_path, &payload, &run_dir)?;
    let raw_len = raw.len();
    if raw_len > 2_000_000 {
        eprintln!(
            "[evaluate_cv_parquet_rule] большой ответ Python: {} байт",
            raw_len
        );
    }
    let parsed: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ python: {} | raw={}", e, raw.trim()))?;
    let ok = parsed
        .get("ok")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !ok {
        let err = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Неизвестная ошибка оценки правила.");
        return Err(err.to_string());
    }

    serde_json::from_value(parsed)
        .map_err(|e| format!("Не удалось разобрать ответ оценки правила: {}", e))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ValidateLaserRuleRequest {
    rule_text: String,
    #[serde(default)]
    fallback_rule_text: String,
}

#[tauri::command]
fn validate_cv_laser_rule(request: ValidateLaserRuleRequest) -> Result<serde_json::Value, String> {
    let script_path = resolve_python_script("cv_validate_laser_rule.py")?;
    let payload = serde_json::to_string(&serde_json::json!({
        "ruleText": request.rule_text,
        "fallbackRuleText": request.fallback_rule_text,
    }))
    .map_err(|e| format!("Не удалось сериализовать validate: {}", e))?;
    let raw = run_python_script(&script_path, &payload)?;
    serde_json::from_str(raw.trim())
        .map_err(|e| format!("Не удалось разобрать ответ validate: {} | raw={}", e, raw.trim()))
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

#[tauri::command]
fn export_leveling_tables_xlsx(request: ExportLevelingTablesXlsxRequest) -> Result<(), String> {
    let target_path = request.path.trim();
    if target_path.is_empty() {
        return Err("Пустой путь экспорта.".to_string());
    }
    if request.xs.is_empty() || request.ys.is_empty() {
        return Err("Для экспорта нужны непустые оси xs/ys.".to_string());
    }

    let validate_grid = |name: &str, grid: &[Vec<Option<f64>>]| -> Result<(), String> {
        if grid.len() != request.ys.len() {
            return Err(format!("Таблица {}: количество строк не совпадает с ys.", name));
        }
        if grid.iter().any(|row| row.len() != request.xs.len()) {
            return Err(format!("Таблица {}: длина строки не совпадает с xs.", name));
        }
        Ok(())
    };
    validate_grid("Текущие замеры", &request.current_measured_grid)?;
    validate_grid("Идеальная плоскость", &request.ideal_plane_grid)?;
    validate_grid("План работ", &request.work_plan_grid)?;

    let out_path = PathBuf::from(target_path);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Не удалось создать папку экспорта: {}", e))?;
    }

    let mut workbook = Workbook::new();
    write_leveling_sheet(
        &mut workbook,
        "Текущие замеры",
        &request.xs,
        &request.ys,
        &request.current_measured_grid,
    )?;
    write_leveling_sheet(
        &mut workbook,
        "Идеальная плоскость",
        &request.xs,
        &request.ys,
        &request.ideal_plane_grid,
    )?;
    write_leveling_sheet(
        &mut workbook,
        "План работ",
        &request.xs,
        &request.ys,
        &request.work_plan_grid,
    )?;

    // Read fields to keep full request contract explicit and serialized from frontend.
    let _meta = (
        request.project_name,
        request.ref_mode,
        request.tolerance_mode,
        request.tolerance_mm,
        request.z_units,
        request.value_unit,
    );

    let tmp_path = out_path.with_extension("tmp");
    workbook
        .save(&tmp_path)
        .map_err(|e| format!("Не удалось записать XLSX: {}", e))?;
    if out_path.exists() {
        fs::remove_file(&out_path).map_err(|e| format!("Не удалось обновить файл XLSX: {}", e))?;
    }
    fs::rename(&tmp_path, &out_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("Не удалось завершить экспорт XLSX: {}", e)
    })?;
    Ok(())
}

#[tauri::command]
fn load_project_file(path: String) -> Result<serde_json::Value, String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("Пустой путь проекта.".to_string());
    }
    let project_path = PathBuf::from(trimmed);
    if !project_path.is_file() {
        return Err(format!("Файл проекта не найден: {}", project_path.to_string_lossy()));
    }
    let raw = fs::read_to_string(&project_path)
        .map_err(|e| format!("Не удалось прочитать файл проекта: {}", e))?;
    serde_json::from_str::<serde_json::Value>(&raw)
        .map_err(|e| format!("Некорректный JSON проекта: {}", e))
}

#[tauri::command]
fn save_project_file(path: String, project: serde_json::Value) -> Result<(), String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("Пустой путь проекта.".to_string());
    }
    let project_path = PathBuf::from(trimmed);
    if let Some(parent) = project_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Не удалось создать папку проекта: {}", e))?;
    }

    let serialized = serde_json::to_string_pretty(&project)
        .map_err(|e| format!("Не удалось сериализовать проект: {}", e))?;
    let tmp_path = project_path.with_extension("tmp");
    fs::write(&tmp_path, serialized).map_err(|e| format!("Не удалось записать временный файл: {}", e))?;
    if project_path.exists() {
        fs::remove_file(&project_path)
            .map_err(|e| format!("Не удалось обновить существующий файл проекта: {}", e))?;
    }
    fs::rename(&tmp_path, &project_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("Не удалось завершить сохранение проекта: {}", e)
    })?;
    Ok(())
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
            list_cv_run_manifests,
            list_cv_runs_for_viewer,
            list_cv_incomplete_runs,
            build_cv_manifest_import_rows,
            analyze_cv_videos,
            load_cv_run_frames,
            patch_cv_manifest_event_center_y,
            patch_cv_manifest_event_status,
            delete_cv_manifest_event,
            start_cv_analysis,
            start_cv_tuner,
            read_image_data_url,
            detect_aruco_on_frame,
            detect_aruco_video_sampled,
            save_cv_tuner_points_json,
            export_cv_points_analysis_parquet,
            build_cv_exg_histogram,
            build_cv_histograms_batch,
            stat_cv_parquet_file,
            build_cv_distribution_plot,
            build_cv_distribution_batch,
            build_cv_scatter2d,
            build_cv_metrics_roc_pr,
            build_cv_decision_tree,
            evaluate_cv_parquet_rule,
            validate_cv_laser_rule,
            compute_supporting_plane,
            compute_optimal_leveling_plane,
            export_leveling_tables_xlsx,
            load_project_file,
            save_project_file
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
