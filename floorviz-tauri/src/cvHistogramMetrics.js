/**
 * Канонический список метрик для гистограммы (порядок = UI и batch).
 * dist/scatter селекты могут импортировать те же value для согласованности.
 */
export const CV_HISTOGRAM_METRICS = [
  { value: "exg", label: "ExG" },
  { value: "gmaxrb", label: "G - max(R,B)" },
  { value: "g", label: "G (raw)" },
  { value: "local_contrast_g", label: "Локальный контраст G" },
  { value: "local_contrast_exg", label: "Локальный контраст ExG" },
  { value: "hue", label: "HSV Hue" },
  { value: "g_norm", label: "Нормализованный G" },
  { value: "lab_a", label: "LAB a*" },
  { value: "intensity", label: "Intensity (R+G+B)" },
  { value: "grad_mag", label: "Gradient magnitude (Sobel)" },
  { value: "component_aspect_ratio", label: "Соотношение сторон компоненты (n/a)" },
  { value: "fwhm_vertical_profile_g", label: "FWHM вертикального профиля (n/a)" },
  { value: "vertical_profile_g", label: "Вертикальный профиль G" },
];

export const CV_HISTOGRAM_METRIC_VALUES = CV_HISTOGRAM_METRICS.map((m) => m.value);

/** 8..1024 — как в Python и прежнем UI */
export function clampHistBins(n) {
  const x = Number(n);
  if (!Number.isFinite(x)) return 128;
  return Math.max(8, Math.min(1024, Math.round(x)));
}

/**
 * Стабильный ключ прогона: runId если есть, иначе нормализованный путь outDir.
 */
export function getHistogramRunKey(runId, outDir) {
  const rid = runId != null && String(runId).trim() !== "" ? String(runId).trim() : "";
  if (rid) return rid;
  const p = typeof outDir === "string" ? outDir.trim() : "";
  if (!p) return "";
  return p.replace(/[/\\]+$/, "");
}

/**
 * Идентификатор снимка Parquet (mtime + size). Без stat — пустая строка.
 */
export function formatParquetSnapshotId(mtimeMs, sizeBytes) {
  if (!Number.isFinite(mtimeMs) || !Number.isFinite(sizeBytes)) return "";
  return `${Math.round(mtimeMs)}:${Math.round(sizeBytes)}`;
}

/**
 * Полный ключ записи кеша гистограммы.
 */
export function buildHistogramCacheKey(runKey, snapshotId, metric, bins) {
  const b = clampHistBins(bins);
  const m = String(metric || "").trim().toLowerCase();
  return `${runKey}|${snapshotId}|${m}|${b}`;
}
