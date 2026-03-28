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

/** Селекты Distribution: тот же порядок, что гистограмма (включая profile/scalar). */
export const CV_DISTRIBUTION_METRICS = CV_HISTOGRAM_METRICS;

export const CV_DISTRIBUTION_METRIC_VALUES = CV_HISTOGRAM_METRIC_VALUES;

const SCATTER_EXCLUDED = new Set([
  "component_aspect_ratio",
  "fwhm_vertical_profile_g",
  "vertical_profile_g",
]);

/** Метрики, допустимые для Scatter 2D (пиксельные колонки в parquet). */
export const CV_SCATTER_PIXEL_METRICS = CV_HISTOGRAM_METRICS.filter(
  (m) => !SCATTER_EXCLUDED.has(m.value)
);

export const CV_SCATTER_PIXEL_METRIC_VALUES = CV_SCATTER_PIXEL_METRICS.map((m) => m.value);

/** 1000..200000 — как в Python distribution */
export function clampDistMaxPoints(n, plotType) {
  const x = Number(n);
  const def = plotType === "violin" ? 100000 : 120000;
  if (!Number.isFinite(x)) return def;
  return Math.max(1000, Math.min(200000, Math.round(x)));
}

/** 1000..150000 — как в scatter2d Python */
export function clampScatterMaxPoints(n) {
  const x = Number(n);
  if (!Number.isFinite(x)) return 100000;
  return Math.max(1000, Math.min(150000, Math.round(x)));
}

/**
 * Ключ кеша распределения: run|snapshot|metric|plotType|maxPts
 */
export function buildDistCacheKey(runKey, snapshotId, metric, plotType, maxPointsPerClass) {
  const m = String(metric || "").trim().toLowerCase();
  const pt = String(plotType || "box").trim().toLowerCase();
  const mp = clampDistMaxPoints(maxPointsPerClass, pt);
  return `${runKey}|${snapshotId}|${m}|${pt}|${mp}`;
}

/**
 * Ключ кеша scatter: run|snapshot|x|y|maxPts
 */
export function buildScatterCacheKey(runKey, snapshotId, xMetric, yMetric, maxPointsPerClass) {
  const x = String(xMetric || "").trim().toLowerCase();
  const y = String(yMetric || "").trim().toLowerCase();
  const mp = clampScatterMaxPoints(maxPointsPerClass);
  return `${runKey}|${snapshotId}|${x}|${y}|${mp}`;
}

/** Kill-switch для кнопки пакетного distribution (box-only batch). */
export const ENABLE_DIST_BATCH = true;
