/**
 * Module: project data model
 *
 * Contains:
 * - makeProject, projectFromObject
 * - mergeMeasuredPoints, inferDraftFromAppliedPoints
 * - surface/draft normalizers and getters
 *
 * Used by grid builder and hooks.
 */

function normalizeStartCorner(value) {
  return ["TL", "TR", "BL", "BR"].includes(value) ? value : "TL";
}

function normalizeFillMode(value, legacyAxis) {
  if (value === "columns" || value === "cols") return "columns";
  if (value === "rows") return "rows";
  return legacyAxis === "Y" ? "columns" : "rows";
}

function normalizeCoverageMode(value) {
  return value === "bbox" ? "bbox" : "alpha-shape";
}

function getAlphaRadiusCm(surface) {
  const step = Math.max(0.1, Number(surface?.gridStepCm) || 5);
  const configured = Number(surface?.alphaRadiusCm);
  return Number.isFinite(configured) && configured > 0 ? configured : step * 0.85;
}

function getLevelingToleranceMm(surface) {
  const value = Number(surface?.levelingToleranceMm);
  return Number.isFinite(value) && value >= 0 ? value : 2;
}

function getLevelingCutCost(surface) {
  const value = Number(surface?.levelingCutCost);
  return Number.isFinite(value) && value >= 0 ? value : 1;
}

function getLevelingFillCost(surface) {
  const value = Number(surface?.levelingFillCost);
  return Number.isFinite(value) && value >= 0 ? value : 1;
}

const PROJECT_SCHEMA_VERSION = 1;
const SUPPORTED_PROJECT_SCHEMA_VERSION = PROJECT_SCHEMA_VERSION;

function makeProject(name = "Новый проект") {
  const now = new Date().toISOString();
  return {
    id: `prj-${Date.now()}`,
    schemaVersion: PROJECT_SCHEMA_VERSION,
    version: 1,
    name,
    createdAt: now,
    updatedAt: now,
    zUnits: "mm",
    mediaFolder: "",
    surface: {
      widthCm: 240,
      heightCm: 180,
      gridStepCm: 5,
      originX: 0,
      originY: 0,
      coverageMode: "alpha-shape",
      alphaRadiusCm: 4.25,
      levelingToleranceMm: 2,
      levelingCutCost: 1,
      levelingFillCost: 1,
    },
    sources: [],
    points: [],
  };
}

function getProjectSchemaVersion(rawProject) {
  if (!rawProject || typeof rawProject !== "object") return null;
  return Number.isInteger(rawProject.schemaVersion) ? rawProject.schemaVersion : null;
}

function migrateProjectSchema(rawProject) {
  if (!rawProject || typeof rawProject !== "object") {
    throw new Error("Некорректный формат проекта.");
  }
  const schemaVersion = getProjectSchemaVersion(rawProject);
  if (schemaVersion == null) {
    return { ...rawProject, schemaVersion: PROJECT_SCHEMA_VERSION };
  }
  if (schemaVersion > SUPPORTED_PROJECT_SCHEMA_VERSION) {
    throw new Error(`Неподдерживаемая версия схемы проекта: ${schemaVersion}`);
  }
  if (schemaVersion !== PROJECT_SCHEMA_VERSION) {
    throw new Error(`Неподдерживаемая версия схемы проекта: ${schemaVersion}`);
  }
  return { ...rawProject };
}

function projectFromObject(raw) {
  const base = makeProject(raw?.name || "Проект");
  const normalizeDraft = (draft) => {
    if (!draft || typeof draft !== "object") return null;
    const step = Number(draft.step);
    const startX = Number(draft.startX);
    const startY = Number(draft.startY);
    return {
      startX: Number.isFinite(startX) ? startX : 0,
      startY: Number.isFinite(startY) ? startY : 0,
      step: Number.isFinite(step) ? step : NaN,
      startCorner: normalizeStartCorner(draft.startCorner),
      fillMode: normalizeFillMode(draft.fillMode, draft.axis),
    };
  };
  const legacySurface = raw?.surface || {};
  const surface = {
    ...legacySurface,
    widthCm: Number.isFinite(legacySurface.widthCm)
      ? legacySurface.widthCm
      : Number.isFinite(legacySurface.widthMm)
        ? legacySurface.widthMm / 10
        : base.surface.widthCm,
    heightCm: Number.isFinite(legacySurface.heightCm)
      ? legacySurface.heightCm
      : Number.isFinite(legacySurface.heightMm)
        ? legacySurface.heightMm / 10
        : base.surface.heightCm,
    gridStepCm: Number.isFinite(legacySurface.gridStepCm)
      ? legacySurface.gridStepCm
      : Number.isFinite(legacySurface.gridStepMm)
        ? legacySurface.gridStepMm / 10
        : base.surface.gridStepCm,
    coverageMode:
      legacySurface.coverageMode != null && legacySurface.coverageMode !== ""
        ? normalizeCoverageMode(legacySurface.coverageMode)
        : base.surface.coverageMode,
    alphaRadiusCm:
      Number.isFinite(Number(legacySurface.alphaRadiusCm)) && Number(legacySurface.alphaRadiusCm) > 0
        ? Number(legacySurface.alphaRadiusCm)
        : base.surface.alphaRadiusCm,
    levelingToleranceMm: getLevelingToleranceMm(legacySurface),
    levelingCutCost: getLevelingCutCost(legacySurface),
    levelingFillCost: getLevelingFillCost(legacySurface),
  };
  return {
    ...base,
    ...raw,
    id: raw?.id || base.id,
    mediaFolder: typeof raw?.mediaFolder === "string" ? raw.mediaFolder : base.mediaFolder,
    surface: { ...base.surface, ...surface },
    sources: Array.isArray(raw?.sources)
      ? raw.sources.map((source) => ({
          ...source,
          draft: normalizeDraft(source?.draft) ?? source?.draft,
          appliedDraft: normalizeDraft(source?.appliedDraft) ?? source?.appliedDraft,
          revokedPoints: Array.isArray(source?.revokedPoints) ? source.revokedPoints : source?.revokedPoints,
        }))
      : [],
    points: Array.isArray(raw?.points) ? raw.points : [],
    updatedAt: new Date().toISOString(),
  };
}

function normalizeProjectSchema(rawProject) {
  const migrated = migrateProjectSchema(rawProject);
  const normalized = projectFromObject(migrated);
  return { ...normalized, schemaVersion: PROJECT_SCHEMA_VERSION };
}

function mergeMeasuredPoints(existingPoints, incomingPoints) {
  const merged = new Map();
  for (const p of existingPoints) {
    if (!Number.isFinite(p?.x) || !Number.isFinite(p?.y) || !Number.isFinite(p?.z)) continue;
    merged.set(`${p.x}|${p.y}`, p);
  }
  for (const p of incomingPoints) {
    if (!Number.isFinite(p?.x) || !Number.isFinite(p?.y) || !Number.isFinite(p?.z)) continue;
    merged.set(`${p.x}|${p.y}`, p);
  }
  return [...merged.values()];
}

function getAxisStep(values) {
  const sorted = [...new Set(values.filter(Number.isFinite))].sort((a, b) => a - b);
  if (sorted.length < 2) return 1;

  let minStep = Infinity;
  for (let i = 1; i < sorted.length; i++) {
    const step = sorted[i] - sorted[i - 1];
    if (step > 0 && step < minStep) minStep = step;
  }
  return Number.isFinite(minStep) ? minStep : 1;
}

function inferDraftFromAppliedPoints(points, fallbackStep = 5) {
  const xs = [...new Set(points.map((pt) => pt.x).filter(Number.isFinite))].sort((a, b) => a - b);
  const ys = [...new Set(points.map((pt) => pt.y).filter(Number.isFinite))].sort((a, b) => a - b);
  const stepX = getAxisStep(xs);
  const stepY = getAxisStep(ys);
  const fillMode = xs.length >= ys.length ? "rows" : "columns";
  const step = Number.isFinite(fillMode === "rows" ? stepX : stepY)
    ? fillMode === "rows"
      ? stepX
      : stepY
    : fallbackStep;

  return {
    startX: xs.length ? xs[0] : 0,
    startY: ys.length ? ys[0] : 0,
    step: Number.isFinite(step) ? step : fallbackStep,
    startCorner: "TL",
    fillMode,
  };
}

export {
  normalizeStartCorner,
  normalizeFillMode,
  normalizeCoverageMode,
  getAlphaRadiusCm,
  getLevelingToleranceMm,
  getLevelingCutCost,
  getLevelingFillCost,
  PROJECT_SCHEMA_VERSION,
  SUPPORTED_PROJECT_SCHEMA_VERSION,
  makeProject,
  getProjectSchemaVersion,
  migrateProjectSchema,
  normalizeProjectSchema,
  projectFromObject,
  mergeMeasuredPoints,
  getAxisStep,
  inferDraftFromAppliedPoints,
};
