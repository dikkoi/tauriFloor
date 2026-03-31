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

function normalizeZUnits(value) {
  if (value === "cm" || value === "mm" || value === "px") return value;
  return "mm";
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

function getLevelingLowerOnlyTolerance(surface) {
  return surface?.levelingLowerOnlyTolerance === true;
}

const PROJECT_SCHEMA_VERSION = 1;
const SUPPORTED_PROJECT_SCHEMA_VERSION = PROJECT_SCHEMA_VERSION;
const SOURCE_KINDS = ["cv_run", "csv", "manual"];
const SOURCE_STATUSES = ["draft", "applied", "rejected"];

function isPlainObject(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function normalizeSourceKind(kind, fallback = "manual") {
  return SOURCE_KINDS.includes(kind) ? kind : fallback;
}

function normalizeSourceStatus(status, fallback = "draft") {
  return SOURCE_STATUSES.includes(status) ? status : fallback;
}

function normalizeProjectPoint(point, sourceIdFallback = "") {
  if (!isPlainObject(point)) return null;
  const x = Number(point.x);
  const y = Number(point.y);
  const z = Number(point.z);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
  return {
    ...point,
    x,
    y,
    z,
    sourceId: typeof point.sourceId === "string" && point.sourceId ? point.sourceId : sourceIdFallback,
  };
}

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
      levelingLowerOnlyTolerance: false,
    },
    sources: [],
    points: [],
  };
}

function makeProjectSource(input = {}) {
  if (!isPlainObject(input)) {
    throw new Error("Некорректный формат source.");
  }
  const now = new Date().toISOString();
  const kind = normalizeSourceKind(input.kind, "");
  if (!kind) {
    throw new Error(`Неподдерживаемый тип source: ${String(input.kind ?? "")}`);
  }
  const status = normalizeSourceStatus(input.status, "draft");
  const id = typeof input.id === "string" && input.id.trim() ? input.id.trim() : `src-${Date.now()}`;
  const createdAt = typeof input.createdAt === "string" && input.createdAt ? input.createdAt : now;
  const updatedAt = typeof input.updatedAt === "string" && input.updatedAt ? input.updatedAt : createdAt;
  const projectPoints = Array.isArray(input.projectPoints)
    ? input.projectPoints
        .map((point) => normalizeProjectPoint(point, id))
        .filter(Boolean)
    : [];
  return {
    ...input,
    id,
    kind,
    status,
    name: typeof input.name === "string" && input.name.trim() ? input.name : `${kind} source`,
    createdAt,
    updatedAt,
    origin: isPlainObject(input.origin) ? input.origin : {},
    meta: isPlainObject(input.meta) ? input.meta : {},
    data: isPlainObject(input.data) ? input.data : {},
    projectPoints,
  };
}

function normalizeProjectSource(rawSource) {
  if (!isPlainObject(rawSource)) {
    return makeProjectSource({ kind: "manual", status: "applied", origin: { type: "legacy" } });
  }
  const now = new Date().toISOString();
  const normalizationWarnings = [];
  const legacyKind = rawSource.kind;
  const hasKnownKind = SOURCE_KINDS.includes(legacyKind);
  const kind = hasKnownKind
    ? legacyKind
    : rawSource.grid
      ? "csv"
      : isPlainObject(rawSource.origin) && rawSource.origin.runId
        ? "cv_run"
        : "manual";
  if (legacyKind != null && !hasKnownKind) {
    normalizationWarnings.push(`unknown_kind:${String(legacyKind)}`);
  }
  const hasKnownStatus = SOURCE_STATUSES.includes(rawSource.status);
  const status = hasKnownStatus
    ? rawSource.status
    : rawSource.draftDirty === true
      ? "draft"
      : Array.isArray(rawSource.projectPoints) && rawSource.projectPoints.length > 0
        ? "applied"
        : "draft";
  if (rawSource.status != null && !hasKnownStatus) {
    normalizationWarnings.push(`unknown_status:${String(rawSource.status)}`);
  }
  const id =
    typeof rawSource.id === "string" && rawSource.id.trim() ? rawSource.id.trim() : `src-${Date.now()}`;
  const createdAt =
    typeof rawSource.createdAt === "string" && rawSource.createdAt
      ? rawSource.createdAt
      : typeof rawSource.importedAt === "string" && rawSource.importedAt
        ? rawSource.importedAt
        : now;
  const updatedAt = typeof rawSource.updatedAt === "string" && rawSource.updatedAt ? rawSource.updatedAt : createdAt;
  const origin = isPlainObject(rawSource.origin)
    ? rawSource.origin
    : kind === "manual"
      ? { type: "legacy" }
      : {};
  const metaBase = isPlainObject(rawSource.meta)
    ? rawSource.meta
    : {
        ...(Number.isFinite(Number(rawSource.points)) ? { points: Number(rawSource.points) } : {}),
        ...(Number.isFinite(Number(rawSource.totalPoints))
          ? { totalPoints: Number(rawSource.totalPoints) }
          : {}),
      };
  const meta = {
    ...metaBase,
    ...(normalizationWarnings.length
      ? {
          normalizationWarnings: Array.isArray(metaBase?.normalizationWarnings)
            ? [...metaBase.normalizationWarnings, ...normalizationWarnings]
            : normalizationWarnings,
        }
      : {}),
  };
  const data = isPlainObject(rawSource.data)
    ? rawSource.data
    : {
        ...(rawSource.grid ? { grid: rawSource.grid } : {}),
      };
  const projectPoints = Array.isArray(rawSource.projectPoints)
    ? rawSource.projectPoints
        .map((point) => normalizeProjectPoint(point, id))
        .filter(Boolean)
    : [];

  return {
    ...rawSource,
    id,
    kind,
    status: normalizeSourceStatus(status, "draft"),
    name: typeof rawSource.name === "string" && rawSource.name.trim() ? rawSource.name : `${kind} source`,
    createdAt,
    updatedAt,
    origin,
    meta,
    data: isPlainObject(data) ? data : {},
    projectPoints,
  };
}

function normalizeProjectSources(rawSources) {
  if (!Array.isArray(rawSources)) return [];
  return rawSources.map((source) => normalizeProjectSource(source));
}

function getAppliedSources(project) {
  const sources = normalizeProjectSources(project?.sources);
  return sources.filter((source) => source.status === "applied");
}

function getAppliedProjectPoints(project) {
  return getAppliedSources(project).flatMap((source) =>
    (Array.isArray(source.projectPoints) ? source.projectPoints : [])
      .map((point) => normalizeProjectPoint(point, source.id))
      .filter(Boolean)
  );
}

function rebuildProjectPointsFromSources(project, options = {}) {
  const preserveLegacyPointsWhenNoSources = options.preserveLegacyPointsWhenNoSources !== false;
  const preserveOrphanLegacyPoints = options.preserveOrphanLegacyPoints === true;
  const normalizedSources = normalizeProjectSources(project?.sources);
  const legacyPoints = Array.isArray(project?.points)
    ? project.points.map((point) => normalizeProjectPoint(point, point?.sourceId || "")).filter(Boolean)
    : [];
  if (!normalizedSources.length && preserveLegacyPointsWhenNoSources) {
    return { ...project, sources: normalizedSources, points: legacyPoints };
  }
  const sourceIds = new Set(normalizedSources.map((source) => source.id));
  const appliedPoints = getAppliedProjectPoints({ sources: normalizedSources });
  const orphanLegacyPoints = preserveOrphanLegacyPoints
    ? legacyPoints.filter((point) => !point.sourceId || !sourceIds.has(point.sourceId))
    : [];
  return {
    ...project,
    sources: normalizedSources,
    points: mergeMeasuredPoints(appliedPoints, orphanLegacyPoints),
  };
}

function addSourceToProject(project, source) {
  const normalizedProject = projectFromObject(project || {});
  const normalizedSource = normalizeProjectSource(source);
  return rebuildProjectPointsFromSources(
    {
      ...normalizedProject,
      sources: [...normalizedProject.sources, normalizedSource],
    },
    { preserveLegacyPointsWhenNoSources: false }
  );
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
    levelingLowerOnlyTolerance: getLevelingLowerOnlyTolerance(legacySurface),
  };
  return {
    ...base,
    ...raw,
    id: raw?.id || base.id,
    zUnits: normalizeZUnits(raw?.zUnits ?? base.zUnits),
    mediaFolder: typeof raw?.mediaFolder === "string" ? raw.mediaFolder : base.mediaFolder,
    surface: { ...base.surface, ...surface },
    sources: normalizeProjectSources(raw?.sources).map((source) => ({
      ...source,
      draft: normalizeDraft(source?.draft) ?? source?.draft,
      appliedDraft: normalizeDraft(source?.appliedDraft) ?? source?.appliedDraft,
      revokedPoints: Array.isArray(source?.revokedPoints) ? source.revokedPoints : source?.revokedPoints,
    })),
    points: Array.isArray(raw?.points)
      ? raw.points.map((point) => normalizeProjectPoint(point, point?.sourceId || "")).filter(Boolean)
      : [],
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
  getLevelingLowerOnlyTolerance,
  PROJECT_SCHEMA_VERSION,
  SUPPORTED_PROJECT_SCHEMA_VERSION,
  makeProject,
  makeProjectSource,
  getProjectSchemaVersion,
  migrateProjectSchema,
  normalizeProjectSchema,
  normalizeProjectSource,
  normalizeProjectSources,
  addSourceToProject,
  getAppliedSources,
  getAppliedProjectPoints,
  rebuildProjectPointsFromSources,
  projectFromObject,
  mergeMeasuredPoints,
  getAxisStep,
  inferDraftFromAppliedPoints,
};
