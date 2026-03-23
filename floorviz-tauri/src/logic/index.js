/**
 * Logic layer: project data model and grid construction.
 */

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
} from "./projectModel.js";

export {
  buildGridFromProject,
  gridToMeasuredPoints,
  transformGridPoints,
  countFiniteGridPoints,
  buildLevelingWorkSummary,
} from "./gridBuilder.js";

export { parseGridFromCsv } from "./csvParser.js";
