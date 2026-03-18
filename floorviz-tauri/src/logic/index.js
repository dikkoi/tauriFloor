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
  makeProject,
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
