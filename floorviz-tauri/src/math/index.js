/**
 * Math layer: pure geometry and fitting algorithms.
 * No React, DOM, or Three.js.
 */

export { triangleCircumradius, pointInTriangle2D, pointOnSegment2D, buildCenteredEdges, locateCenteredIndex } from "./geometry.js";
export { buildAlphaShapeCoverage, alphaShapeContains } from "./alphaShape.js";
export {
  fitPlaneLeastSquares,
  fitLineLeastSquares,
  buildColumnLSQRefGrid,
  meanZ,
  buildPlaneGridFromCoefficients,
  buildPlaneGridFromMmCoefficients,
  buildRuleSupportLine,
} from "./planeFit.js";
