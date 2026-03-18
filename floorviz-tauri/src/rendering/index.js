/**
 * Rendering layer: Three.js geometry and vertex colors.
 */

export {
  buildSurfaceTopology,
  updateSurfacePositionsZ,
  buildSurfaceTopologyWithCellQuads,
  updateSurfacePositionsZCellQuads,
  buildSurfaceGeometry,
} from "./surfaceGeometry.js";
export { buildResidualColors, getResidualDisplayColor, buildDeviationTexture } from "./residualColors.js";
