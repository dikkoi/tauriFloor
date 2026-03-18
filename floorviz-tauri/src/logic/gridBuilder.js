/**
 * Module: grid construction from project and leveling summary
 *
 * Contains:
 * - buildGridFromProject, gridToMeasuredPoints, transformGridPoints
 * - countFiniteGridPoints, buildLevelingWorkSummary
 *
 * Used by hooks and solver.
 */

import { buildAlphaShapeCoverage, alphaShapeContains } from "../math/alphaShape.js";
import { buildCenteredEdges } from "../math/geometry.js";
import { getAlphaRadiusCm, normalizeCoverageMode, getAxisStep, normalizeStartCorner, normalizeFillMode } from "./projectModel.js";
import { diagnostic } from "../utils/diagnostic.js";

function countFiniteGridPoints(grid) {
  if (!grid?.xs?.length || !grid?.ys?.length || !Array.isArray(grid?.z)) return 0;
  let count = 0;
  for (let j = 0; j < grid.ys.length; j++) {
    for (let i = 0; i < grid.xs.length; i++) {
      if (Number.isFinite(grid.z?.[j]?.[i])) count++;
    }
  }
  return count;
}

function gridToMeasuredPoints(grid, sourceId) {
  const points = [];
  for (let j = 0; j < grid.ys.length; j++) {
    for (let i = 0; i < grid.xs.length; i++) {
      const z = grid.z[j][i];
      if (!Number.isFinite(z)) continue;
      points.push({
        x: grid.xs[i],
        y: grid.ys[j],
        z,
        sourceId,
        measuredAt: new Date().toISOString(),
      });
    }
  }
  return points;
}

function transformGridPoints(grid, sourceId, draft = {}) {
  if (!grid?.xs?.length || !grid?.ys?.length || !Array.isArray(grid?.z)) return [];

  const baseMinX = Math.min(...grid.xs);
  const baseMinY = Math.min(...grid.ys);
  const baseStepX = getAxisStep(grid.xs);
  const baseStepY = getAxisStep(grid.ys);
  const startX = Number(draft.startX) || 0;
  const startY = Number(draft.startY) || 0;
  const step = Math.max(0.1, Number(draft.step) || 5);
  const startCorner = normalizeStartCorner(draft.startCorner);
  const fillMode = normalizeFillMode(draft.fillMode, draft.axis);

  const points = [];
  for (let j = 0; j < grid.ys.length; j++) {
    for (let i = 0; i < grid.xs.length; i++) {
      const z = grid.z[j]?.[i];
      if (!Number.isFinite(z)) continue;

      const xLocal = (grid.xs[i] - baseMinX) / baseStepX;
      const yLocal = (grid.ys[j] - baseMinY) / baseStepY;
      const along = fillMode === "columns" ? yLocal : xLocal;
      const across = fillMode === "columns" ? xLocal : yLocal;
      const xSign = startCorner === "TR" || startCorner === "BR" ? -1 : 1;
      const ySign = startCorner === "BL" || startCorner === "BR" ? -1 : 1;
      const x = startX + along * step * xSign;
      const y = startY + across * step * ySign;

      points.push({
        x,
        y,
        z,
        sourceId,
        measuredAt: new Date().toISOString(),
      });
    }
  }
  return points;
}

function buildGridFromProject(project) {
  const points = project?.points ?? [];
  if (!points.length) return null;

  const step = Math.max(1, Number(project?.surface?.gridStepCm) || 5);
  const originX = Number(project?.surface?.originX) || 0;
  const originY = Number(project?.surface?.originY) || 0;
  const width = Math.max(step, Number(project?.surface?.widthCm) || step);
  const height = Math.max(step, Number(project?.surface?.heightCm) || step);

  const minX = originX;
  const minY = originY;
  const maxX = originX + width;
  const maxY = originY + height;

  const nx = Math.max(2, Math.floor((maxX - minX) / step) + 1);
  const ny = Math.max(2, Math.floor((maxY - minY) / step) + 1);
  const xs = Array.from({ length: nx }, (_, i) => minX + i * step);
  const ys = Array.from({ length: ny }, (_, j) => minY + j * step);

  if (xs[xs.length - 1] < maxX) xs.push(maxX);
  if (ys[ys.length - 1] < maxY) ys.push(maxY);

  const xsRaw = points.map((pt) => pt.x).filter(Number.isFinite);
  const ysRaw = points.map((pt) => pt.y).filter(Number.isFinite);
  if (!xsRaw.length || !ysRaw.length) return { xs, ys, z: ys.map(() => xs.map(() => NaN)) };

  const coverageMode = normalizeCoverageMode(project?.surface?.coverageMode);
  const alphaShapePack =
    coverageMode === "alpha-shape"
      ? buildAlphaShapeCoverage(points, getAlphaRadiusCm(project?.surface))
      : null;
  const coverageMinX = Math.min(...xsRaw);
  const coverageMaxX = Math.max(...xsRaw);
  const coverageMinY = Math.min(...ysRaw);
  const coverageMaxY = Math.max(...ysRaw);

  diagnostic.time("grid", "buildGridFromProject (z)");
  const z = ys.map((y) =>
    xs.map((x) => {
      if (coverageMode === "bbox") {
        if (x < coverageMinX || x > coverageMaxX || y < coverageMinY || y > coverageMaxY) {
          return NaN;
        }
      } else if (!alphaShapeContains(alphaShapePack, x, y)) {
        return NaN;
      }

      const neighbors = [];
      for (const pt of points) {
        const dx = x - pt.x;
        const dy = y - pt.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < 1e-9) return pt.z;
        neighbors.push({ d2, z: pt.z });
      }
      neighbors.sort((a, b) => a.d2 - b.d2);

      const nearest = neighbors.slice(0, Math.min(8, neighbors.length));
      if (!nearest.length) return NaN;

      let wSum = 0;
      let zwSum = 0;
      for (const n of nearest) {
        const w = 1 / Math.max(1e-9, n.d2);
        wSum += w;
        zwSum += w * n.z;
      }
      return wSum > 0 ? zwSum / wSum : NaN;
    })
  );
  diagnostic.timeEnd("grid", "buildGridFromProject (z)");

  const finiteCount = countFiniteGridPoints({ xs, ys, z });
  diagnostic.log("grid", "buildGridFromProject", {
    coverageMode,
    points: points.length,
    size: `${xs.length}×${ys.length}`,
    finiteCells: finiteCount,
  });

  return { xs, ys, z };
}

function buildLevelingWorkSummary({ grid, cutGridMm, fillGridMm, cutCost, fillCost }) {
  if (
    !grid?.xs?.length ||
    !grid?.ys?.length ||
    !Array.isArray(cutGridMm) ||
    !Array.isArray(fillGridMm)
  ) {
    return null;
  }

  const xEdges = buildCenteredEdges(grid.xs);
  const yEdges = buildCenteredEdges(grid.ys);
  if (xEdges.length !== grid.xs.length + 1 || yEdges.length !== grid.ys.length + 1) return null;

  let totalCutMm = 0;
  let totalFillMm = 0;
  let maxCutMm = 0;
  let maxFillMm = 0;
  let totalCutVolumeCm3 = 0;
  let totalFillVolumeCm3 = 0;
  let totalCost = 0;
  let workPointCount = 0;

  for (let j = 0; j < grid.ys.length; j++) {
    const cellHeightCm = Math.max(0, yEdges[j + 1] - yEdges[j]);
    for (let i = 0; i < grid.xs.length; i++) {
      const cellWidthCm = Math.max(0, xEdges[i + 1] - xEdges[i]);
      const areaCm2 = cellWidthCm * cellHeightCm;
      const cutMm = Math.max(0, Number(cutGridMm?.[j]?.[i]) || 0);
      const fillMm = Math.max(0, Number(fillGridMm?.[j]?.[i]) || 0);
      if (cutMm > 0 || fillMm > 0) workPointCount++;
      totalCutMm += cutMm;
      totalFillMm += fillMm;
      maxCutMm = Math.max(maxCutMm, cutMm);
      maxFillMm = Math.max(maxFillMm, fillMm);
      totalCutVolumeCm3 += areaCm2 * (cutMm / 10);
      totalFillVolumeCm3 += areaCm2 * (fillMm / 10);
      totalCost += cutMm * cutCost + fillMm * fillCost;
    }
  }

  return {
    totalCutMm,
    totalFillMm,
    maxCutMm,
    maxFillMm,
    totalCutVolumeLiters: totalCutVolumeCm3 / 1000,
    totalFillVolumeLiters: totalFillVolumeCm3 / 1000,
    totalCost,
    workPointCount,
  };
}

export {
  buildGridFromProject,
  gridToMeasuredPoints,
  transformGridPoints,
  countFiniteGridPoints,
  buildLevelingWorkSummary,
};
