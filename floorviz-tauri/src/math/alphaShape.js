/**
 * Module: alpha shape coverage
 *
 * Contains:
 * - buildAlphaShapeCoverage (Delaunay-based alpha shape)
 * - alphaShapeContains (point-in-coverage test)
 *
 * Used by grid builder for concave hull coverage.
 */

import { Delaunay } from "d3-delaunay";
import { triangleCircumradius, pointInTriangle2D, pointOnSegment2D } from "./geometry.js";

function buildAlphaShapeCoverage(points, alphaRadius) {
  const uniquePoints = [];
  const pointKeySet = new Set();
  for (const pt of points) {
    if (!Number.isFinite(pt?.x) || !Number.isFinite(pt?.y)) continue;
    const key = `${pt.x}|${pt.y}`;
    if (pointKeySet.has(key)) continue;
    pointKeySet.add(key);
    uniquePoints.push({ x: pt.x, y: pt.y });
  }

  if (!uniquePoints.length) {
    return { pointKeySet, triangles: [], segments: [] };
  }

  const delaunay = Delaunay.from(
    uniquePoints,
    (pt) => pt.x,
    (pt) => pt.y
  );

  const triangles = [];
  const segmentMap = new Map();
  const addSegment = (i, j) => {
    const key = i < j ? `${i}|${j}` : `${j}|${i}`;
    if (segmentMap.has(key)) return;
    const a = uniquePoints[i];
    const b = uniquePoints[j];
    const distance = Math.hypot(a.x - b.x, a.y - b.y);
    if (distance <= alphaRadius * 2 + 1e-9) {
      segmentMap.set(key, [a, b]);
    }
  };

  for (let i = 0; i < delaunay.triangles.length; i += 3) {
    const ia = delaunay.triangles[i];
    const ib = delaunay.triangles[i + 1];
    const ic = delaunay.triangles[i + 2];
    const a = uniquePoints[ia];
    const b = uniquePoints[ib];
    const c = uniquePoints[ic];
    if (triangleCircumradius(a, b, c) <= alphaRadius + 1e-9) {
      triangles.push([a, b, c]);
      addSegment(ia, ib);
      addSegment(ib, ic);
      addSegment(ic, ia);
    }
  }

  for (let i = 0; i < uniquePoints.length; i++) {
    for (const j of delaunay.neighbors(i)) addSegment(i, j);
  }

  return {
    pointKeySet,
    triangles,
    segments: [...segmentMap.values()],
  };
}

function alphaShapeContains(pack, x, y) {
  if (!pack) return true;
  if (pack.pointKeySet.has(`${x}|${y}`)) return true;
  for (const [a, b, c] of pack.triangles) {
    if (pointInTriangle2D(x, y, a, b, c)) return true;
  }
  for (const [a, b] of pack.segments) {
    if (pointOnSegment2D(x, y, a, b)) return true;
  }
  return false;
}

export { buildAlphaShapeCoverage, alphaShapeContains };
