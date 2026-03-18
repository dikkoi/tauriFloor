/**
 * Module: geometry utilities
 *
 * Contains:
 * - triangle circumradius
 * - point-in-triangle / point-on-segment (2D)
 * - centered edges and index lookup for grids
 *
 * Used by alpha shape and grid logic.
 */

function triangleCircumradius(a, b, c) {
  const ab = Math.hypot(a.x - b.x, a.y - b.y);
  const bc = Math.hypot(b.x - c.x, b.y - c.y);
  const ca = Math.hypot(c.x - a.x, c.y - a.y);
  const twiceArea = Math.abs(
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
  );
  if (twiceArea < 1e-9) return Infinity;
  return (ab * bc * ca) / (2 * twiceArea);
}

function pointInTriangle2D(px, py, a, b, c, eps = 1e-9) {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const acx = c.x - a.x;
  const acy = c.y - a.y;
  const apx = px - a.x;
  const apy = py - a.y;
  const denom = abx * acy - aby * acx;
  if (Math.abs(denom) < eps) return false;

  const u = (apx * acy - apy * acx) / denom;
  const v = (abx * apy - aby * apx) / denom;
  const w = 1 - u - v;
  return u >= -eps && v >= -eps && w >= -eps;
}

function pointOnSegment2D(px, py, a, b, eps = 1e-6) {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const apx = px - a.x;
  const apy = py - a.y;
  const ab2 = abx * abx + aby * aby;
  if (ab2 < eps) return Math.hypot(apx, apy) <= eps;

  const t = (apx * abx + apy * aby) / ab2;
  if (t < -eps || t > 1 + eps) return false;
  const projX = a.x + abx * t;
  const projY = a.y + aby * t;
  return Math.hypot(px - projX, py - projY) <= eps;
}

function buildCenteredEdges(arr) {
  if (!Array.isArray(arr) || arr.length === 0) return [];
  if (arr.length === 1) return [arr[0] - 0.5, arr[0] + 0.5];

  const edges = new Array(arr.length + 1);
  edges[0] = arr[0] - (arr[1] - arr[0]) / 2;
  for (let i = 1; i < arr.length; i++) edges[i] = (arr[i - 1] + arr[i]) / 2;
  edges[arr.length] = arr[arr.length - 1] + (arr[arr.length - 1] - arr[arr.length - 2]) / 2;
  return edges;
}

function locateCenteredIndex(edges, value) {
  if (!edges.length || value < edges[0] || value > edges[edges.length - 1]) return -1;
  if (value === edges[edges.length - 1]) return edges.length - 2;

  let lo = 0;
  let hi = edges.length - 2;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (value < edges[mid]) hi = mid - 1;
    else if (value > edges[mid + 1]) lo = mid + 1;
    else return mid;
  }
  return -1;
}

export {
  triangleCircumradius,
  pointInTriangle2D,
  pointOnSegment2D,
  buildCenteredEdges,
  locateCenteredIndex,
};
