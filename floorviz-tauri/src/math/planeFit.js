/**
 * Module: plane fitting utilities
 *
 * Contains:
 * - least squares plane fitting (plane, line)
 * - buildColumnLSQRefGrid, meanZ
 * - buildPlaneGridFromCoefficients, buildPlaneGridFromMmCoefficients
 * - buildRuleSupportLine (segment support line for profile)
 *
 * Used by surface solver and rendering.
 */

function fitLineLeastSquares(ts, zs) {
  // z = p*t + q
  let n = 0,
    Stt = 0,
    St1 = 0,
    S11 = 0,
    Stz = 0,
    S1z = 0;
  for (let k = 0; k < ts.length; k++) {
    const t = ts[k];
    const z = zs[k];
    if (!Number.isFinite(t) || !Number.isFinite(z)) continue;
    n++;
    Stt += t * t;
    St1 += t;
    S11 += 1;
    Stz += t * z;
    S1z += z;
  }
  if (n < 2) return null;

  const det = Stt * S11 - St1 * St1;
  if (Math.abs(det) < 1e-12) return null;

  const p = (Stz * S11 - St1 * S1z) / det;
  const q = (Stt * S1z - St1 * Stz) / det;
  return { p, q, lineZ: (t) => p * t + q };
}

function buildColumnLSQRefGrid(xs, ys, zGrid) {
  const ny = ys.length,
    nx = xs.length;
  const out = Array.from({ length: ny }, () => Array(nx).fill(NaN));

  for (let i = 0; i < nx; i++) {
    const ts = [];
    const zs = [];
    for (let j = 0; j < ny; j++) {
      ts.push(ys[j]);
      zs.push(zGrid[j][i]);
    }
    const fit = fitLineLeastSquares(ts, zs);
    if (!fit) continue;

    for (let j = 0; j < ny; j++) {
      out[j][i] = fit.lineZ(ys[j]);
    }
  }
  return out;
}

function fitPlaneLeastSquares(xs, ys, zGrid) {
  // z = a*x + b*y + c
  let Sxx = 0,
    Sxy = 0,
    Sx1 = 0;
  let Syy = 0,
    Sy1 = 0,
    S11 = 0;
  let Sxz = 0,
    Syz = 0,
    S1z = 0;
  let count = 0;

  for (let j = 0; j < ys.length; j++) {
    for (let i = 0; i < xs.length; i++) {
      const z = zGrid[j][i];
      if (!Number.isFinite(z)) continue;
      const x = xs[i],
        y = ys[j];
      count++;

      Sxx += x * x;
      Sxy += x * y;
      Sx1 += x;
      Syy += y * y;
      Sy1 += y;
      S11 += 1;

      Sxz += x * z;
      Syz += y * z;
      S1z += z;
    }
  }

  if (count < 3)
    throw new Error("МНК: недостаточно валидных точек (нужно ≥3).");

  const A = [
    [Sxx, Sxy, Sx1, Sxz],
    [Sxy, Syy, Sy1, Syz],
    [Sx1, Sy1, S11, S1z],
  ];

  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(A[r][col]) > Math.abs(A[pivot][col])) pivot = r;
    }
    if (Math.abs(A[pivot][col]) < 1e-12)
      throw new Error("МНК: вырожденная система.");
    if (pivot !== col) [A[pivot], A[col]] = [A[col], A[pivot]];

    const div = A[col][col];
    for (let c = col; c < 4; c++) A[col][c] /= div;

    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = A[r][col];
      for (let c = col; c < 4; c++) A[r][c] -= f * A[col][c];
    }
  }

  const a = A[0][3],
    b = A[1][3],
    c = A[2][3];
  return { a, b, c, planeZ: (x, y) => a * x + b * y + c };
}

function meanZ(zGrid) {
  let sum = 0,
    cnt = 0;
  for (const row of zGrid)
    for (const v of row) {
      if (!Number.isFinite(v)) continue;
      sum += v;
      cnt++;
    }
  return cnt ? sum / cnt : 0;
}

function buildPlaneGridFromCoefficients(grid, plane) {
  if (!grid || !plane) return null;
  const a = Number(plane.a);
  const b = Number(plane.b);
  const c = Number(plane.c);
  if (![a, b, c].every(Number.isFinite)) return null;

  return {
    xs: grid.xs,
    ys: grid.ys,
    z: grid.ys.map((y) => grid.xs.map((x) => a * x + b * y + c)),
  };
}

function buildPlaneGridFromMmCoefficients(grid, plane, unitToMm) {
  if (!grid || !plane || !Number.isFinite(unitToMm) || unitToMm <= 0) return null;
  const a = Number(plane.a);
  const b = Number(plane.b);
  const c = Number(plane.c);
  if (![a, b, c].every(Number.isFinite)) return null;

  return {
    xs: grid.xs,
    ys: grid.ys,
    z: grid.ys.map((y) => grid.xs.map((x) => (a * x + b * y + c) / unitToMm)),
  };
}

function buildRuleSupportLine(segmentSamples, displayZ, segmentStart, segmentEnd) {
  const points = segmentSamples
    .map((sample) => ({ pos: sample.pos, z: displayZ(sample.realZ) }))
    .filter((point) => Number.isFinite(point.z));
  if (points.length < 2) return null;

  const segmentCenter = (segmentStart + segmentEnd) / 2;
  const tryBuild = (requireStableSupports) => {
    let best = null;

    for (let i = 0; i < points.length - 1; i++) {
      for (let j = i + 1; j < points.length; j++) {
        const a = points[i];
        const b = points[j];
        const span = b.pos - a.pos;
        if (span <= 1e-9) continue;
        if (requireStableSupports && (segmentCenter < a.pos || segmentCenter > b.pos)) continue;

        const lineAt = (x) => a.z + ((b.z - a.z) * (x - a.pos)) / span;
        let ok = true;
        let maxGap = -Infinity;
        let sumGap = 0;
        let maxGapPoint = null;

        for (const point of points) {
          const gap = lineAt(point.pos) - point.z;
          if (gap < -1e-6) {
            ok = false;
            break;
          }
          if (gap > maxGap) {
            maxGap = gap;
            maxGapPoint = {
              pos: point.pos,
              floorZ: point.z,
              lineZ: lineAt(point.pos),
              gap,
            };
          }
          sumGap += gap;
        }

        if (!ok) continue;

        const meanGap = sumGap / points.length;
        const centerHeight = lineAt(segmentCenter);
        if (
          !best ||
          meanGap < best.meanGap - 1e-6 ||
          (Math.abs(meanGap - best.meanGap) <= 1e-6 && maxGap < best.maxGap - 1e-6) ||
          (Math.abs(meanGap - best.meanGap) <= 1e-6 &&
            Math.abs(maxGap - best.maxGap) <= 1e-6 &&
            centerHeight < best.centerHeight)
        ) {
          best = {
            supportA: a,
            supportB: b,
            lineAt,
            meanGap,
            maxGap,
            maxGapPoint,
            centerHeight,
            stable: requireStableSupports,
          };
        }
      }
    }

    return best;
  };

  const best = tryBuild(true) ?? tryBuild(false);
  if (!best) return null;

  return {
    ...best,
    values: segmentSamples.map((sample) => ({ pos: sample.pos, z: best.lineAt(sample.pos) })),
    gapPoints: points
      .map((point) => ({
        pos: point.pos,
        floorZ: point.z,
        lineZ: best.lineAt(point.pos),
        gap: best.lineAt(point.pos) - point.z,
      }))
      .filter((point) => Math.abs(point.gap) > 1e-6),
  };
}

export {
  fitLineLeastSquares,
  buildColumnLSQRefGrid,
  fitPlaneLeastSquares,
  meanZ,
  buildPlaneGridFromCoefficients,
  buildPlaneGridFromMmCoefficients,
  buildRuleSupportLine,
};
