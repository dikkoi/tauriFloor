/**
 * Module: residual/Δ vertex colors for Three.js
 *
 * Contains:
 * - buildResidualColors (BufferAttribute from residual grid + palette)
 * - getResidualDisplayColor (single color for a value)
 *
 * Used by ThreeView and Heatmap. Depends on utils/colors.
 */

import * as THREE from "three";
import { hexToRgb01, divergingColor } from "../utils/colors.js";
import { diagnostic } from "../utils/diagnostic.js";

function getResidualDisplayColor({
  value,
  colorScaleAbs,
  negRGB,
  zeroRGB,
  posRGB,
  toleranceMode,
  criticalThreshold,
  showOnlyCritical,
}) {
  if (!Number.isFinite(value)) return [0.86, 0.88, 0.91];

  const scale = Math.max(1e-9, colorScaleAbs);
  const clamped = Math.max(-scale, Math.min(scale, value));
  const isCritical = Math.abs(value) >= criticalThreshold;

  if (toleranceMode === "threshold") {
    if (!isCritical) return showOnlyCritical ? [0.93, 0.94, 0.96] : zeroRGB;

    const span = Math.max(1e-9, scale - criticalThreshold);
    const magnitude = Math.min(
      1,
      Math.max(0, (Math.abs(clamped) - criticalThreshold) / span)
    );
    const normalized = clamped >= 0 ? magnitude : -magnitude;
    return divergingColor(normalized, negRGB, zeroRGB, posRGB);
  }

  if (showOnlyCritical && !isCritical) return [0.93, 0.94, 0.96];

  const normalized = clamped / scale;
  return divergingColor(normalized, negRGB, zeroRGB, posRGB);
}

function buildResidualColors({
  residualGrid,
  built,
  palette,
  colorScaleAbs,
  toleranceMode,
  criticalThreshold,
  showOnlyCritical,
}) {
  const { nx, ny, valid } = built;

  let min = Infinity,
    max = -Infinity;
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      const r = residualGrid[j][i];
      if (!Number.isFinite(r)) continue;
      if (r < min) min = r;
      if (r > max) max = r;
    }
  let maxAbsAuto = Math.max(Math.abs(min), Math.abs(max));
  if (!Number.isFinite(maxAbsAuto) || maxAbsAuto === 0) maxAbsAuto = 1;

  const negRGB = hexToRgb01(palette.neg);
  const zeroRGB = hexToRgb01(palette.zero);
  const posRGB = hexToRgb01(palette.pos);

  const colors = new Float32Array(nx * ny * 3);
  let p = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const idx = j * nx + i;

      if (valid[idx] !== 1) {
        colors[p++] = 0.86;
        colors[p++] = 0.88;
        colors[p++] = 0.91;
        continue;
      }

      const c = getResidualDisplayColor({
        value: residualGrid[j][i],
        colorScaleAbs,
        negRGB,
        zeroRGB,
        posRGB,
        toleranceMode,
        criticalThreshold,
        showOnlyCritical,
      });
      colors[p++] = c[0];
      colors[p++] = c[1];
      colors[p++] = c[2];
    }
  }

  diagnostic.log("renderer", "color builder результат", {
    min,
    max,
    maxAbsAuto,
    vertices: nx * ny,
    validVertices: Array.from(valid).filter((v) => v === 1).length,
  });

  return {
    attr: new THREE.BufferAttribute(colors, 3),
    maxAbsAuto,
    min,
    max,
  };
}

/**
 * Build a DataTexture for discrete per-cell deviation display.
 * Size nx×ny, 1 pixel = 1 cell, NEAREST sampling so no interpolation between cells.
 */
function buildDeviationTexture({
  residualGrid,
  nx,
  ny,
  valid,
  palette,
  colorScaleAbs,
  toleranceMode,
  criticalThreshold,
  showOnlyCritical,
}) {
  let min = Infinity,
    max = -Infinity;
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      const r = residualGrid[j][i];
      if (!Number.isFinite(r)) continue;
      if (r < min) min = r;
      if (r > max) max = r;
    }
  const maxAbsAuto = Math.max(1e-9, Math.max(Math.abs(min), Math.abs(max)));
  const negRGB = hexToRgb01(palette.neg);
  const zeroRGB = hexToRgb01(palette.zero);
  const posRGB = hexToRgb01(palette.pos);

  const data = new Uint8Array(nx * ny * 4);
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const idx = (j * nx + i) * 4;
      const val = residualGrid[j][i];
      const ok = valid && valid[j * nx + i] === 1;
      const c = ok && Number.isFinite(val)
        ? getResidualDisplayColor({
            value: val,
            colorScaleAbs: colorScaleAbs || maxAbsAuto,
            negRGB,
            zeroRGB,
            posRGB,
            toleranceMode,
            criticalThreshold,
            showOnlyCritical,
          })
        : [0.86, 0.88, 0.91];
      data[idx] = Math.round(c[0] * 255);
      data[idx + 1] = Math.round(c[1] * 255);
      data[idx + 2] = Math.round(c[2] * 255);
      data[idx + 3] = 255;
    }
  }
  const texture = new THREE.DataTexture(data, nx, ny);
  texture.format = THREE.RGBAFormat;
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.needsUpdate = true;
  return { texture, min, max, maxAbsAuto };
}

export { buildResidualColors, getResidualDisplayColor, buildDeviationTexture };
