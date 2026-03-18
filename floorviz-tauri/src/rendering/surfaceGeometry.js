/**
 * Module: Three.js surface geometry
 *
 * Contains:
 * - buildSurfaceTopology: каркас один раз (XY + Z=0, indices, color buffer).
 * - updateSurfacePositionsZ: обновление только Z и нормалей без пересоздания geometry.
 * - buildSurfaceGeometry: монолит для support/reference плоскостей.
 *
 * Used by ThreeView. Depends on math for meanZ.
 */

import * as THREE from "three";
import { meanZ } from "../math/planeFit.js";
import { diagnostic } from "../utils/diagnostic.js";

const DEFAULT_GRAY = [0.9, 0.9, 0.92];

function buildSurfaceTopology({ xs, ys, values, flipX, flipY }) {
  const nx = xs.length;
  const ny = ys.length;
  const minX = xs[0];
  const maxX = xs[nx - 1];
  const minY = ys[0];
  const maxY = ys[ny - 1];
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;

  const positions = new Float32Array(nx * ny * 3);
  const colors = new Float32Array(nx * ny * 3);
  const valid = new Uint8Array(nx * ny);
  const pIndexToIJ = new Int32Array(nx * ny * 2);

  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const idx = j * nx + i;
      pIndexToIJ[idx * 2] = i;
      pIndexToIJ[idx * 2 + 1] = j;

      const xCentered = xs[i] - cx;
      const yCentered = ys[j] - cy;
      const x = flipX ? -xCentered : xCentered;
      const y = flipY ? -yCentered : yCentered;

      positions[idx * 3] = x;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = 0;

      colors[idx * 3] = DEFAULT_GRAY[0];
      colors[idx * 3 + 1] = DEFAULT_GRAY[1];
      colors[idx * 3 + 2] = DEFAULT_GRAY[2];

      valid[idx] = Number.isFinite(values[j][i]) ? 1 : 0;
    }
  }

  const indices = [];
  const isValid = (idx) => valid[idx] === 1;
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i;
      const b = a + 1;
      const c = a + nx;
      const d = c + 1;
      if (isValid(a) && isValid(c) && isValid(b)) indices.push(a, c, b);
      if (isValid(b) && isValid(c) && isValid(d)) indices.push(b, c, d);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  geom.computeBoundingSphere();
  geom.computeBoundsTree();

  diagnostic.log("renderer", "geometry created", {
    vertices: nx * ny,
    indices: indices.length / 3,
  });

  const dims = { width: maxX - minX, height: maxY - minY };
  const bbox = { minX, maxX, minY, maxY, cx, cy };

  return { geom, dims, bbox, valid, pIndexToIJ, nx, ny };
}

/**
 * Build smooth surface with one quad per cell; each quad has 4 vertices with same UV so texture NEAREST = 1 pixel per cell.
 * Positions at cell corners (bilinear Z); 4 vertices per cell, no sharing, so each quad has constant UV.
 * Returns null if nx < 2 or ny < 2 (cannot build corners).
 */
function buildSurfaceTopologyWithCellQuads({ xs, ys, values, flipX, flipY }) {
  const nx = xs?.length ?? 0;
  const ny = ys?.length ?? 0;
  if (nx < 2 || ny < 2) return null;
  if (!values?.length || !values[0]?.length) return null;
  if (values.length !== ny || values[0].length !== nx) return null;
  const minX = xs[0];
  const maxX = xs[nx - 1];
  const minY = ys[0];
  const maxY = ys[ny - 1];
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const spanX = nx > 1 ? (maxX - minX) / (nx - 1) : 1;
  const spanY = ny > 1 ? (maxY - minY) / (ny - 1) : 1;

  const cornerX = (ci) =>
    ci === 0 ? minX - spanX / 2
      : ci === nx ? maxX + spanX / 2
      : (xs[ci - 1] + xs[ci]) / 2;
  const cornerY = (cj) =>
    cj === 0 ? minY - spanY / 2
      : cj === ny ? maxY + spanY / 2
      : (ys[cj - 1] + ys[cj]) / 2;

  const nVertices = nx * ny * 4;
  const positions = new Float32Array(nVertices * 3);
  const uvs = new Float32Array(nVertices * 2);

  let v = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const uCenter = (i + 0.5) / nx;
      const vCenter = (j + 0.5) / ny;
      const corners = [
        [i, j],
        [i + 1, j],
        [i + 1, j + 1],
        [i, j + 1],
      ];
      for (const [ci, cj] of corners) {
        let x = cornerX(ci) - cx;
        let y = cornerY(cj) - cy;
        if (flipX) x = -x;
        if (flipY) y = -y;
        positions[v * 3] = x;
        positions[v * 3 + 1] = y;
        positions[v * 3 + 2] = 0;
        uvs[v * 2] = uCenter;
        uvs[v * 2 + 1] = vCenter;
        v++;
      }
    }
  }

  const valid = new Uint8Array(nx * ny);
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++)
      valid[j * nx + i] = Number.isFinite(values[j][i]) ? 1 : 0;

  const indices = [];
  for (let cell = 0; cell < nx * ny; cell++) {
    const base = cell * 4;
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  const pIndexToIJ = new Int32Array(nVertices * 2);
  for (let cell = 0; cell < nx * ny; cell++) {
    const i = cell % nx;
    const j = Math.floor(cell / nx);
    for (let k = 0; k < 4; k++) {
      const v = cell * 4 + k;
      pIndexToIJ[v * 2] = i;
      pIndexToIJ[v * 2 + 1] = j;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  geom.computeBoundingSphere();
  geom.computeBoundsTree();

  const dims = { width: maxX - minX, height: maxY - minY };
  const bbox = { minX, maxX, minY, maxY, cx, cy };

  return { geom, dims, bbox, valid, pIndexToIJ, nx, ny, cellQuads: true };
}

function updateSurfacePositionsZCellQuads(built, values, heightExag, invertZ) {
  if (!built?.geom?.attributes?.position || !built.cellQuads) return;
  const { nx, ny } = built;
  const pos = built.geom.attributes.position;
  const cz = meanZ(values);

  built.bbox.cz = cz;

  let v = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const corners = [
        [i, j],
        [i + 1, j],
        [i + 1, j + 1],
        [i, j + 1],
      ];
      for (const [ci, cj] of corners) {
        let z = 0;
        let n = 0;
        for (let jj = Math.max(0, cj - 1); jj < Math.min(ny, cj + 1); jj++) {
          for (let ii = Math.max(0, ci - 1); ii < Math.min(nx, ci + 1); ii++) {
            const val = values[jj][ii];
            if (Number.isFinite(val)) { z += val; n++; }
          }
        }
        z = n > 0 ? (z / n - cz) * heightExag : 0;
        if (invertZ) z = -z;
        pos.setZ(v, z);
        v++;
      }
    }
  }

  pos.needsUpdate = true;
  built.geom.computeVertexNormals();
  built.geom.computeBoundingSphere();
  if (built.geom.disposeBoundsTree) built.geom.disposeBoundsTree();
  if (built.geom.computeBoundsTree) built.geom.computeBoundsTree();
}

function updateSurfacePositionsZ(built, values, heightExag, invertZ) {
  if (!built?.geom?.attributes?.position || !built.valid) return;
  const { nx, ny, valid } = built;
  const pos = built.geom.attributes.position;
  const cz = meanZ(values);

  built.bbox.cz = cz;

  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const idx = j * nx + i;
      const ok = valid[idx] === 1;
      const v = values[j][i];
      let newZ = ok && Number.isFinite(v) ? (v - cz) * heightExag : 0;
      if (invertZ) newZ = -newZ;
      pos.setZ(idx, newZ);
    }
  }

  pos.needsUpdate = true;
  built.geom.computeVertexNormals();
  built.geom.computeBoundingSphere();
  if (built.geom.disposeBoundsTree) built.geom.disposeBoundsTree();
  built.geom.computeBoundsTree();
}

function buildSurfaceGeometry({
  xs,
  ys,
  values,
  heightExag,
  invertZ,
  flipX,
  flipY,
  zCenter,
}) {
  const nx = xs.length,
    ny = ys.length;

  const minX = xs[0],
    maxX = xs[nx - 1];
  const minY = ys[0],
    maxY = ys[ny - 1];
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;

  const cz = Number.isFinite(zCenter) ? zCenter : meanZ(values);

  const positions = new Float32Array(nx * ny * 3);
  const valid = new Uint8Array(nx * ny);
  const pIndexToIJ = new Int32Array(nx * ny * 2);

  let p = 0;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const idx = j * nx + i;
      pIndexToIJ[idx * 2] = i;
      pIndexToIJ[idx * 2 + 1] = j;

      const wx = xs[i];
      const wy = ys[j];

      const xCentered = wx - cx;
      const yCentered = wy - cy;

      const x = flipX ? -xCentered : xCentered;
      const y = flipY ? -yCentered : yCentered;

      const v = values[j][i];
      const ok = Number.isFinite(v);
      valid[idx] = ok ? 1 : 0;

      const zc = ok ? v - cz : 0;
      const zScaled = (invertZ ? -zc : zc) * heightExag;

      positions[p++] = x;
      positions[p++] = y;
      positions[p++] = zScaled;
    }
  }

  const indices = [];
  const isValid = (idx) => valid[idx] === 1;

  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i;
      const b = a + 1;
      const c = a + nx;
      const d = c + 1;

      if (isValid(a) && isValid(c) && isValid(b)) indices.push(a, c, b);
      if (isValid(b) && isValid(c) && isValid(d)) indices.push(b, c, d);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  geom.computeBoundingSphere();

  diagnostic.log("renderer", "geometry created", {
    vertices: positions.length / 3,
    indices: indices.length / 3,
  });

  const dims = { width: maxX - minX, height: maxY - minY };
  const bbox = { minX, maxX, minY, maxY, cx, cy, cz };

  return { geom, dims, bbox, valid, pIndexToIJ, nx, ny };
}

export {
  buildSurfaceTopology,
  updateSurfacePositionsZ,
  buildSurfaceTopologyWithCellQuads,
  updateSurfacePositionsZCellQuads,
  buildSurfaceGeometry,
};
