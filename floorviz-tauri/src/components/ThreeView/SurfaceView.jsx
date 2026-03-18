/**
 * Module: 3D surface view (Three.js canvas).
 */
import React, { useMemo, useRef, useEffect, useState } from "react";
import * as THREE from "three";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Grid } from "@react-three/drei";
import { MOUSE } from "three";
import {
  buildSurfaceTopology,
  updateSurfacePositionsZ,
  buildSurfaceTopologyWithCellQuads,
  updateSurfacePositionsZCellQuads,
  buildSurfaceGeometry,
  buildResidualColors,
  buildDeviationTexture,
} from "@/rendering";
import { meanZ } from "@/math";
import { Legend } from "./Legend.jsx";
import { diagnostic } from "@/utils/diagnostic.js";

export function SurfaceView({
  title,
  grid,
  values,
  supportPlaneGrid,
  referencePlaneGrid,
  residualGridForColors,
  refGrid,
  heightExag,
  invertZ,
  flipX,
  flipY,
  palette,
  colorScaleAbs,
  legendLabel = "Δ (мм)",
  viewMode,
  onHover,
  showLegend,
  panSpeed,
  toleranceMode,
  criticalThreshold,
  criticalCells = [],
  showOnlyCritical,
  useDiscreteCells = false,
}) {
  const displayFlipX = flipX;
  const displayFlipY = !flipY;

  const [residualStats, setResidualStats] = useState(null);
  const [wireframeVersion, setWireframeVersion] = useState(0);
  const lastValidResidualGridRef = useRef(null);
  if (residualGridForColors) lastValidResidualGridRef.current = residualGridForColors;
  const effectiveResidualGrid = residualGridForColors ?? lastValidResidualGridRef.current;

  const built = useMemo(() => {
    if (!grid || !values) return null;

    diagnostic.log("renderer", "передача в SurfaceView", {
      gridSize: `${grid.xs?.length ?? 0}×${grid.ys?.length ?? 0}`,
      useDiscreteCells,
    });

    let result = null;
    if (useDiscreteCells) {
      result = buildSurfaceTopologyWithCellQuads({
        xs: grid.xs,
        ys: grid.ys,
        values,
        flipX: displayFlipX,
        flipY: displayFlipY,
      });
    }
    if (!result) {
      result = buildSurfaceTopology({
        xs: grid.xs,
        ys: grid.ys,
        values,
        flipX: displayFlipX,
        flipY: displayFlipY,
      });
    }
    result.bbox.cz = meanZ(values);
    return result;
  }, [grid, values, displayFlipX, displayFlipY, useDiscreteCells]);

  useEffect(() => {
    if (!built?.geom) return;
    if (built.cellQuads) {
      updateSurfacePositionsZCellQuads(built, values, heightExag, invertZ);
    } else {
      updateSurfacePositionsZ(built, values, heightExag, invertZ);
    }
    setWireframeVersion((v) => v + 1);
  }, [built, values, heightExag, invertZ]);

  const prevGeomRef = useRef(null);
  useEffect(() => {
    const geom = built?.geom ?? null;
    const prev = prevGeomRef.current;
    prevGeomRef.current = geom;
    return () => {
      if (prev?.disposeBoundsTree) prev.disposeBoundsTree();
    };
  }, [built?.geom]);

  const deviationTextureResult = useMemo(() => {
    if (!useDiscreteCells || !effectiveResidualGrid || !built?.valid) return null;
    return buildDeviationTexture({
      residualGrid: effectiveResidualGrid,
      nx: built.nx,
      ny: built.ny,
      valid: built.valid,
      palette,
      colorScaleAbs,
      toleranceMode,
      criticalThreshold,
      showOnlyCritical,
    });
  }, [
    useDiscreteCells,
    effectiveResidualGrid,
    built?.valid,
    built?.nx,
    built?.ny,
    palette,
    colorScaleAbs,
    toleranceMode,
    criticalThreshold,
    showOnlyCritical,
  ]);
  const deviationTexture = deviationTextureResult?.texture ?? null;
  const prevTextureRef = useRef(null);
  useEffect(() => {
    if (useDiscreteCells && deviationTextureResult) {
      setResidualStats({
        min: deviationTextureResult.min,
        max: deviationTextureResult.max,
        maxAbsAuto: deviationTextureResult.maxAbsAuto,
      });
    }
  }, [useDiscreteCells, deviationTextureResult]);
  useEffect(() => {
    const prev = prevTextureRef.current;
    prevTextureRef.current = deviationTexture;
    if (prev && prev !== deviationTexture && prev.dispose) prev.dispose();
  }, [deviationTexture]);

  useEffect(() => {
    if ((useDiscreteCells && built?.cellQuads) || !built?.geom?.attributes?.color) return;
    const colorAttr = built.geom.attributes.color;
    const arr = colorAttr.array;
    const n = built.nx * built.ny;
    if (effectiveResidualGrid) {
      const pack = buildResidualColors({
        residualGrid: effectiveResidualGrid,
        built,
        palette,
        colorScaleAbs,
        toleranceMode,
        criticalThreshold,
        showOnlyCritical,
      });
      if (pack.attr.array.length === arr.length) {
        arr.set(pack.attr.array);
      }
      colorAttr.needsUpdate = true;
      setResidualStats(pack);
    } else {
      for (let i = 0; i < n; i++) {
        arr[i * 3] = 0.9;
        arr[i * 3 + 1] = 0.9;
        arr[i * 3 + 2] = 0.92;
      }
      colorAttr.needsUpdate = true;
      setResidualStats(null);
    }
  }, [
    useDiscreteCells,
    built,
    effectiveResidualGrid,
    palette,
    colorScaleAbs,
    toleranceMode,
    criticalThreshold,
    showOnlyCritical,
  ]);
  const supportPlaneBuilt = useMemo(() => {
    if (!supportPlaneGrid?.xs?.length || !supportPlaneGrid?.ys?.length) return null;
    return buildSurfaceGeometry({
      xs: supportPlaneGrid.xs,
      ys: supportPlaneGrid.ys,
      values: supportPlaneGrid.z,
      heightExag,
      invertZ,
      flipX: displayFlipX,
      flipY: displayFlipY,
      zCenter: built?.bbox?.cz,
    });
  }, [supportPlaneGrid, heightExag, invertZ, displayFlipX, displayFlipY, built?.bbox?.cz]);
  const referencePlaneBuilt = useMemo(() => {
    if (!referencePlaneGrid?.xs?.length || !referencePlaneGrid?.ys?.length) return null;
    return buildSurfaceGeometry({
      xs: referencePlaneGrid.xs,
      ys: referencePlaneGrid.ys,
      values: referencePlaneGrid.z,
      heightExag,
      invertZ,
      flipX: displayFlipX,
      flipY: displayFlipY,
      zCenter: built?.bbox?.cz,
    });
  }, [referencePlaneGrid, heightExag, invertZ, displayFlipX, displayFlipY, built?.bbox?.cz]);

  const hasColors = Boolean(effectiveResidualGrid && residualStats);

  const surfaceMaterial = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        flatShading: true,
      }),
    []
  );
  const surfaceMaterialTexture = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        side: THREE.DoubleSide,
        flatShading: true,
      }),
    []
  );
  const useTextureMaterial = useDiscreteCells && built?.cellQuads;
  const meshMaterial = useTextureMaterial ? surfaceMaterialTexture : surfaceMaterial;

  useEffect(() => {
    if (!surfaceMaterialTexture) return;
    if (useTextureMaterial && deviationTexture) {
      surfaceMaterialTexture.map = deviationTexture;
      surfaceMaterialTexture.vertexColors = false;
    } else {
      surfaceMaterialTexture.map = deviationTexture || null;
      if (!deviationTexture) surfaceMaterialTexture.color.setHex(0xe8eaed);
    }
    surfaceMaterialTexture.needsUpdate = true;
  }, [surfaceMaterialTexture, useTextureMaterial, deviationTexture]);

  const criticalMarkers = useMemo(() => {
    if (
      !built?.geom ||
      !effectiveResidualGrid ||
      !criticalCells?.length ||
      !values ||
      (toleranceMode !== "gradient-markers" && toleranceMode !== "threshold")
    ) {
      return [];
    }
    const positions = built.geom.getAttribute("position");
    const coneOffset = 10;
    const cz = built.bbox?.cz ?? 0;
    const getCellCenter = (ii, jj) => {
      if (built.cellQuads) {
        const cell = jj * built.nx + ii;
        const base = cell * 4;
        let x = 0, y = 0, z = 0;
        for (let k = 0; k < 4; k++) {
          x += positions.getX(base + k);
          y += positions.getY(base + k);
          z += positions.getZ(base + k);
        }
        return [x / 4, y / 4, z / 4];
      }
      const idx = jj * built.nx + ii;
      return [positions.getX(idx), positions.getY(idx), positions.getZ(idx)];
    };

    return criticalCells.map(({ i, j, residual }) => {
      const [px, py, vertexZ] = getCellCenter(i, j);
      const rawZ = Number(values[j]?.[i]);
      let zForCone = Number.isFinite(rawZ) ? (rawZ - cz) * heightExag : vertexZ;
      if (invertZ) zForCone = -zForCone;
      let baseZ = zForCone;
      const planeZ = referencePlaneGrid?.z?.[j]?.[i];
      if (Number.isFinite(planeZ) && Number.isFinite(cz)) {
        let planeSceneZ = (planeZ - cz) * heightExag;
        if (invertZ) planeSceneZ = -planeSceneZ;
        baseZ = Math.max(zForCone, planeSceneZ);
      }
      return {
        key: i + "-" + j,
        position: [px, py, baseZ + coneOffset],
        rotation: [-Math.PI / 2, 0, 0],
        color: residual >= 0 ? palette.pos : palette.neg,
      };
    });
  }, [
    built,
    values,
    effectiveResidualGrid,
    criticalCells,
    toleranceMode,
    palette.neg,
    palette.pos,
    referencePlaneGrid,
    heightExag,
    invertZ,
  ]);

  const cam = useMemo(() => {
    const m = built ? Math.max(built.dims.width, built.dims.height) : 1000;
    const dist = m * 1.4 + 400;
    return {
      position: [0, -dist, dist * 0.7],
      fov: 45,
      near: 0.1,
      far: 200000,
      up: [0, 0, 1],
    };
  }, [built]);

  const controlsRef = useRef();
  const wireGeom = useMemo(() => {
    if (!built?.geom) return null;
    return new THREE.EdgesGeometry(built.geom, 0);
  }, [built?.geom, wireframeVersion]);
  const supportWireGeom = useMemo(() => {
    if (!supportPlaneBuilt?.geom) return null;
    return new THREE.WireframeGeometry(supportPlaneBuilt.geom);
  }, [supportPlaneBuilt?.geom]);
  const referenceWireGeom = useMemo(() => {
    if (!referencePlaneBuilt?.geom) return null;
    return new THREE.WireframeGeometry(referencePlaneBuilt.geom);
  }, [referencePlaneBuilt?.geom]);

  useEffect(() => {
    return () => {
      if (wireGeom) wireGeom.dispose();
    };
  }, [wireGeom]);

  useEffect(() => {
    return () => {
      if (supportWireGeom) supportWireGeom.dispose();
    };
  }, [supportWireGeom]);
  useEffect(() => {
    return () => {
      if (referenceWireGeom) referenceWireGeom.dispose();
    };
  }, [referenceWireGeom]);
  useEffect(() => {
    if (!built || !controlsRef.current) return;

    const m = Math.max(built.dims.width, built.dims.height);
    const dist = m * 1.2 + 300;

    const ctrl = controlsRef.current;
    const camObj = ctrl.object;

    if (viewMode === "topYaw") {
      camObj.up.set(0, 1, 0);
      camObj.position.set(0, 0.001, dist);
      ctrl.target.set(0, 0, 0);
      ctrl.update();
    } else if (viewMode === "sideX") {
      camObj.up.set(0, 0, 1);
      camObj.position.set(dist, 0, 0.001);
      ctrl.target.set(0, 0, 0);
      ctrl.update();
    } else if (viewMode === "sideY") {
      camObj.up.set(0, 0, 1);
      camObj.position.set(0, -dist, 0.001);
      ctrl.target.set(0, 0, 0);
      ctrl.update();
    } else {
      camObj.up.set(0, 0, 1);
      camObj.position.set(0, -dist, dist * 0.7);
      ctrl.target.set(0, 0, 0);
      ctrl.update();
    }
  }, [built, viewMode]);

  const controlLimits = useMemo(() => {
    if (viewMode === "topYaw")
      return { minPolarAngle: 0.001, maxPolarAngle: 0.001 };
    return { minPolarAngle: 0, maxPolarAngle: Math.PI };
  }, [viewMode]);

  const triRef = useRef(new THREE.Triangle());
  const baryRef = useRef(new THREE.Vector3());
  const v0Ref = useRef(new THREE.Vector3());
  const v1Ref = useRef(new THREE.Vector3());
  const v2Ref = useRef(new THREE.Vector3());
  const lastHoverTimeRef = useRef(0);
  const lastHoverRef = useRef(null);
  const meshRef = useRef(null);
  const HOVER_THROTTLE_MS = 120;

  useEffect(() => {
    const ctrl = controlsRef.current;
    if (!ctrl) return;
    const onStart = () => {
      onHover?.(null);
      if (meshRef.current) {
        meshRef.current._saveRaycast = meshRef.current.raycast;
        meshRef.current.raycast = () => {};
      }
    };
    const onEnd = () => {
      if (meshRef.current?._saveRaycast) {
        meshRef.current.raycast = meshRef.current._saveRaycast;
        delete meshRef.current._saveRaycast;
      }
    };
    ctrl.addEventListener("start", onStart);
    ctrl.addEventListener("end", onEnd);
    return () => {
      ctrl.removeEventListener("start", onStart);
      ctrl.removeEventListener("end", onEnd);
      onEnd();
    };
  }, [built]);

  const onMove = (e) => {
    if (!built) return;
    e.stopPropagation();

    const now = performance.now();
    if (now - lastHoverTimeRef.current < HOVER_THROTTLE_MS) return;
    lastHoverTimeRef.current = now;

    const lx = e.point.x;
    const ly = e.point.y;

    const xShown = built.bbox.cx + (displayFlipX ? -lx : lx);
    const yShown = built.bbox.cy + (displayFlipY ? -ly : ly);

    let value = null;
    let realZ = null;
    let idealZ = null;

    if (e.face && built.pIndexToIJ) {
      const ia = e.face.a;
      const ib = e.face.b;
      const ic = e.face.c;

      const ijA = [built.pIndexToIJ[ia * 2], built.pIndexToIJ[ia * 2 + 1]];
      const ijB = [built.pIndexToIJ[ib * 2], built.pIndexToIJ[ib * 2 + 1]];
      const ijC = [built.pIndexToIJ[ic * 2], built.pIndexToIJ[ic * 2 + 1]];

      const posAttr = e.object.geometry.attributes.position;
      const v0 = v0Ref.current.set(posAttr.getX(ia), posAttr.getY(ia), posAttr.getZ(ia));
      const v1 = v1Ref.current.set(posAttr.getX(ib), posAttr.getY(ib), posAttr.getZ(ib));
      const v2 = v2Ref.current.set(posAttr.getX(ic), posAttr.getY(ic), posAttr.getZ(ic));

      const tri = triRef.current;
      tri.set(v0, v1, v2);

      const bary = baryRef.current;
      tri.getBarycoord(e.point, bary);

      if (effectiveResidualGrid) {
        const ra = effectiveResidualGrid[ijA[1]][ijA[0]];
        const rb = effectiveResidualGrid[ijB[1]][ijB[0]];
        const rc = effectiveResidualGrid[ijC[1]][ijC[0]];
        if ([ra, rb, rc].every(Number.isFinite)) {
          value = ra * bary.x + rb * bary.y + rc * bary.z;
        }
      }

      const zra = grid?.z?.[ijA[1]]?.[ijA[0]];
      const zrb = grid?.z?.[ijB[1]]?.[ijB[0]];
      const zrc = grid?.z?.[ijC[1]]?.[ijC[0]];
      if ([zra, zrb, zrc].every(Number.isFinite)) {
        realZ = zra * bary.x + zrb * bary.y + zrc * bary.z;
      }

      const zpa = refGrid?.[ijA[1]]?.[ijA[0]];
      const zpb = refGrid?.[ijB[1]]?.[ijB[0]];
      const zpc = refGrid?.[ijC[1]]?.[ijC[0]];
      if ([zpa, zpb, zpc].every(Number.isFinite)) {
        idealZ = zpa * bary.x + zpb * bary.y + zpc * bary.z;
      }
    }

    const data = {
      title,
      screenX: e.nativeEvent.clientX,
      screenY: e.nativeEvent.clientY,
      x: xShown,
      y: yShown,
      value,
      realZ,
      idealZ,
    };
    const prev = lastHoverRef.current;
    const xChanged = prev == null || Math.abs(prev.x - xShown) > 1;
    const yChanged = prev == null || Math.abs(prev.y - yShown) > 1;
    const valueChanged =
      prev == null ||
      prev.value !== value &&
      (!Number.isFinite(prev.value) || !Number.isFinite(value) || Math.abs(prev.value - value) > 0.01);
    if (xChanged || yChanged || valueChanged) {
      lastHoverRef.current = data;
      onHover?.(data);
    }
  };
  const onOut = (e) => {
    e.stopPropagation();
    lastHoverRef.current = null;
    onHover?.(null);
  };

  useEffect(() => {
    if (!built?.geom) return;
    const geom = built.geom;
    const posAttr = geom.getAttribute("position");
    const colorAttr = geom.getAttribute("color");
    diagnostic.log("renderer", "mesh attributes", {
      positionCount: posAttr?.count,
      colorExists: !!colorAttr,
      colorCount: colorAttr?.count,
    });
  }, [built?.geom]);

  return (
    <div className="panel">
      <div className="panelTitle">{title}</div>

      <div className="canvasWrap" style={{ height: 360 }}>
        <Canvas camera={cam}>
          <color attach="background" args={["#f3f5f8"]} />
          <ambientLight intensity={0.6} />
          <directionalLight position={[1000, 1000, 1000]} intensity={0.8} />

          <Grid
            rotation={[Math.PI / 2, 0, 0]}
            position={[0, 0, 0]}
            args={[
              Math.max(built?.dims.width ?? 1000, built?.dims.height ?? 1000) * 1.4,
              20,
            ]}
            cellSize={50}
            cellThickness={0.6}
            sectionSize={200}
            sectionThickness={1.1}
            fadeDistance={200000}
            fadeStrength={1}
          />

          {built && (
            <>
              <mesh
                ref={meshRef}
                geometry={built.geom}
                material={meshMaterial}
                onPointerMove={onMove}
                onPointerOut={onOut}
              />

              {wireGeom && (
                <lineSegments geometry={wireGeom}>
                  <lineBasicMaterial
                    color="#0f172a"
                    transparent
                    opacity={0.18}
                  />
                </lineSegments>
              )}

              {supportPlaneBuilt && (
                <mesh geometry={supportPlaneBuilt.geom}>
                  <meshStandardMaterial
                    color="#f59e0b"
                    side={THREE.DoubleSide}
                    transparent
                    opacity={0.24}
                    depthWrite={false}
                  />
                </mesh>
              )}

              {supportWireGeom && (
                <lineSegments geometry={supportWireGeom}>
                  <lineBasicMaterial
                    color="#b45309"
                    transparent
                    opacity={0.8}
                  />
                </lineSegments>
              )}

              {referencePlaneBuilt && (
                <mesh geometry={referencePlaneBuilt.geom}>
                  <meshStandardMaterial
                    color="#10b981"
                    side={THREE.DoubleSide}
                    transparent
                    opacity={0.2}
                    depthWrite={false}
                  />
                </mesh>
              )}

              {referenceWireGeom && (
                <lineSegments geometry={referenceWireGeom}>
                  <lineBasicMaterial
                    color="#047857"
                    transparent
                    opacity={0.72}
                  />
                </lineSegments>
              )}

              {criticalMarkers.map((marker) => (
                <mesh
                  key={marker.key}
                  position={marker.position}
                  rotation={marker.rotation}
                >
                  <coneGeometry args={[6, 18, 10]} />
                  <meshStandardMaterial color={marker.color} />
                </mesh>
              ))}
            </>
          )}

          <OrbitControls
            ref={controlsRef}
            makeDefault
            target={[0, 0, 0]}
            enablePan={true}
            panSpeed={panSpeed}
            screenSpacePanning={false}
            enableDamping={false}
            minPolarAngle={controlLimits.minPolarAngle}
            maxPolarAngle={controlLimits.maxPolarAngle}
            mouseButtons={{
              LEFT: MOUSE.ROTATE,
              MIDDLE: MOUSE.DOLLY,
              RIGHT: MOUSE.PAN,
            }}
          />
        </Canvas>

        {showLegend && <Legend palette={palette} label={legendLabel} />}
      </div>

      {residualStats && (
        <div className="smallInfo">
          auto-range: ±{(residualStats.maxAbsAuto ?? 0).toFixed(3)} мм
          {` • min=${(residualStats.min ?? 0).toFixed(3)} мм • max=${(residualStats.max ?? 0).toFixed(3)} мм`}
        </div>
      )}
    </div>
  );
}
