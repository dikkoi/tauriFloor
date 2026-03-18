/**
 * Module: 2D discrete heatmap (per-cell).
 */
import React, { useRef, useState, useEffect, useMemo } from "react";
import { getResidualDisplayColor } from "@/rendering";
import { hexToRgb01 } from "@/utils/colors.js";
import { buildCenteredEdges, locateCenteredIndex } from "@/math";
import {
  drawCriticalMarker,
  formatHeatmapPair,
  collectHeatmapNeighbors,
  drawHeatmapCellLabel,
} from "./heatmapUtils.js";

export function Heatmap2DDiscrete({
  title,
  grid,
  realGrid,
  refGrid,
  residualGrid,
  palette,
  colorScaleAbs,
  flipX,
  flipY,
  onHover,
  toleranceMode,
  criticalThreshold,
  showOnlyCritical,
  profileOverlay,
}) {
  const canvasRef = useRef(null);
  const [canvasVersion, setCanvasVersion] = useState(0);
  const [hoveredCell, setHoveredCell] = useState(null);

  useEffect(() => {
    if (!canvasRef.current) return undefined;
    const resizeObserver = new ResizeObserver(() => {
      setCanvasVersion((v) => v + 1);
    });
    resizeObserver.observe(canvasRef.current);
    return () => resizeObserver.disconnect();
  }, []);

  const stats = useMemo(() => {
    if (!grid || !residualGrid) return null;
    let min = Infinity;
    let max = -Infinity;
    for (let j = 0; j < grid.ys.length; j++) {
      for (let i = 0; i < grid.xs.length; i++) {
        const r = residualGrid[j][i];
        if (!Number.isFinite(r)) continue;
        if (r < min) min = r;
        if (r > max) max = r;
      }
    }
    let maxAbsAuto = Math.max(Math.abs(min), Math.abs(max));
    if (!Number.isFinite(maxAbsAuto) || maxAbsAuto === 0) maxAbsAuto = 1;
    return { min, max, maxAbsAuto };
  }, [grid, residualGrid]);

  const xEdges = useMemo(() => buildCenteredEdges(grid?.xs ?? []), [grid]);
  const yEdges = useMemo(() => buildCenteredEdges(grid?.ys ?? []), [grid]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !grid || !residualGrid || !stats || xEdges.length < 2 || yEdges.length < 2)
      return;

    const ctx = canvas.getContext("2d");
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));

    if (
      canvas.width !== Math.round(w * dpr) ||
      canvas.height !== Math.round(h * dpr)
    ) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#edf2f7";
    ctx.fillRect(0, 0, w, h);

    const xs = grid.xs;
    const ys = grid.ys;
    const minX = xEdges[0];
    const maxX = xEdges[xEdges.length - 1];
    const minY = yEdges[0];
    const maxY = yEdges[yEdges.length - 1];

    const padL = 56;
    const padR = 16;
    const padT = 16;
    const padB = 46;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const xSpan = Math.max(1e-9, maxX - minX);
    const ySpan = Math.max(1e-9, maxY - minY);
    const xToPx = (x) => {
      const t = (x - minX) / xSpan;
      const tt = flipX ? 1 - t : t;
      return padL + tt * plotW;
    };
    const yToPy = (y) => {
      const t = (y - minY) / ySpan;
      const tt = flipY ? 1 - t : t;
      return padT + tt * plotH;
    };

    const negRGB = hexToRgb01(palette.neg);
    const zeroRGB = hexToRgb01(palette.zero);
    const posRGB = hexToRgb01(palette.pos);

    for (let j = 0; j < ys.length; j++) {
      for (let i = 0; i < xs.length; i++) {
        const left = Math.min(xToPx(xEdges[i]), xToPx(xEdges[i + 1]));
        const right = Math.max(xToPx(xEdges[i]), xToPx(xEdges[i + 1]));
        const top = Math.min(yToPy(yEdges[j]), yToPy(yEdges[j + 1]));
        const bottom = Math.max(yToPy(yEdges[j]), yToPy(yEdges[j + 1]));
        const cellW = right - left;
        const cellH = bottom - top;
        const r = residualGrid[j][i];

        if (Number.isFinite(r)) {
          const c = getResidualDisplayColor({
            value: r,
            colorScaleAbs,
            negRGB,
            zeroRGB,
            posRGB,
            toleranceMode,
            criticalThreshold,
            showOnlyCritical,
          });
          ctx.fillStyle = `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(
            c[2] * 255
          )})`;
        } else {
          ctx.fillStyle = "rgba(226,232,240,0.72)";
        }

        ctx.fillRect(left, top, cellW, cellH);
        ctx.strokeStyle = "rgba(255,255,255,0.72)";
        ctx.lineWidth = 1;
        ctx.strokeRect(left + 0.5, top + 0.5, Math.max(0, cellW - 1), Math.max(0, cellH - 1));
      }
    }

    ctx.strokeStyle = "rgba(15,23,42,0.2)";
    ctx.lineWidth = 1;
    for (let i = 0; i < xEdges.length; i++) {
      const px = xToPx(xEdges[i]);
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
    }
    for (let j = 0; j < yEdges.length; j++) {
      const py = yToPy(yEdges[j]);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();
    }

    ctx.fillStyle = "rgba(15,23,42,0.78)";
    for (let j = 0; j < ys.length; j++) {
      for (let i = 0; i < xs.length; i++) {
        const r = residualGrid[j][i];
        if (!Number.isFinite(r)) continue;
        const isCritical = Math.abs(r) >= criticalThreshold;
        if (showOnlyCritical && !isCritical) continue;
        const px = xToPx(xs[i]);
        const py = yToPy(ys[j]);
        ctx.beginPath();
        ctx.arc(px, py, isCritical ? 3.1 : 2.4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (toleranceMode === "gradient-markers" || toleranceMode === "threshold") {
      for (let j = 0; j < ys.length; j++) {
        for (let i = 0; i < xs.length; i++) {
          const r = residualGrid[j][i];
          if (!Number.isFinite(r) || Math.abs(r) < criticalThreshold) continue;
          drawCriticalMarker(
            ctx,
            xToPx(xs[i]),
            yToPy(ys[j]) - 10,
            r >= 0 ? "up" : "down",
            r >= 0 ? palette.pos : palette.neg
          );
        }
      }
    }

    if (profileOverlay?.axis && Number.isFinite(profileOverlay.coord)) {
      ctx.save();
      ctx.fillStyle = "rgba(16,185,129,0.12)";
      ctx.strokeStyle = "rgba(16,185,129,0.95)";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([8, 5]);

      if (profileOverlay.axis === "x") {
        const edgeIdx = yEdges.findIndex((edge) => edge >= profileOverlay.coord);
        const j = Math.max(0, Math.min(yEdges.length - 2, edgeIdx - 1));
        const top = Math.min(yToPy(yEdges[j]), yToPy(yEdges[j + 1]));
        const bottom = Math.max(yToPy(yEdges[j]), yToPy(yEdges[j + 1]));
        const left = xToPx(
          Number.isFinite(profileOverlay.start) ? profileOverlay.start : xEdges[0]
        );
        const right = xToPx(
          Number.isFinite(profileOverlay.end) ? profileOverlay.end : xEdges[xEdges.length - 1]
        );
        const rectLeft = Math.min(left, right);
        const rectRight = Math.max(left, right);
        ctx.fillRect(rectLeft, top, rectRight - rectLeft, bottom - top);
        ctx.strokeRect(
          rectLeft + 1,
          top + 1,
          Math.max(0, rectRight - rectLeft - 2),
          Math.max(0, bottom - top - 2)
        );
      } else if (profileOverlay.axis === "y") {
        const edgeIdx = xEdges.findIndex((edge) => edge >= profileOverlay.coord);
        const i = Math.max(0, Math.min(xEdges.length - 2, edgeIdx - 1));
        const left = Math.min(xToPx(xEdges[i]), xToPx(xEdges[i + 1]));
        const right = Math.max(xToPx(xEdges[i]), xToPx(xEdges[i + 1]));
        const top = yToPy(
          Number.isFinite(profileOverlay.end) ? profileOverlay.end : yEdges[yEdges.length - 1]
        );
        const bottom = yToPy(
          Number.isFinite(profileOverlay.start) ? profileOverlay.start : yEdges[0]
        );
        const rectTop = Math.min(top, bottom);
        const rectBottom = Math.max(top, bottom);
        ctx.fillRect(left, rectTop, right - left, rectBottom - rectTop);
        ctx.strokeRect(
          left + 1,
          rectTop + 1,
          Math.max(0, right - left - 2),
          Math.max(0, rectBottom - rectTop - 2)
        );
      }

      ctx.restore();
    }

    if (
      hoveredCell &&
      hoveredCell.j >= 0 &&
      hoveredCell.j < ys.length &&
      hoveredCell.i >= 0 &&
      hoveredCell.i < xs.length &&
      Number.isFinite(residualGrid[hoveredCell.j][hoveredCell.i])
    ) {
      const i = hoveredCell.i;
      const j = hoveredCell.j;
      const left = Math.min(xToPx(xEdges[i]), xToPx(xEdges[i + 1]));
      const right = Math.max(xToPx(xEdges[i]), xToPx(xEdges[i + 1]));
      const top = Math.min(yToPy(yEdges[j]), yToPy(yEdges[j + 1]));
      const bottom = Math.max(yToPy(yEdges[j]), yToPy(yEdges[j + 1]));
      const cellW = right - left;
      const cellH = bottom - top;
      const centerX = (left + right) / 2;
      const centerY = (top + bottom) / 2;

      ctx.save();
      ctx.shadowColor = "rgba(15,23,42,0.22)";
      ctx.shadowBlur = 18;
      ctx.fillStyle = "rgba(255,255,255,0.16)";
      ctx.fillRect(left + 3, top + 3, Math.max(0, cellW - 6), Math.max(0, cellH - 6));
      ctx.restore();

      ctx.strokeStyle = "rgba(15,23,42,0.88)";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(left + 1.5, top + 1.5, Math.max(0, cellW - 3), Math.max(0, cellH - 3));

      ctx.strokeStyle = "rgba(255,255,255,0.96)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(left + 2, bottom - 2);
      ctx.lineTo(left + 2, top + 2);
      ctx.lineTo(right - 2, top + 2);
      ctx.stroke();

      ctx.strokeStyle = "rgba(15,23,42,0.22)";
      ctx.beginPath();
      ctx.moveTo(right - 2, top + 2);
      ctx.lineTo(right - 2, bottom - 2);
      ctx.lineTo(left + 2, bottom - 2);
      ctx.stroke();

      if (cellW >= 88 && cellH >= 34) {
        drawHeatmapCellLabel(
          ctx,
          formatHeatmapPair(realGrid?.z?.[j]?.[i], refGrid?.[j]?.[i]),
          centerX,
          centerY,
          true
        );
      }

      const neighbors = collectHeatmapNeighbors(
        grid,
        realGrid,
        refGrid,
        residualGrid,
        i,
        j
      );
      for (const neighbor of neighbors) {
        const ni = neighbor.i;
        const nj = neighbor.j;
        const nLeft = Math.min(xToPx(xEdges[ni]), xToPx(xEdges[ni + 1]));
        const nRight = Math.max(xToPx(xEdges[ni]), xToPx(xEdges[ni + 1]));
        const nTop = Math.min(yToPy(yEdges[nj]), yToPy(yEdges[nj + 1]));
        const nBottom = Math.max(yToPy(yEdges[nj]), yToPy(yEdges[nj + 1]));
        const neighborCenterX = (nLeft + nRight) / 2;
        const neighborCenterY = (nTop + nBottom) / 2;
        const dx = neighborCenterX - centerX;
        const dy = neighborCenterY - centerY;
        let labelX = centerX;
        let labelY = centerY;

        if (Math.abs(dx) > Math.abs(dy)) {
          if (dx < 0) {
            labelX = left - 34;
          } else {
            labelX = right + 34;
          }
        } else if (dy < 0) {
          labelY = top - 18;
        } else {
          labelY = bottom + 18;
        }

        drawHeatmapCellLabel(
          ctx,
          formatHeatmapPair(neighbor.realZ, neighbor.idealZ, 1),
          labelX,
          labelY,
          false,
          true
        );
      }
    }

    ctx.strokeStyle = "rgba(15,23,42,0.3)";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    const span = Math.max(maxX - minX, maxY - minY);
    const candidates = [20, 50, 100, 200, 500, 1000];
    const step = candidates.find((s) => span / s <= 8) ?? 200;

    ctx.fillStyle = "rgba(15,23,42,0.85)";
    ctx.font = "12px system-ui, -apple-system, Segoe UI, Roboto, Arial";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let x = Math.ceil(minX / step) * step; x <= maxX; x += step) {
      ctx.fillText(String(x), xToPx(x), padT + plotH + 8);
    }

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let y = Math.ceil(minY / step) * step; y <= maxY; y += step) {
      ctx.fillText(String(y), padL - 8, yToPy(y));
    }
  }, [
    grid,
    residualGrid,
    realGrid,
    refGrid,
    palette,
    stats,
    colorScaleAbs,
    flipX,
    flipY,
    toleranceMode,
    criticalThreshold,
    showOnlyCritical,
    profileOverlay,
    canvasVersion,
    hoveredCell,
    xEdges,
    yEdges,
  ]);

  const handleMove = (e) => {
    if (!grid || !residualGrid || !stats || xEdges.length < 2 || yEdges.length < 2)
      return;

    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const w = rect.width;
    const h = rect.height;

    const minX = xEdges[0];
    const maxX = xEdges[xEdges.length - 1];
    const minY = yEdges[0];
    const maxY = yEdges[yEdges.length - 1];

    const padL = 56;
    const padR = 16;
    const padT = 16;
    const padB = 46;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    if (mx < padL || mx > padL + plotW || my < padT || my > padT + plotH) {
      setHoveredCell(null);
      onHover?.(null);
      return;
    }

    const tx = (mx - padL) / plotW;
    const ty = (my - padT) / plotH;
    const txx = flipX ? 1 - tx : tx;
    const tyy = flipY ? 1 - ty : ty;
    const x = minX + txx * (maxX - minX);
    const y = minY + tyy * (maxY - minY);

    const i = locateCenteredIndex(xEdges, x);
    const j = locateCenteredIndex(yEdges, y);
    if (i < 0 || j < 0 || !Number.isFinite(residualGrid[j]?.[i])) {
      setHoveredCell(null);
      onHover?.(null);
      return;
    }

    setHoveredCell((prev) => (prev?.i === i && prev?.j === j ? prev : { i, j }));
    onHover?.({
      title,
      screenX: e.clientX,
      screenY: e.clientY,
      x: grid.xs[i],
      y: grid.ys[j],
      realZ: realGrid?.z?.[j]?.[i] ?? null,
      idealZ: refGrid?.[j]?.[i] ?? null,
      value: residualGrid[j][i],
      neighbors: collectHeatmapNeighbors(grid, realGrid, refGrid, residualGrid, i, j),
    });
  };

  const handleLeave = () => {
    setHoveredCell(null);
    onHover?.(null);
  };

  return (
    <div className="panel">
      <div className="panelTitle">{title}</div>
      <div className="canvasWrap" style={{ height: 440, position: "relative" }}>
        <canvas
          ref={canvasRef}
          onMouseMove={handleMove}
          onMouseLeave={handleLeave}
          style={{ width: "100%", height: "100%", display: "block" }}
        />
      </div>
      {stats && (
        <div className="smallInfo">
          Клетка центрируется на точке замера. Hover показывает `real → ideal` для активной и
          соседних ячеек.
          <br />
          auto-range: ±{stats.maxAbsAuto.toFixed(3)} мм
          {` • min=${stats.min.toFixed(3)} мм • max=${stats.max.toFixed(3)} мм`}
        </div>
      )}
    </div>
  );
}
