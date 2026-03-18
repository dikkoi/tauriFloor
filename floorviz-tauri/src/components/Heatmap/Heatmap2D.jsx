/**
 * Module: 2D continuous heatmap (sectors).
 */
import React, { useRef, useState, useEffect, useMemo } from "react";
import { getResidualDisplayColor } from "@/rendering";
import { hexToRgb01 } from "@/utils/colors.js";
import { drawCriticalMarker } from "./heatmapUtils.js";

export function Heatmap2D({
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
}) {
  const canvasRef = useRef(null);
  const [canvasVersion, setCanvasVersion] = useState(0);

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
    let min = Infinity,
      max = -Infinity;
    for (let j = 0; j < grid.ys.length; j++)
      for (let i = 0; i < grid.xs.length; i++) {
        const r = residualGrid[j][i];
        if (!Number.isFinite(r)) continue;
        if (r < min) min = r;
        if (r > max) max = r;
      }
    let maxAbsAuto = Math.max(Math.abs(min), Math.abs(max));
    if (!Number.isFinite(maxAbsAuto) || maxAbsAuto === 0) maxAbsAuto = 1;
    return { min, max, maxAbsAuto };
  }, [grid, residualGrid]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !grid || !residualGrid || !stats) return;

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
    ctx.fillStyle = "#f3f5f8";
    ctx.fillRect(0, 0, w, h);

    const xs = grid.xs,
      ys = grid.ys;
    const nx = xs.length,
      ny = ys.length;

    const minX = xs[0],
      maxX = xs[nx - 1];
    const minY = ys[0],
      maxY = ys[ny - 1];

    const padL = 56,
      padR = 16,
      padT = 16,
      padB = 46;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const xToPx = (x) => {
      const t = (x - minX) / (maxX - minX);
      const tt = flipX ? 1 - t : t;
      return padL + tt * plotW;
    };
    const yToPy = (y) => {
      const t = (y - minY) / (maxY - minY);
      const tt = flipY ? 1 - t : t;
      return padT + tt * plotH;
    };

    const negRGB = hexToRgb01(palette.neg);
    const zeroRGB = hexToRgb01(palette.zero);
    const posRGB = hexToRgb01(palette.pos);

    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const r00 = residualGrid[j][i];
        const r10 = residualGrid[j][i + 1];
        const r01 = residualGrid[j + 1][i];
        const r11 = residualGrid[j + 1][i + 1];
        const vals = [r00, r10, r01, r11].filter(Number.isFinite);
        if (vals.length < 3) continue;

        const rAvg = vals.reduce((a, b) => a + b, 0) / vals.length;
        const c = getResidualDisplayColor({
          value: rAvg,
          colorScaleAbs,
          negRGB,
          zeroRGB,
          posRGB,
          toleranceMode,
          criticalThreshold,
          showOnlyCritical,
        });

        ctx.fillStyle = `rgb(${Math.round(c[0] * 255)},${Math.round(
          c[1] * 255
        )},${Math.round(c[2] * 255)})`;

        const x0 = xToPx(xs[i]);
        const x1 = xToPx(xs[i + 1]);
        const y0 = yToPy(ys[j]);
        const y1 = yToPy(ys[j + 1]);

        ctx.fillRect(
          Math.min(x0, x1),
          Math.min(y0, y1),
          Math.abs(x1 - x0),
          Math.abs(y1 - y0)
        );
      }
    }

    const span = Math.max(maxX - minX, maxY - minY);
    const candidates = [20, 50, 100, 200, 500, 1000];
    const step = candidates.find((s) => span / s <= 8) ?? 200;

    ctx.strokeStyle = "rgba(15,23,42,0.18)";
    ctx.lineWidth = 1;

    for (let x = Math.ceil(minX / step) * step; x <= maxX; x += step) {
      const px = xToPx(x);
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
    }
    for (let y = Math.ceil(minY / step) * step; y <= maxY; y += step) {
      const py = yToPy(y);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();
    }

    ctx.fillStyle = "rgba(0,0,0,0.55)";
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const r = residualGrid[j][i];
        if (!Number.isFinite(r)) continue;
        const isCritical = Math.abs(r) >= criticalThreshold;
        if (showOnlyCritical && !isCritical) continue;
        const px = xToPx(xs[i]);
        const py = yToPy(ys[j]);
        ctx.beginPath();
        ctx.arc(px, py, isCritical ? 2.8 : 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (toleranceMode === "gradient-markers" || toleranceMode === "threshold") {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const r = residualGrid[j][i];
          if (!Number.isFinite(r) || Math.abs(r) < criticalThreshold) continue;
          const px = xToPx(xs[i]);
          const py = yToPy(ys[j]);
          drawCriticalMarker(
            ctx,
            px,
            py - 9,
            r >= 0 ? "up" : "down",
            r >= 0 ? palette.pos : palette.neg
          );
        }
      }
    }

    ctx.strokeStyle = "rgba(15,23,42,0.28)";
    ctx.strokeRect(padL, padT, plotW, plotH);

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
    palette,
    stats,
    colorScaleAbs,
    flipX,
    flipY,
    canvasVersion,
    toleranceMode,
    criticalThreshold,
    showOnlyCritical,
  ]);

  const findClosestIndex = (arr, value) => {
    if (value <= arr[0]) return 0;
    if (value >= arr[arr.length - 1]) return arr.length - 1;
    let lo = 0;
    let hi = arr.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const mv = arr[mid];
      if (mv === value) return mid;
      if (mv < value) lo = mid + 1;
      else hi = mid - 1;
    }
    return Math.abs(arr[lo] - value) < Math.abs(arr[hi] - value) ? lo : hi;
  };

  const handleMove = (e) => {
    if (!grid || !residualGrid || !stats) return;

    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    const w = rect.width,
      h = rect.height;

    const xs = grid.xs,
      ys = grid.ys;
    const minX = xs[0],
      maxX = xs[xs.length - 1];
    const minY = ys[0],
      maxY = ys[ys.length - 1];

    const padL = 56,
      padR = 16,
      padT = 16,
      padB = 46;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    if (mx < padL || mx > padL + plotW || my < padT || my > padT + plotH) {
      onHover?.(null);
      return;
    }

    const tx = (mx - padL) / plotW;
    const ty = (my - padT) / plotH;

    const txx = flipX ? 1 - tx : tx;
    const tyy = flipY ? 1 - ty : ty;

    const x = minX + txx * (maxX - minX);
    const y = minY + tyy * (maxY - minY);

    const i0 = findClosestIndex(xs, x);
    const j0 = findClosestIndex(ys, y);
    let best = null;
    let bestD2 = Infinity;
    for (let j = Math.max(0, j0 - 2); j <= Math.min(ys.length - 1, j0 + 2); j++) {
      for (let i = Math.max(0, i0 - 2); i <= Math.min(xs.length - 1, i0 + 2); i++) {
        const localR = residualGrid[j][i];
        if (!Number.isFinite(localR)) continue;
        const dx = xs[i] - x;
        const dy = ys[j] - y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = { i, j, r: localR };
        }
      }
    }

    if (!best) {
      for (let j = 0; j < ys.length; j++) {
        for (let i = 0; i < xs.length; i++) {
          const r = residualGrid[j][i];
          if (!Number.isFinite(r)) continue;
          const dx = xs[i] - x;
          const dy = ys[j] - y;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestD2) {
            bestD2 = d2;
            best = { i, j, r };
          }
        }
      }
    }

    if (!best) return onHover?.(null);

    onHover?.({
      title,
      screenX: e.clientX,
      screenY: e.clientY,
      x: xs[best.i],
      y: ys[best.j],
      realZ: realGrid?.z?.[best.j]?.[best.i] ?? null,
      idealZ: refGrid?.[best.j]?.[best.i] ?? null,
      value: best.r,
    });
  };

  return (
    <div className="panel">
      <div className="panelTitle">{title}</div>
      <div className="canvasWrap" style={{ height: 440, position: "relative" }}>
        <canvas
          ref={canvasRef}
          onMouseMove={handleMove}
          onMouseLeave={() => onHover?.(null)}
          style={{ width: "100%", height: "100%", display: "block" }}
        />
      </div>
      {stats && (
        <div className="smallInfo">
          auto-range: ±{stats.maxAbsAuto.toFixed(3)} мм
          {` • min=${stats.min.toFixed(3)} мм • max=${stats.max.toFixed(3)} мм`}
        </div>
      )}
    </div>
  );
}
