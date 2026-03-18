/**
 * Canvas and tooltip helpers for 2D heatmap. No React.
 */

import { getResidualDisplayColor } from "@/rendering/residualColors.js";

export { getResidualDisplayColor };

export function drawCriticalMarker(ctx, x, y, direction, color) {
  ctx.save();
  ctx.translate(x, y);
  ctx.fillStyle = color;
  ctx.strokeStyle = "rgba(15,23,42,0.8)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (direction === "up") {
    ctx.moveTo(0, -7);
    ctx.lineTo(5, 3);
    ctx.lineTo(-5, 3);
  } else {
    ctx.moveTo(0, 7);
    ctx.lineTo(5, -3);
    ctx.lineTo(-5, -3);
  }
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

export function getTooltipStyle(hover) {
  const gap = 14;
  const margin = 10;
  if (typeof window === "undefined") {
    return { left: (hover?.screenX ?? 0) + gap, top: (hover?.screenY ?? 0) + gap };
  }

  const width = 250;
  const height = 110;
  let left = (hover?.screenX ?? 0) + gap;
  let top = (hover?.screenY ?? 0) + gap;

  if (left + width > window.innerWidth - margin) {
    left = Math.max(margin, (hover?.screenX ?? 0) - width - gap);
  }
  if (top + height > window.innerHeight - margin) {
    top = Math.max(margin, (hover?.screenY ?? 0) - height - gap);
  }

  return { left, top };
}

export function formatHeatmapPair(realZ, idealZ, digits = 2) {
  const realText = Number.isFinite(realZ) ? realZ.toFixed(digits) : "...";
  const idealText = Number.isFinite(idealZ) ? idealZ.toFixed(digits) : "...";
  return `${realText} → ${idealText}`;
}

export function collectHeatmapNeighbors(grid, realGrid, refGrid, residualGrid, i, j) {
  const specs = [
    { di: 0, dj: -1 },
    { di: 1, dj: 0 },
    { di: 0, dj: 1 },
    { di: -1, dj: 0 },
  ];

  const result = [];
  for (const spec of specs) {
    const ni = i + spec.di;
    const nj = j + spec.dj;
    if (
      ni < 0 ||
      nj < 0 ||
      ni >= (grid?.xs?.length ?? 0) ||
      nj >= (grid?.ys?.length ?? 0) ||
      !Number.isFinite(residualGrid?.[nj]?.[ni])
    ) {
      continue;
    }
    result.push({
      di: spec.di,
      dj: spec.dj,
      i: ni,
      j: nj,
      x: grid.xs[ni],
      y: grid.ys[nj],
      realZ: realGrid?.z?.[nj]?.[ni] ?? null,
      idealZ: refGrid?.[nj]?.[ni] ?? null,
      value: residualGrid[nj][ni],
    });
  }
  return result;
}

export function drawHeatmapCellLabel(ctx, text, x, y, active = false, compact = false) {
  ctx.save();
  ctx.font = active
    ? "600 12px system-ui, -apple-system, Segoe UI, Roboto, Arial"
    : compact
      ? "700 16px system-ui, -apple-system, Segoe UI, Roboto, Arial"
      : "500 10px system-ui, -apple-system, Segoe UI, Roboto, Arial";
  const paddingX = active ? 6 : compact ? 5 : 4;
  const paddingY = active ? 4 : compact ? 4 : 3;
  const width = ctx.measureText(text).width + paddingX * 2;
  const height = active ? 22 : compact ? 26 : 18;
  const left = x - width / 2;
  const top = y - height / 2;

  ctx.fillStyle = active ? "rgba(255,255,255,0.94)" : "rgba(255,255,255,0.78)";
  ctx.strokeStyle = active ? "rgba(37,99,235,0.88)" : "rgba(15,23,42,0.18)";
  ctx.lineWidth = active ? 1.5 : 1;
  ctx.fillRect(left, top, width, height);
  ctx.strokeRect(left, top, width, height);

  ctx.fillStyle = "rgba(15,23,42,0.94)";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
  ctx.restore();
}
