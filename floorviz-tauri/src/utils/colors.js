function hexToRgb01(hex) {
  const h = hex.replace('#', '').trim();
  const full =
    h.length === 3
      ? h
          .split('')
          .map((ch) => ch + ch)
          .join('')
      : h;
  const n = parseInt(full, 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return [r / 255, g / 255, b / 255];
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function lerp3(c1, c2, t) {
  return [lerp(c1[0], c2[0], t), lerp(c1[1], c2[1], t), lerp(c1[2], c2[2], t)];
}

function divergingColor(v, negRGB, zeroRGB, posRGB) {
  const x = Math.max(-1, Math.min(1, v));
  if (x >= 0) return lerp3(zeroRGB, posRGB, x);
  return lerp3(zeroRGB, negRGB, -x);
}

export { hexToRgb01, divergingColor };
