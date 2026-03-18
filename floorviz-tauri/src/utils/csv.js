import Papa from 'papaparse';

function parseNumber(v) {
  if (v === null || v === undefined) return null;
  const s = String(v).trim().replace(',', '.');
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function parseGridFromCsv(text) {
  const res = Papa.parse(text, { header: true, skipEmptyLines: true });
  const errors = res.errors ?? [];
  const nonCritical = new Set([
    'TooFewFields',
    'TooManyFields',
    'UndetectableDelimiter',
  ]);
  const criticalErrors = errors.filter((e) => !nonCritical.has(e?.code));
  if (criticalErrors.length) {
    throw new Error(criticalErrors.map((e) => e.message).join('; '));
  }

  const headers = res.meta.fields ?? [];
  if (headers.length < 2)
    throw new Error('CSV: нужно минимум 2 колонки (Y + хотя бы один X).');

  const yKey = headers[0];
  const xKeys = headers.slice(1);

  const xCols = xKeys
    .map((key) => ({ key, x: parseNumber(key) }))
    .filter((p) => p.x !== null);

  const xs = xCols.map((p) => p.x);
  if (xs.length < 2) throw new Error('CSV: заголовки X должны быть числами.');

  const rows = res.data;
  const validRows = rows
    .map((row) => ({ row, y: parseNumber(row[yKey]) }))
    .filter((item) => item.y !== null);
  const ys = validRows.map((item) => item.y);
  if (ys.length < 2)
    throw new Error('CSV: первая колонка (Y) должна быть числами.');

  const z = validRows.map(({ row }) =>
    xCols.map(({ key }) => {
      const v = parseNumber(row[key]);
      return v === null ? NaN : v;
    })
  );

  for (let i = 1; i < xs.length; i++)
    if (xs[i] <= xs[i - 1])
      throw new Error('X должны быть строго по возрастанию (без дублей).');
  for (let i = 1; i < ys.length; i++)
    if (ys[i] <= ys[i - 1])
      throw new Error('Y должны быть строго по возрастанию (без дублей).');

  return { xs, ys, z };
}

export { parseGridFromCsv };

