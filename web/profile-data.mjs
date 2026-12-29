// One snapshot per output map, before the next operation reuses its buffer.
export function activation(memory, { offset, side, channels, stride }) {
  const values = new Float32Array(memory, offset, side * side * stride);
  const energy = new Float32Array(side * side);
  for (let p = 0; p < energy.length; p++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += Math.abs(values[p * stride + c]);
    energy[p] = sum / channels;
  }
  const sorted = energy.slice().sort();
  const low = sorted[0],
    span = sorted[sorted.length - 1] - low;
  return {
    side,
    pixels: Uint8Array.from(energy, (value) =>
      span ? Math.round(((value - low) * 255) / span) : 0,
    ),
  };
}

// A common palette for the browser and the exported illustration.
export function color(value) {
  const stops = [
    [7, 10, 25],
    [27, 63, 114],
    [76, 185, 217],
    [255, 208, 103],
    [255, 250, 214],
  ];
  const scaled = (value / 255) * 4,
    i = Math.min(3, Math.floor(scaled));
  return stops[i].map((v, c) =>
    Math.round(v + (stops[i + 1][c] - v) * (scaled - i)),
  );
}

export function groupStages(rows) {
  const groups = [];
  for (const [index, row] of rows.entries()) {
    if (!Number.isFinite(row.ms) || row.ms < 0) throw Error("Durée invalide");
    if (groups.at(-1)?.name !== row.stage)
      groups.push({ name: row.stage, ms: 0, layers: [] });
    const group = groups.at(-1);
    group.ms += row.ms;
    group.layers.push({ ...row, index });
    if (row.image) group.preview = row.image;
  }
  return groups;
}
