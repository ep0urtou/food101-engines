export const rounds = 20;
export const names = {
  c: "C compilé en WASM",
  direct: "WASM direct",
  adaptive: "WASM adaptatif",
  gpu: "WebGPU",
};
export function stats(times) {
  if (
    times.length !== rounds ||
    times.some((n) => !Number.isFinite(n) || n <= 0)
  )
    throw Error("Chrono indisponible");
  const values = times.slice().sort((a, b) => a - b);
  return { median: (values[9] + values[10]) / 2, p90: values[17] };
}
export function agree(a, b) {
  const best = (x) => x.scores.indexOf(Math.max(...x.scores));
  return (
    a.scores.length === 101 &&
    b.scores.length === 101 &&
    a.scores.every((v, i) => Math.abs(v - b.scores[i]) < 0.003) &&
    best(a) === best(b) &&
    Math.abs(a.margin - b.margin) < 0.003 &&
    a.margin >= 0 === b.margin >= 0
  );
}
export function duel(rows) {
  const cpu = rows.find((x) => x.id === "adaptive"),
    rival = rows.find((x) => x.id === "gpu") ?? rows.find((x) => x.id === "c");
  const ratio =
    Math.max(cpu.median, rival.median) / Math.min(cpu.median, rival.median);
  return {
    cpu,
    rival,
    ratio,
    win: ratio < 1.05 ? null : cpu.median < rival.median ? cpu.id : rival.id,
  };
}
export function order(list, round) {
  const i = round % list.length;
  return [...list.slice(i), ...list.slice(0, i)];
}

// Use the same hundredths as the French display. Equal times share a place
// (1, 1, 3), while the two-runner duel has its own 5% rule.
export const formatTime = new Intl.NumberFormat("fr-FR", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
}).format;

export function standings(rows) {
  let rank = 0,
    previous;
  return [...rows]
    .sort((a, b) => a.median - b.median)
    .map((row, i) => {
      const time = formatTime(row.median);
      if (time !== previous) rank = i + 1;
      previous = time;
      return { ...row, rank };
    });
}
