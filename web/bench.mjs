import { createTiny } from "./tiny.mjs";
import { createGpu } from "./gpu.mjs";
import { cpuTuner } from "./cpu-tuner.mjs";
import { normalize } from "./normalize.mjs";
import { hasDetail } from "./decision.mjs";
import { stats, agree, order, rounds } from "./measure.mjs";

async function load(file, json = false) {
  const response = await fetch(file);
  if (!response.ok) throw Error("Ressource indisponible");
  return json ? response.json() : response.arrayBuffer();
}
const now = () => performance.now();
function timeout(promise, limit, disposeLate = false) {
  let expired = false;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      expired = true;
      reject(Error("Délai WebGPU dépassé"));
    }, limit);
    promise.then(
      (value) => {
        clearTimeout(timer);
        if (expired && disposeLate) value.dispose();
        else resolve(value);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      },
    );
  });
}
async function benchmark(pixels) {
  const input = normalize(pixels);
  const [c, direct, adaptive, labels] = await Promise.all([
    load("c.wasm"),
    load("direct.wasm"),
    load("adaptive.wasm"),
    load("labels.json", true),
  ]);
  const runners = [];
  let reference,
    device,
    reason = "",
    tile = 2;
  const validate = (x) => {
    if (!agree(reference, x)) throw Error("Prédictions différentes");
  };
  const progress = (label, extra = {}) => postMessage({ label, ...extra });
  progress("Échauffement du CPU");
  for (const [id, bytes] of [
    ["c", c],
    ["direct", direct],
    ["adaptive", adaptive],
  ]) {
    const t = now();
    const raw = await createTiny(bytes);
    const run = id === "adaptive" ? cpuTuner(raw) : raw;
    const prediction = run(input),
      first = now() - t;
    reference ??= prediction;
    validate(prediction);
    for (let i = 1; i < 20; i++) validate(run(input));
    runners.push({ id, first, run, times: [], entry: run.selected?.() });
  }
  const top = reference.scores.indexOf(Math.max(...reference.scores));
  const dish =
    reference.margin >= 0 && hasDetail(pixels) ? labels[top] : "Je ne sais pas";
  progress("Préparation du GPU", { dish });
  const gpuRun = () => timeout(device(input, tile), 1600);
  function retire(error) {
    reason =
      error.message === "Prédictions différentes"
        ? "Résultat GPU différent"
        : "WebGPU indisponible";
    device?.dispose();
    device = null;
    progress("Comparaison des CPU", { fallback: reason });
  }
  try {
    const t = now();
    device = await timeout(createGpu(adaptive, { adaptive: true }), 4500, true);
    const prediction = await gpuRun(),
      first = now() - t;
    validate(prediction);
    let fastest = Infinity,
      chosen = 2;
    for (const variant of device.tiles) {
      tile = variant;
      validate(await gpuRun());
      const samples = [];
      for (let i = 0; i < 5; i++) {
        const start = now(),
          result = await gpuRun();
        samples.push(now() - start);
        validate(result);
      }
      const median = samples.sort((a, b) => a - b)[2];
      if (median < fastest) {
        fastest = median;
        chosen = tile;
      }
    }
    tile = chosen;
    runners.push({ id: "gpu", first, run: gpuRun, times: [], entry: chosen });
  } catch (e) {
    retire(e);
  }
  try {
    for (let round = 0; round < rounds; round++) {
      for (const row of order(runners, round)) {
        try {
          const start = now();
          const prediction =
            row.id === "gpu" ? await row.run() : row.run(input);
          row.times.push(now() - start);
          validate(prediction);
        } catch (e) {
          if (row.id !== "gpu") throw e;
          runners.splice(runners.indexOf(row), 1);
          retire(e);
        }
      }
      progress("Mesure " + (round + 1) + " / " + rounds, { round: round + 1 });
    }
    const rows = runners.map(({ id, first, entry, times }) => ({
      id,
      first,
      entry,
      ...stats(times),
    }));
    postMessage({ rows, reason, dish });
  } finally {
    device?.dispose();
  }
}
onmessage = ({ data }) =>
  benchmark(data).catch((e) => postMessage({ failure: e.message }));
