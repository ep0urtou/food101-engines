import { normalize } from "./normalize.mjs";
import { acceptance, createTiny } from "./tiny.mjs";
import { agree } from "./measure.mjs";
import { activation } from "./profile-data.mjs";

async function load(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error(path);
  return path.endsWith(".json") ? response.json() : response.arrayBuffer();
}
async function profile(pixels) {
  const input = normalize(pixels);
  const [layers, module, baseline] = await Promise.all([
    load("layers.json"),
    load("profile.wasm"),
    load("direct.wasm"),
  ]);
  const reference = (await createTiny(baseline))(input);
  const {
    instance: { exports: api },
  } = await WebAssembly.instantiate(module);
  api.init();
  const view = (name, size) =>
    new Float32Array(api.memory.buffer, api[name](), size);
  view("input", input.length).set(input);
  const scores = view("scores", 101),
    pooled = view("pooled", 288),
    filter = view("filter", 296);
  const check = () => {
    if (
      !agree(reference, { scores, margin: acceptance(scores, pooled, filter) })
    )
      throw Error("Divergence");
  };
  const ops = layers.map((_, i) => api["layer" + i]);
  const times = new Float64Array(ops.length);
  const rounds = 40;
  for (let n = 0; n < 10; n++) for (const op of ops) op();
  check();
  // No snapshots, memory reads, messages or allocations between timestamps.
  const stamps = new Float64Array(ops.length + 1);
  for (let n = 0; n < rounds; n++) {
    stamps[0] = performance.now();
    for (let i = 0; i < ops.length; i++) {
      ops[i]();
      stamps[i + 1] = performance.now();
    }
    for (let i = 0; i < times.length; i++)
      times[i] += stamps[i + 1] - stamps[i];
    check();
    if (n % 5 === 4) postMessage({ progress: (n + 1) / rounds });
  }
  if (!times.some((t) => t > 0)) throw Error("Horloge indisponible");
  const rows = layers.map(({ map, ...info }, i) => {
    ops[i]();
    return {
      ...info,
      ms: times[i] / rounds,
      image: map ? activation(api.memory.buffer, map) : null,
    };
  });
  check();
  postMessage({ rows, rounds });
}
onmessage = ({ data }) =>
  profile(data).catch(() => postMessage({ failure: true }));
