/** The classifier and the abstention readout share the same quantized feature map. */
export function acceptance(scores, pooled, weights) {
  const ordered = scores.slice().sort().reverse();
  const best = ordered[0];
  let sum = 0,
    logSum = 0,
    mean = 0,
    variance = 0;
  for (const score of scores) {
    const delta = score - best;
    const exp = Math.exp(delta);
    sum += exp;
    logSum += exp * delta;
    mean += score;
  }
  mean /= scores.length;
  for (const score of scores) variance += (score - mean) ** 2;
  const summary = [
    1 / sum,
    best,
    best - ordered[1],
    Math.log(sum) - logSum / sum,
    Math.sqrt(variance / scores.length),
    best - ordered[4],
  ];
  let rating = weights[294];
  for (let i = 0; i < summary.length; i++) rating += summary[i] * weights[i];
  for (let i = 0; i < pooled.length; i++) rating += pooled[i] * weights[i + 6];
  return Math.min(rating, summary[0] - weights[295]);
}

export async function createTiny(bytes) {
  const { module, instance } = await WebAssembly.instantiate(bytes);
  const api = instance.exports;
  api.init();
  const kernels = { run: api.run, run2: api.run2, run4: api.run4 };
  const [guest] = WebAssembly.Module.customSections(module, "tiny.fast");
  if (guest && WebAssembly.validate(guest)) {
    try {
      const fast = await WebAssembly.instantiate(guest, {
        env: { memory: api.memory },
      });
      kernels.fast = fast.instance.exports.run;
    } catch {
      /* A guest linking failure must not disable the exact kernels. */
    }
  }
  const view = (name, count) =>
    new Float32Array(api.memory.buffer, api[name](), count);
  const input = view("input", 3 * 224 * 224),
    scores = view("scores", 101);
  const pooled = view("pooled", 288),
    weights = view("filter", 296);
  function predict(frame, entry = "run") {
    if (!(frame instanceof Float32Array) || frame.length !== input.length) {
      throw new RangeError("Expected 3×224×224 normalized float32 pixels");
    }
    if (!predict.entries.includes(entry)) throw RangeError("Invalid kernel");
    input.set(frame);
    kernels[entry]();
    return {
      scores: scores.slice(),
      margin: acceptance(scores, pooled, weights),
    };
  }
  predict.entries = Object.keys(kernels).filter(
    (name) => typeof kernels[name] === "function",
  );
  return predict;
}
