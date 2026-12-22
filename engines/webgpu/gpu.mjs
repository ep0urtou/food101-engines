import { gpuInput } from "./gpu-input.mjs";
import { acceptance } from "./tiny.mjs";
import { shader } from "./gpu-kernels.mjs";

// Locked to the packed payload produced by engines/c/compile_model.py.
// Expansion channels (0 = stem), kernel, stride, SE width, output channels, skip.
const digest =
  "9e8beb804677c77803b0e6670d66d506cabf13a50d6781f1038fe2a977509fb5";
const blocks = [
  [0, 3, 1, 6, 8],
  [45, 3, 2, 1, 16],
  [82, 3, 1, 4, 16, true],
  [86, 5, 2, 4, 24],
  [99, 5, 1, 5, 24, true],
  [123, 3, 2, 4, 40],
  [71, 3, 1, 9, 40, true],
  [67, 3, 1, 9, 40, true],
  [208, 5, 1, 10, 64],
  [126, 5, 1, 13, 64, true],
  [135, 5, 1, 13, 64, true],
  [370, 5, 2, 1, 104],
  [190, 5, 1, 16, 104, true],
  [219, 5, 1, 26, 104, true],
  [501, 3, 1, 26, 176],
];
const groups = (n) => Math.ceil(n / 4);

async function unpacker(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (
    Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("") !== digest
  )
    throw Error("Unknown GPU layout");
  const {
    instance: { exports: api },
  } = await WebAssembly.instantiate(bytes);
  const buffer = api.memory.buffer;
  let offset = api.filter() - 628164;
  function layer(rows, cols, spatial = false) {
    const quant = new Int8Array(buffer, offset, rows * cols);
    offset += groups(rows * cols) * 4;
    const scales = new Float32Array(buffer, offset, rows);
    offset += rows * 4;
    const biases = new Float32Array(buffer, offset, rows);
    offset += Math.ceil(rows / 8) * 32;
    const stride = groups(rows) * 4,
      count = spatial ? cols : groups(cols) * 4;
    const data = new Float32Array(stride * (count + 1));
    for (let o = 0; o < rows; o++) {
      for (let i = 0; i < cols; i++)
        data[i * stride + o] = quant[o * cols + i] * scales[o];
      data[count * stride + o] = biases[o];
    }
    return data;
  }
  function filter() {
    if (offset !== api.filter()) throw Error("Unexpected packed weight count");
    return new Float32Array(buffer, offset, 296).slice();
  }
  return { layer, filter };
}

function build(device, plan, tiles, camera) {
  const { STORAGE, COPY_DST, COPY_SRC, MAP_READ, UNIFORM } = GPUBufferUsage;
  const buffer = (count, usage = STORAGE) =>
    device.createBuffer({ size: count * 4, usage });
  const upload = (data, usage = STORAGE) => {
    const b = buffer(data.length, usage | COPY_DST);
    device.queue.writeBuffer(b, 0, data);
    return b;
  };
  const group = device.createBindGroupLayout({
    entries: [
      "read-only-storage",
      "read-only-storage",
      "storage",
      "read-only-storage",
      "read-only-storage",
      "uniform",
    ].map((type, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type },
    })),
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [group] });
  const pipelines = new Map(),
    steps = [];
  const dummy = buffer(4);
  function stage(
    op,
    src,
    dst,
    data,
    pixels,
    inputs,
    outputs,
    side = 0,
    stride = 1,
    kernel = 1,
    gate = dummy,
    skip = dummy,
  ) {
    const config = upload(
      new Uint32Array([pixels, inputs, outputs, side, stride, kernel]),
      UNIFORM,
    );
    const entries = [
      src,
      data ? upload(data) : dummy,
      dst,
      gate,
      skip,
      config,
    ].map((buffer, binding) => ({ binding, resource: { buffer } }));
    const bindings = device.createBindGroup({ layout: group, entries });
    const variants = new Map();
    for (const tile of tiles) {
      const span =
        pixels === 1 || ["stem", "depth", "pool"].includes(op) ? 1 : tile;
      const key = op + span;
      if (!pipelines.has(key)) {
        const module = device.createShaderModule({
          label: key,
          code: shader(op, span),
        });
        pipelines.set(
          key,
          device.createComputePipelineAsync({
            layout,
            compute: { module, entryPoint: "main" },
          }),
        );
      }
      const count =
        op === "excite"
          ? 1
          : op === "pool"
            ? outputs
            : Math.ceil((Math.ceil(pixels / span) * outputs) / 64);
      variants.set(tile, { key, count });
    }
    steps.push({ variants, bindings });
  }
  const input = buffer(3 * 224 * 224, STORAGE | COPY_DST),
    output = buffer(104, STORAGE | COPY_SRC);
  const pooled = buffer(504, STORAGE | COPY_SRC),
    gates = buffer(504);
  const expanded = buffer(112 * 112 * 48),
    depth = buffer(112 * 112 * 28);
  let src = buffer(112 * 112 * 28),
    dst = buffer(112 * 112 * 28);
  let side = 112,
    channels = 25;
  stage(
    "stem",
    input,
    src,
    plan.layer(25, 27, true),
    side * side,
    27,
    groups(25),
    224,
    2,
    3,
  );
  for (const [expand, k, stride, hidden, out, residual] of blocks) {
    const width = expand || channels,
      wide = groups(width);
    if (expand)
      stage(
        "silu",
        src,
        expanded,
        plan.layer(width, channels),
        side * side,
        groups(channels),
        wide,
      );
    const n = (side / stride) ** 2;
    stage(
      "depth",
      expand ? expanded : src,
      depth,
      plan.layer(width, k * k, true),
      n,
      k * k,
      wide,
      side,
      stride,
      k,
    );
    stage("pool", depth, pooled, null, n, wide, wide);
    stage(
      "excite",
      pooled,
      gates,
      plan.layer(hidden, width),
      1,
      wide,
      groups(hidden),
      0,
      1,
      1,
      upload(plan.layer(width, hidden)),
    );
    stage(
      residual ? "residual" : "project",
      depth,
      dst,
      plan.layer(out, width),
      n,
      wide,
      groups(out),
      0,
      1,
      1,
      gates,
      residual ? src : dummy,
    );
    [src, dst] = [dst, src];
    channels = out;
    side /= stride;
  }
  stage(
    "silu",
    src,
    expanded,
    plan.layer(288, channels),
    49,
    groups(channels),
    72,
  );
  stage("pool", expanded, pooled, null, 49, 72, 72);
  stage("linear", pooled, output, plan.layer(101, 288), 1, 72, 26);
  const weights = plan.filter();
  const count = 288 + 104;
  const read = buffer(count + (camera ? 6 : 0), MAP_READ | COPY_DST);
  let ingress;
  async function ready() {
    const prepare = async () => {
      if (camera) ingress = await gpuInput(device, input, upload);
    };
    await Promise.all([
      prepare(),
      ...Array.from(pipelines, async ([key, value]) => {
        pipelines.set(key, await value);
      }),
    ]);
  }
  function encode(tile, texture) {
    const encoder = device.createCommandEncoder();
    if (texture) ingress.encode(encoder);
    const pass = encoder.beginComputePass();
    for (const step of steps) {
      const variant = step.variants.get(tile);
      pass.setPipeline(pipelines.get(variant.key));
      pass.setBindGroup(0, step.bindings);
      pass.dispatchWorkgroups(variant.count);
    }
    pass.end();
    encoder.copyBufferToBuffer(output, 0, read, 0, 104 * 4);
    encoder.copyBufferToBuffer(pooled, 0, read, 104 * 4, 288 * 4);
    if (texture) ingress.read(encoder, read, count * 4);
    return encoder.finish();
  }
  let next;
  async function run(frame, tile) {
    const texture = !!frame.canvas;
    if (texture) ingress.copy(frame.canvas);
    else device.queue.writeBuffer(input, 0, frame);
    const cached = next?.tile === tile && next.texture === texture;
    device.queue.submit([cached ? next.commands : encode(tile, texture)]);
    const mapped = read.mapAsync(GPUMapMode.READ);
    // Each command buffer is single-use. Encode the next frame during readback.
    next = { tile, texture, commands: encode(tile, texture) };
    await mapped;
    try {
      const data = read.getMappedRange();
      const values = new Float32Array(data, 0, count);
      const scores = values.slice(0, 101);
      const margin = acceptance(scores, values.subarray(104), weights);
      if (!Number.isFinite(margin) || !scores.every(Number.isFinite))
        throw Error("Invalid GPU output");
      return texture
        ? { scores, margin, detailed: ingress.detailed(data, count * 4) }
        : { scores, margin };
    } finally {
      read.unmap();
    }
  }
  return { ready, run };
}

export async function createGpu(
  bytes,
  { tile = 2, adaptive = false, camera = false } = {},
) {
  if (![1, 2, 4].includes(tile)) throw RangeError("Invalid tile");
  // Chrome can transiently return null while the hardware process starts.
  let adapter;
  for (let i = 0; i < 2 && !adapter; i++)
    adapter = await navigator.gpu?.requestAdapter({
      powerPreference: "high-performance",
    });
  if (!adapter || adapter.info?.isFallbackAdapter || adapter.isFallbackAdapter)
    throw Error("No hardware WebGPU");
  const plan = await unpacker(bytes);
  const device = await adapter.requestDevice();
  let failed = false,
    busy = false;
  const dispose = () => {
    failed = true;
    device.destroy();
  };
  device.lost.then(() => {
    failed = true;
  });
  device.addEventListener("uncapturederror", (e) => {
    failed = true;
    console.warn(e.error.message);
  });
  try {
    device.pushErrorScope("validation");
    const tiles = adaptive ? [2, 4] : [tile];
    const graph = build(device, plan, tiles, camera);
    await graph.ready();
    const error = await device.popErrorScope();
    if (error) throw Error(error.message);
    async function predict(input, selected = tiles[0]) {
      if (failed || busy) throw Error("WebGPU unavailable");
      if (!tiles.includes(selected)) throw RangeError("Unknown kernel");
      if (input?.canvas) {
        if (
          !camera ||
          input.canvas.width !== 224 ||
          input.canvas.height !== 224
        )
          throw RangeError("Invalid camera input");
      } else if (
        !(input instanceof Float32Array) ||
        input.length !== 3 * 224 * 224
      )
        throw RangeError("Invalid input shape");
      busy = true;
      try {
        const result = await graph.run(input, selected);
        if (failed) throw Error("GPU lost");
        return result;
      } finally {
        busy = false;
      }
    }
    return Object.assign(predict, { dispose, tiles, engine: "WebGPU" });
  } catch (e) {
    dispose();
    throw e;
  }
}
