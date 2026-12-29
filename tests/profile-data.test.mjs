import test from "node:test";
import assert from "node:assert/strict";
import { activation, groupStages, color } from "../web/profile-data.mjs";
test("snapshot uses absolute activations, excludes padding, respects byte offset and owns its copy", () => {
  const data = Float32Array.from([
    42, 0, 0, 50, 1, -1, 50, -2, 2, 50, 1, 0, 50,
  ]);
  const map = { offset: 4, side: 2, channels: 2, stride: 3 };
  const image = activation(data.buffer, map);
  data.fill(0);
  assert.deepEqual([...image.pixels], [0, 128, 255, 64]);
  assert.deepEqual([...activation(data.buffer, map).pixels], [0, 0, 0, 0]);
  assert.deepEqual(color(255), [255, 250, 214]);
});
test("stage durations include all operations and preview uses last spatial output", () => {
  const stages = groupStages([
    { ms: 0, stage: "A", image: 1 },
    { ms: 2, stage: "A", image: 2 },
    { ms: 0.5, stage: "A" },
    { ms: 1, stage: "B" },
  ]);
  assert.deepEqual(
    stages.map((s) => s.ms),
    [2.5, 1],
  );
  assert.equal(stages[0].preview, 2);
  assert.equal(stages[1].layers[0].index, 3);
  assert.throws(() => groupStages([{ ms: NaN, stage: "A" }]));
});
