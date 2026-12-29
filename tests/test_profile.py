"""Rebuild the diagnostic module and check its WASM interface and outputs."""

import json
import subprocess
import tempfile
import unittest
from itertools import groupby
from pathlib import Path

from engines.direct.compile_direct import RELEASE, compile_direct

DIRECT = RELEASE.parent / "engines/direct"


class LayerProfileTest(unittest.TestCase):
    def test_artifacts_rebuild_with_the_same_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            info = compile_direct(RELEASE / "ultra.onnx", out, profile=True)
            for name in ("profile.wasm", "layers.json"):
                self.assertEqual(
                    (out / name).read_bytes(), (DIRECT / name).read_bytes()
                )
            weights = info["packed_bytes"]
            original = (DIRECT / "direct.wasm").read_bytes()[-weights:]
            profile = (out / "profile.wasm").read_bytes()
            self.assertEqual(profile[-weights:], original)
            self.assertEqual(profile.count(original), 1)

    def test_stage_outputs(self):
        layers = json.loads((DIRECT / "layers.json").read_text(encoding="utf-8"))
        groups = [
            (stage, list(group)[-1])
            for stage, group in groupby(layers, key=lambda layer: layer["stage"])
        ]
        self.assertEqual(
            [stage for stage, _ in groups],
            ["Entrée", *(f"Étape {i}" for i in range(1, 8)), "Classification"],
        )
        self.assertEqual(
            [
                (layer["map"]["side"], layer["map"]["channels"])
                for _, layer in groups[:-1]
            ],
            [
                (112, 25),
                (112, 8),
                (56, 16),
                (28, 24),
                (14, 40),
                (14, 64),
                (7, 104),
                (7, 176),
            ],
        )
        self.assertEqual(groups[-1][1]["shape"], "101 valeurs")
        self.assertEqual(
            sum(layer["name"].startswith("Attention") for layer in layers), 90
        )

    def test_layers_and_run_are_exact(self):
        subprocess.run(["node", "-e", COMPARE, DIRECT], check=True)

    def test_profile_requires_default_direct(self):
        with tempfile.TemporaryDirectory() as tmp:
            for options in ({"adaptive": True}, {"experiment": "silu5"}, {"unroll": 2}):
                with (
                    self.subTest(**options),
                    self.assertRaisesRegex(ValueError, "default direct SIMD"),
                ):
                    compile_direct(
                        RELEASE / "ultra.onnx", Path(tmp), profile=True, **options
                    )


COMPARE = """
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const directory = process.argv[1];
const layers = JSON.parse(readFileSync(join(directory, "layers.json"), "utf8"));
function load(file) {
  const module = new WebAssembly.Module(readFileSync(join(directory, file)));
  assert.deepEqual(WebAssembly.Module.imports(module), []);
  const { exports } = new WebAssembly.Instance(module);
  exports.init();
  return exports;
}
const original = load("direct.wasm");
const profile = load("profile.wasm");
const whole = load("profile.wasm");
const entries = layers.map((_, i) => `layer${i}`);
assert.deepEqual(Object.keys(profile), [...Object.keys(original), ...entries]);
assert.equal(profile.memory.buffer.byteLength, original.memory.buffer.byteLength);
const view = (api, name, size) => new Float32Array(api.memory.buffer, api[name](), size);
assert.deepEqual(view(profile, "filter", 296), view(original, "filter", 296));
function checkStem(frame, values, { side, channels, stride }) {
  const memory = profile.memory.buffer;
  const quantized = new Int8Array(memory, 0, channels * 27);
  const scalesAndBias = new Float32Array(memory, Math.ceil(quantized.length / 4) * 4, channels * 2);
  const pixel = (7 * side + 12) * stride;
  for (let channel = 0; channel < channels; channel++) {
    let sum = 0;
    for (let tap = 0; tap < 27; tap++) {
      const plane = Math.floor(tap / 9);
      const y = 13 + Math.floor((tap % 9) / 3);
      const x = 23 + tap % 3;
      const value = frame[(plane * 224 + y) * 224 + x];
      const weight = Math.fround(quantized[channel * 27 + tap] * scalesAndBias[channel]);
      sum = Math.fround(sum + Math.fround(weight * value));
    }
    assert.equal(values[pixel + channel], Math.fround(sum + scalesAndBias[channels + channel]));
  }
}
function checkWeighting(before, after, { channels, stride }) {
  let changed = false;
  for (let channel = 0; channel < channels; channel++) {
    const position = [0, 1, 2, 3].map(p => p * stride + channel);
    const first = position.find(p => Math.abs(before[p]) > 1e-4);
    if (first === undefined) continue;
    const scale = after[first] / before[first];
    assert.ok(scale >= 0 && scale <= 1 + 1e-7);
    changed ||= scale < 0.999;
    for (const p of position) {
      assert.ok(Math.abs(after[p] - before[p] * scale) < 1e-6);
    }
  }
  assert.ok(changed);
}
const frame = new Float32Array(150528);
for (const seed of [0, 3, 8, 0]) {
  for (let i = 0; i < frame.length; i++) {
    frame[i] = seed ? ((i * seed + Math.floor(i / 224)) % 257 - 128) / 52 : 0;
  }
  for (const api of [original, profile, whole]) view(api, "input", frame.length).set(frame);
  original.run();
  whole.run();
  let finalMap;
  let beforeWeighting;
  const projections = [];
  for (const [i, layer] of layers.entries()) {
    profile[entries[i]]();
    if (!layer.map) continue;
    const { offset, side, channels, stride } = layer.map;
    assert.equal(offset % 4, 0);
    assert.ok(channels > 0 && channels <= stride);
    assert.equal(layer.shape, `${side} × ${side} × ${channels}`);
    const values = new Float32Array(profile.memory.buffer, offset, side * side * stride);
    assert.ok(values.every(Number.isFinite));
    if (layer.stage === "Entrée" && layer.op === "pointwise") {
      checkStem(frame, values, layer.map);
    }
    if (layer.stage === "Étape 1" && layer.op === "silu") {
      beforeWeighting = values.slice(0, 4 * stride);
    }
    if (layer.stage === "Étape 1" && layer.op === "scale") {
      checkWeighting(beforeWeighting, values, layer.map);
    }
    if (layer.stage === "Étape 2" && layer.name === "Projection 1 × 1") {
      projections.push(values.slice(stride, stride + channels));
    }
    if (layer.stage === "Étape 2" && layer.op === "residual") {
      assert.deepEqual(
        values.slice(stride, stride + channels),
        projections[0].map((value, channel) => value + projections[1][channel])
      );
    }
    if (layer.stage === "Classification") {
      finalMap = { values: values.slice(), channels, stride, pixels: side * side };
    }
  }
  // Verify that the last spatial output really is the input of global pooling.
  const { values, channels, stride, pixels } = finalMap;
  const pooled = view(profile, "pooled", channels);
  for (let channel = 0; channel < channels; channel++) {
    let sum = 0;
    for (let pixel = 0; pixel < pixels; pixel++) {
      sum = Math.fround(sum + values[pixel * stride + channel]);
    }
    assert.equal(pooled[channel], Math.fround(sum / pixels));
  }
  for (const api of [profile, whole]) {
    for (const [name, size] of [["scores", 101], ["pooled", 288]]) {
      assert.deepEqual(view(api, name, size), view(original, name, size));
    }
  }
}
"""
