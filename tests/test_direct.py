"""Binary, model-contract and numerical regression tests. No compiler toolchain required."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engines.direct.compile_direct import (
    RELEASE,
    Plan,
    compile_direct,
    generate,
    validate,
)
from engines.direct.wasm_binary import integer, uleb


class DirectCompilerTest(unittest.TestCase):
    def test_leb(self):
        self.assertEqual(uleb(0), b"\x00")
        self.assertEqual(uleb(624485), bytes.fromhex("e58e26"))
        self.assertEqual(integer(-65), bytes.fromhex("41bf7f"))
        self.assertEqual(integer(64), bytes.fromhex("41c000"))
        with self.assertRaises(ValueError):
            uleb(-1)

    def test_wrong_activation(self):
        plan = Plan(RELEASE / "ultra.onnx")
        next(
            n for n in plan.model.graph.node if n.op_type == "Sigmoid"
        ).op_type = "Relu"
        with self.assertRaisesRegex(ValueError, "topology"):
            validate(plan)

    def test_wrong_shape(self):
        plan = Plan(RELEASE / "ultra.onnx")
        plan.arrays["conv_stem.bias"] = plan.arrays["conv_stem.bias"][:-1]
        with self.assertRaisesRegex(ValueError, "weights"):
            validate(plan)

    def test_wrong_gate(self):
        plan = Plan(RELEASE / "ultra.onnx")
        plan.arrays["gate_k"] = plan.arrays["gate_i1"]
        with self.assertRaisesRegex(ValueError, "gate"):
            validate(plan)

    def test_deterministic_without_c_or_linker(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (
                patch("subprocess.run", side_effect=AssertionError),
                patch("subprocess.check_output", side_effect=AssertionError),
            ):
                first = compile_direct(RELEASE / "ultra.onnx", out)
                second = compile_direct(RELEASE / "ultra.onnx", out)
            self.assertEqual(first, second)
            self.assertEqual(json.loads((out / "build.json").read_text()), first)
            size = first["packed_bytes"]
            self.assertEqual(
                (out / "tiny.wasm").read_bytes()[-size:],
                (RELEASE.parent / "engines/c/c.wasm").read_bytes()[-size:],
            )

    def test_adaptive_shares_memory_and_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            info = compile_direct(RELEASE / "ultra.onnx", out, adaptive=True)
            data = (out / "tiny.wasm").read_bytes()
            payload = (RELEASE.parent / "engines/c/c.wasm").read_bytes()[
                -info["packed_bytes"] :
            ]
            self.assertEqual(data.count(payload), 1)
            self.assertEqual(info["tiles"], [1, 2, 4])
            for entry in ("run", "run2", "run4"):
                subprocess.run(
                    [
                        "node",
                        "-e",
                        COMPARE,
                        RELEASE.parent / "engines/c/c.wasm",
                        out / "tiny.wasm",
                        str(info["memory_pages"]),
                        entry,
                    ],
                    check=True,
                )

    def test_guest_requires_no_extra_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            info = compile_direct(
                RELEASE / "ultra.onnx", out, adaptive=True, fast_math=True
            )
            data = (out / "tiny.wasm").read_bytes()
            payload = (RELEASE.parent / "engines/c/c.wasm").read_bytes()[
                -info["packed_bytes"] :
            ]
            self.assertEqual(data.count(payload), 1)
            subprocess.run(["node", "-e", GUEST, out / "tiny.wasm"], check=True)

    def test_experiments_cannot_replace_the_adaptive_build(self):
        plan = Plan(RELEASE / "ultra.onnx")
        validate(plan)
        with self.assertRaises(ValueError):
            generate(plan, adaptive=True, experiment="int8")
        with self.assertRaises(ValueError):
            generate(plan, fast_math=True)

    def test_abi_and_exact_outputs(self):
        plan = Plan(RELEASE / "ultra.onnx")
        validate(plan)
        with tempfile.TemporaryDirectory() as tmp:
            for tile in [1, 2, 4, 8]:
                binary, pages = generate(plan, tile)
                target = Path(tmp) / "tiny.wasm"
                target.write_bytes(binary)
                subprocess.run(
                    [
                        "node",
                        "-e",
                        COMPARE,
                        RELEASE.parent / "engines/c/c.wasm",
                        target,
                        str(pages),
                    ],
                    check=True,
                )


GUEST = """
const assert=require("node:assert/strict"),fs=require("node:fs");
const m=new WebAssembly.Module(fs.readFileSync(process.argv[1]));
const {exports:main}=new WebAssembly.Instance(m);
main.init();
main.run();
const sections=WebAssembly.Module.customSections(m,"tiny.fast");
assert.equal(sections.length,1);
if(WebAssembly.validate(sections[0])){
  const guest=new WebAssembly.Module(sections[0]);
  assert.deepEqual(WebAssembly.Module.imports(guest),[{module:"env",name:"memory",kind:"memory"}]);
  const {exports:aux}=new WebAssembly.Instance(guest,{env:{memory:main.memory}});
  assert.equal(aux.memory,main.memory);
  const scores=new Float32Array(main.memory.buffer,main.scores(),101);
  const ref=scores.slice();
  aux.run();
  assert.ok(scores.every((x,i)=>Math.abs(x-ref[i])<.0005));
}
"""


COMPARE = """
const assert=require("node:assert/strict"),fs=require("node:fs");
function load(path){
  const module=new WebAssembly.Module(fs.readFileSync(path));
  assert.deepEqual(WebAssembly.Module.imports(module),[]);
  const api=new WebAssembly.Instance(module).exports;
  api.init();
  return api;
}
const original=load(process.argv[1]),direct=load(process.argv[2]);
const extra=process.argv[4]?["run2","run4"]:[];
assert.deepEqual(Object.keys(direct).sort(),[...Object.keys(original),...extra].sort());
assert.equal(direct.memory.buffer.byteLength,Number(process.argv[3])*65536);
const view=(api,name,n)=>new Float32Array(api.memory.buffer,api[name](),n);
assert.deepEqual(view(original,"filter",296),view(direct,"filter",296));
const frame=new Float32Array(150528);
for(const [i,fill] of [0,1,-1,2.1,0].entries()){
  for(let j=0;j<frame.length;j++)frame[j]=i===3?(j%257-128)/52:fill;
  for(const api of [original,direct]){
    view(api,"input",frame.length).set(frame);api[api===direct&&process.argv[4]||"run"]();
  }
  for(const [name,n] of [["scores",101],["pooled",288]]){
    assert.deepEqual(view(original,name,n),view(direct,name,n));
  }
}
"""


if __name__ == "__main__":
    unittest.main()
