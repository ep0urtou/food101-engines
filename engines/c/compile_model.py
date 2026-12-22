"""Generate a standalone WASM module for Food-101 TinyNet-C, from its local INT8 ONNX."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx.numpy_helper import to_array

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1] / "model"


def align(n, step=8):
    return ((n + step - 1) // step) * step


def linker():
    if path := shutil.which("wasm-ld"):
        return path
    sysroot = subprocess.check_output(
        ["rustc", "--print", "sysroot"], text=True
    ).strip()
    return str(next(Path(sysroot).glob("lib/rustlib/*/bin/gcc-ld/wasm-ld")))


@dataclass(frozen=True)
class Layer:
    packed: int  # Byte offsets inside the packed payload
    bias: int
    offset: int  # Float offset after unpacking
    rows: int
    cols: int
    pitch: int
    kind: int


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple[int | str | Layer, ...]


def render_c(call):
    def arg(x):
        if isinstance(x, Layer):
            return f"weights+{x.offset},(const float *)(payload+{x.bias})"
        return str(x)

    return call.name + "(" + ",".join(map(arg, call.args)) + ");"


class Plan:
    def __init__(self, path):
        model = onnx.load(path, load_external_data=False)
        onnx.checker.check_model(model)
        self.model = model
        self.arrays = {v.name: to_array(v) for v in model.graph.initializer}
        self.convs = {
            n.input[1].removesuffix(".weight"): n
            for n in model.graph.node
            if n.op_type == "Conv"
        }
        self.payload = bytearray()
        self.init, self.ops = [], []
        self.space = {
            "BASE": 0,
            "EXPANDED": 112 * 112 * 27,
            "DEPTH": 0,
            "PADDED": 0,
            "CHANNELS": 0,
        }
        self.used, self.count, self.macs = set(), 0, 0

    def append(self, data):
        pos = len(self.payload)
        self.payload.extend(data.tobytes())
        self.payload.extend(bytes(align(len(self.payload), 4) - len(self.payload)))
        return pos

    def layer(self, name, kind, pixels=1, stride=1, kernel=1, inputs=None):
        """Kind 0 packs 8 output channels, 1 depthwise, 2 row-major dense."""
        w = self.arrays[name + ".weight.i8"]
        rows = w.shape[0]
        if name != "classifier":
            spec = {
                a.name: onnx.helper.get_attribute_value(a)
                for a in self.convs[name].attribute
            }
            assert spec["strides"] == [stride] * 2 and spec["pads"] == [kernel // 2] * 4
            assert spec["group"] == (rows if kind == 1 else 1)
            assert spec["dilations"] == [1, 1] and w.shape[2:] == (kernel, kernel)
        if inputs is not None:
            assert w.shape[1] == inputs
        assert w.dtype == np.int8 and name not in self.used
        self.used.add(name)
        cols = w.size // rows
        src = self.append(w)
        scale = self.arrays[name + ".weight.scale"].reshape(-1)
        bias = self.arrays[name + ".bias"].reshape(-1)
        assert (
            scale.size == bias.size == rows
            and np.isfinite(scale).all()
            and np.isfinite(bias).all()
        )
        self.append(scale.astype("<f4"))
        b = self.append(np.pad(bias, (0, align(rows) - rows)).astype("<f4"))
        pitch = (
            align(rows) if kind == 1 else (cols if name == "conv_stem" else align(cols))
        )
        offset = self.count
        self.init.append(Call("unpack", (src, offset, rows, cols, pitch, kind)))
        self.count += pitch * (cols if kind == 1 else align(rows))
        self.macs += pixels * w.size
        return rows, Layer(src, b, offset, rows, cols, pitch, kind)

    def reserve(self, name, amount):
        self.space[name] = max(self.space[name], amount)

    def build(self):
        def op(name, *args):
            self.ops.append(Call(name, args))

        size = 112
        channels, stem = self.layer("conv_stem", 0, size**2, 2, 3, 3)
        src, dst = "a", "b"
        self.reserve("BASE", (size**2 + 3) * align(channels))
        op("patches")
        op("pointwise", "expanded", "a", 12544, 27, align(channels), stem)
        op("silu", "a", 12544 * align(channels))
        for stage, blocks in enumerate([1, 2, 2, 3, 3, 3, 1]):
            for i in range(blocks):
                prefix = f"blocks.{stage}.{i}."
                stride = 2 if not i and stage in (1, 2, 3, 5) else 1
                kernel = 5 if stage in (2, 4, 5) else 3
                work, width = src, channels
                if stage:
                    width, pw = self.layer(
                        prefix + "conv_pw", 0, size**2, inputs=channels
                    )
                    work = "expanded"
                    self.reserve("EXPANDED", (size**2 + 3) * align(width))
                    op(
                        "pointwise",
                        src,
                        "expanded",
                        size**2,
                        align(channels),
                        align(width),
                        pw,
                    )
                    op("silu", "expanded", size**2 * align(width))
                wide = align(width)
                self.reserve("PADDED", (size + kernel - 1) ** 2 * wide)
                pixels = (size // stride) ** 2
                self.reserve("DEPTH", (pixels + 3) * wide)
                dw, depth = self.layer(prefix + "conv_dw", 1, pixels, stride, kernel, 1)
                assert dw == width
                op("spatial", work, size, wide, kernel, stride, depth)
                op("silu", "depth", pixels * wide)
                size //= stride
                narrow, reduce = self.layer(prefix + "se.conv_reduce", 2, inputs=width)
                se, expand = self.layer(prefix + "se.conv_expand", 2, inputs=narrow)
                assert se == width
                self.reserve("CHANNELS", max(wide, align(narrow)))
                op("excite", pixels, wide, align(narrow), reduce, expand)
                out, proj = self.layer(
                    prefix + ("conv_pwl" if stage else "conv_pw"),
                    0,
                    pixels,
                    inputs=width,
                )
                self.reserve("BASE", (pixels + 3) * align(out))
                op("pointwise", "depth", dst, pixels, wide, align(out), proj)
                if i:
                    assert out == channels
                    op("residual", dst, src, pixels * align(out))
                channels, src, dst = out, dst, src
        out, head = self.layer("conv_head", 0, size**2, inputs=channels)
        n, fc = self.layer("classifier", 2, inputs=out)
        assert out == 288 and n == 101 and size == 7
        assert len(self.used) == 77 and len(self.convs) == 76
        self.reserve("CHANNELS", out)
        self.reserve("EXPANDED", (size**2 + 3) * out)
        op("pointwise", src, "expanded", 49, align(channels), 288, head)
        op("silu", "expanded", 49 * 288)
        op("pool", "expanded", 49, 288)
        op("dense", "pooled", "scores", 288, 104, fc)
        gate = np.concatenate(
            [self.arrays[k].ravel() for k in ("gate_w", "gate_b", "gate_floor")]
        )
        assert gate.size == 296 and np.isfinite(gate).all()
        self.gate = self.append(gate.astype("<f4"))

    def compile(self, out):
        self.build()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            defs = "".join(f"#define {k} {v}\n" for k, v in self.space.items())
            defs += f"#define NWEIGHTS {self.count}\n"
            defs += (
                "static const unsigned char payload[] __attribute__((aligned(16)))={\n"
            )
            defs += ",\n".join(
                ",".join(map(str, self.payload[i : i + 128]))
                for i in range(0, len(self.payload), 128)
            )
            (folder / "plan.h").write_text(defs + "};\n")
            exports = f'EXPORT("filter") const unsigned char *filter(void){{return payload+{self.gate};}}\n'
            for name, calls in (("init", self.init), ("run", self.ops)):
                exports += (
                    f'EXPORT("{name}") void {name}(void){{\n'
                    + "\n".join(map(render_c, calls))
                    + "\n}\n"
                )
            (folder / "network.h").write_text(exports)
            subprocess.run(
                [
                    "clang",
                    "--target=wasm32",
                    "-O3",
                    "-msimd128",
                    "-mbulk-memory",
                    "-fno-strict-aliasing",
                    "-ffp-contract=off",
                    "-nostdlib",
                    "-Werror",
                    "-I",
                    tmp,
                    "-c",
                    HERE / "kernels.c",
                    "-o",
                    folder / "net.o",
                ],
                check=True,
            )
            subprocess.run(
                [
                    linker(),
                    "--no-entry",
                    "--strip-all",
                    "--export-memory",
                    folder / "net.o",
                    "-o",
                    out,
                ],
                check=True,
            )
        return {
            "bytes": out.stat().st_size,
            "packed_bytes": len(self.payload),
            "macs": self.macs,
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--candidate", type=Path, help="Local ONNX from the same TinyNet-C export path"
    )
    args = parser.parse_args()
    model = args.candidate or RELEASE / "ultra.onnx"
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if (
        not args.candidate
        and digest != "3e311cd1c76c10b1319d4d9d29aa7997abf784090dd560f604376753cc5249ee"
    ):
        raise ValueError("The reference weights differ from the audited release")
    args.out.mkdir(exist_ok=True, parents=True)
    info = Plan(model).compile(args.out / "tiny.wasm")
    info["source_sha256"] = digest
    (args.out / "build.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
