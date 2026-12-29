"""Compile the Food-101 INT8 TinyNet-C ONNX family straight to WebAssembly SIMD."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx

from engines.c.compile_model import RELEASE, Plan, align
from engines.direct import wasm_kernels as kernels
from engines.direct.layer_profile import LayerProfile
from engines.direct.wasm_binary import I32, Module


def graph_signature(model):
    # This backend lowers one known network topology. Only depthwise group
    # counts vary across the channel-pruned exports; Plan verifies actual widths.
    h = hashlib.sha256()
    for node in model.graph.node:
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        if node.op_type == "Conv":
            for attr in copy.attribute:
                if attr.name == "group" and attr.i > 1:
                    attr.i = -1
        h.update(copy.SerializeToString(deterministic=True))
    return h.hexdigest()


def validate(plan):
    if not __debug__:
        raise RuntimeError(
            "Enable Python assertions for the shared Plan dimension checks"
        )
    model = plan.model
    graph = model.graph
    if (
        graph_signature(model)
        != "de8ab666df1219d9dcd7fb59a7000b1b41369a137449753b505fef629c70ddb8"
    ):
        raise ValueError(
            "Unsupported topology: expected the Food-101 TinyNet-C INT8 export"
        )
    if [(op.domain, op.version) for op in model.opset_import] != [("", 17)]:
        raise ValueError("Expected standard ONNX opset 17")
    io = [
        (
            v.name,
            v.type.tensor_type.elem_type,
            [d.dim_value for d in v.type.tensor_type.shape.dim],
        )
        for v in [*graph.input, *graph.output]
    ]
    if io != [
        ("image", 1, [1, 3, 224, 224]),
        ("scores", 1, [1, 101]),
        ("acceptance", 1, [1, 1]),
    ]:
        raise ValueError("Unexpected model interface")
    controls = {"gate_k": 5, "gate_i0": 0, "gate_i1": 1, "gate_i4": 4, "gate_axes": 1}
    for key, value in controls.items():
        a = plan.arrays[key]
        if a.dtype != np.int64 or a.tolist() != [value]:
            raise ValueError("Unsupported gate constant: " + key)
    for key, shape in [("gate_w", (294, 1)), ("gate_b", (1,)), ("gate_floor", (1,))]:
        a = plan.arrays[key]
        if a.shape != shape or a.dtype != np.float32:
            raise ValueError("Invalid gate readout")
    for key, a in plan.arrays.items():
        if key.endswith(".weight.i8"):
            prefix = key.removesuffix(".weight.i8")
            scales, bias = (
                plan.arrays[prefix + ".weight.scale"],
                plan.arrays[prefix + ".bias"],
            )
            rank = 2 if prefix == "classifier" else 4
            if (
                a.ndim != rank
                or min(a.shape) < 1
                or scales.shape != (a.shape[0],) + (1,) * (rank - 1)
                or bias.shape != (a.shape[0],)
                or scales.dtype != np.float32
                or bias.dtype != np.float32
            ):
                raise ValueError("Invalid weights: " + key)
    try:
        plan.build()
    except (AssertionError, KeyError) as error:
        raise ValueError("Inconsistent TinyNet-C dimensions or weights") from error


def allocate(plan):
    # Addresses, unlike C symbols, are fixed before any instructions are emitted.
    # All buffers are private to the instance. Active data starts at address zero.
    s = plan.space
    end = len(plan.payload)
    buf = {"filter": plan.gate}
    for key, count in [
        ("weights", plan.count),
        ("input", 3 * 224**2),
        ("scores", 104),
        ("a", s["BASE"]),
        ("b", s["BASE"]),
        ("expanded", max(s["EXPANDED"], 112**2 * 27 + 1)),
        ("depth", s["DEPTH"]),
        ("padded", max(s["PADDED"], 225**2 * 3 + 1)),
        ("pooled", s["CHANNELS"]),
        ("hidden", s["CHANNELS"]),
        ("gate", s["CHANNELS"]),
    ]:
        buf[key] = align(end, 64)
        end = (
            buf[key] + align(count, 16) * 4
        )  # Full 16-value SiLU tiles including padding
    if end > 128 * 1024**2:
        raise ValueError("Model exceeds the address budget of the local engine")
    return buf, align(end, 65536) // 65536


def generate(
    plan,
    unroll=1,
    *,
    adaptive=False,
    experiment=None,
    fast_math=False,
    layers=None,
    _guest=False,
):
    if fast_math and not adaptive:
        raise ValueError("Optional relaxed SIMD requires --adaptive")
    if experiment and (adaptive or experiment not in ("int8", "silu5", "fma", "fast")):
        raise ValueError("Experiments must stay separate from the adaptive binary")
    if adaptive and unroll != 1:
        raise ValueError("Adaptive mode sets its own tiles")
    if unroll not in (1, 2, 4, 8):
        raise ValueError("Unsupported input tile")
    if layers is not None and (unroll != 1 or adaptive or experiment or _guest):
        raise ValueError("Profiling requires the default direct SIMD configuration")
    m = Module()
    buf, pages = allocate(plan)
    for name in ("input", "scores", "pooled", "filter"):
        m.function(name, result=[I32], export=True)(buf[name])
    for kind in (0, 1, 2):
        kernels.unpack(m, kind)
    for gated in (False, True):
        kernels.activation(
            m, gated, short=experiment in ("silu5", "fast") and not gated
        )
        kernels.combine(m, gated)
    kernels.patches(m, buf)
    kernels.pointwise(m, 3)  # 27 columns in the RGB stem
    tiles = (1, 2, 4) if adaptive else (unroll,)
    for tile in tiles:
        kernels.pointwise(m, tile, relaxed=experiment in ("fma", "fast"))
    for k in (3, 5):
        kernels.spatial(m, buf, k, compact=not (adaptive or _guest))
        if adaptive:
            kernels.spatial(m, buf, k, pair=True)
    if experiment == "int8":
        from engines.direct.math_probes import int8_head

        if plan.ops[-4].name != "pointwise" or plan.ops[-4].args[2:5] != (49, 176, 288):
            raise ValueError("INT8 probe requires the original TinyNet-C head")
        int8_head(m, buf["padded"])
    kernels.pool(m, buf)
    kernels.dense(m)
    init = m.function("init", export=True)
    for op in plan.init:
        src, index, rows, cols, pitch, kind = op.args
        init(
            src,
            buf["weights"] + index * 4,
            rows,
            cols,
            pitch,
            src + align(rows * cols, 4),
            m.call("unpack" + str(kind)),
        )

    profile = LayerProfile(plan, buf, layers) if layers is not None else None
    for i, tile in enumerate(tiles):
        emit_graph(m, plan, buf, tile, "run" if not i else f"run{tile}", profile)
    # The optional module imports the exact instance's memory. Its instructions
    # are opaque to browsers without Relaxed SIMD. No second weights or heap.
    companion = generate(plan, experiment="fast", _guest=True)[0] if fast_math else b""
    return m.encode(
        pages, plan.payload, companion=companion, import_memory=_guest
    ), pages


def emit_graph(m, plan, buf, unroll, entry, profile=None):
    def params(layer):
        return buf["weights"] + layer.offset * 4, layer.bias

    run = m.function(entry, export=True)
    calls = []

    def call(name, *args):
        if profile is None:
            run(*args, m.call(name))
        else:
            calls.append((name, args))

    for op in plan.ops:
        args = op.args
        if op.name == "pointwise":
            src, dst, pixels, inputs, outputs, weights = args
            if "int8_head" in m.functions and op is plan.ops[-4]:
                if (weights.rows, weights.cols) != (288, 176):
                    raise ValueError("The INT8 probe requires contiguous rows")
                call(
                    "int8_head",
                    buf[src],
                    buf[dst],
                    weights.packed,
                    weights.bias - 288 * 4,
                    weights.bias,
                )
                continue
            tile = 3 if inputs == 27 else unroll
            if inputs % tile or outputs % 8:
                raise ValueError("Pointwise tile does not divide channels")
            call(
                "point" + str(tile),
                buf[src],
                buf[dst],
                (pixels + 3) // 4,
                inputs * 4,
                outputs * 4,
                params(weights),
            )
        elif op.name == "spatial":
            src, side, channels, k, stride, weights = args
            name = "depth" + str(k)
            if (
                unroll != 1
                and (side // stride) % 2 == 0
                and name + "pair" in m.functions
            ):
                name += "pair"
            call(name, buf[src], side, channels * 4, stride, params(weights))
        elif op.name == "excite":
            pixels, channels, reduced, down, up = args
            call("pool", buf["depth"], pixels, channels * 4)
            call("dense", buf["pooled"], buf["hidden"], channels, reduced, params(down))
            call("silu", buf["hidden"], align(reduced, 16))
            call("dense", buf["hidden"], buf["gate"], reduced, channels, params(up))
            call("sigmoid", buf["gate"], channels)
            call("scale", buf["depth"], buf["gate"], pixels, channels)
        elif op.name == "pool":
            src, pixels, channels = args
            call("pool", buf[src], pixels, channels * 4)
        elif op.name == "dense":
            src, dst, inputs, outputs, weights = args
            call("dense", buf[src], buf[dst], inputs, outputs, params(weights))
        elif op.name == "residual":
            dst, src, count = args
            call("residual", buf[dst], buf[src], 1, count)
        elif op.name == "silu":
            src, count = args
            call("silu", buf[src], align(count, 16))
        elif op.name == "patches":
            call("patches")
        else:
            raise ValueError("Unsupported operation: " + op.name)

        if profile is not None:
            profile.emit(m, run, op, calls)
            calls.clear()


def compile_direct(
    source,
    out,
    unroll=1,
    *,
    adaptive=False,
    experiment=None,
    fast_math=False,
    profile=False,
):
    if out.resolve().is_relative_to(RELEASE.resolve()):
        raise ValueError("Choose a local build directory outside the release")
    plan = Plan(source)
    validate(plan)
    layers = [] if profile else None
    data, pages = generate(
        plan,
        unroll,
        adaptive=adaptive,
        experiment=experiment,
        fast_math=fast_math,
        layers=layers,
    )
    info = {
        "backend": "direct-simd",
        "input_tile": 1 if adaptive else unroll,
        "tiles": [1, 2, 4] if adaptive else [unroll],
        "bytes": len(data),
        "memory_pages": pages,
        "packed_bytes": len(plan.payload),
        "macs": plan.macs,
        "sha256": hashlib.sha256(data).hexdigest(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    if fast_math:
        info["fast_math"] = True
    if experiment:
        info["experiment"] = experiment
    out.mkdir(exist_ok=True, parents=True)
    if profile:
        info["layers"] = len(layers)
        (out / "profile.wasm").write_bytes(data)
        (out / "layers.json").write_text(
            json.dumps(layers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        (out / "tiny.wasm").write_bytes(data)
        (out / "build.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=RELEASE / "ultra.onnx")
    parser.add_argument("--unroll", type=int, choices=[1, 2, 4, 8], default=1)
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Share one weight block across CPU variants",
    )
    parser.add_argument("--experiment", choices=["int8", "silu5", "fma", "fast"])
    parser.add_argument(
        "--fast-math", action="store_true", help="Embed optional relaxed SIMD guest"
    )
    parser.add_argument(
        "--profile", action="store_true", help="Export individual inference layers"
    )
    args = parser.parse_args()
    print(
        compile_direct(
            args.candidate,
            args.out,
            args.unroll,
            adaptive=args.adaptive,
            experiment=args.experiment,
            fast_math=args.fast_math,
            profile=args.profile,
        )
    )
