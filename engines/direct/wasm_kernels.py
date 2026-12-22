"""Generate SIMD kernels. Pointers and strides use bytes unless stated otherwise."""

from engines.direct.wasm_binary import (
    ADD,
    AND,
    COPY,
    FADD,
    FILL,
    FMUL,
    LT,
    MUL,
    SHL,
    SHR,
    SUB,
    VADD,
    VDIV,
    VMUL,
    VSUB,
    ZERO,
    broadcast,
    lane,
    load,
    memory,
    simd,
    splat,
    store,
)


def unpack(m, kind):
    # Decode once, preserving the existing compact row-major INT8 payload.
    f = m.function("unpack" + str(kind), "q dst rows cols pitch scale", "r n p")
    f.set("r", 0)
    with f.loop("r", "rows", LT):
        if kind == 0:  # contiguous tiles of eight output channels
            f.set("p", "dst", "r", -8, AND, "pitch", MUL, "r", 7, AND, ADD, 2, SHL, ADD)
            step = 32
        elif kind == 1:  # spatial filter taps, then channels
            f.set("p", "dst", "r", 2, SHL, ADD)
            step = ("pitch", 2, SHL)
        else:  # dense rows
            f.set("p", "dst", "r", "pitch", MUL, 2, SHL, ADD)
            step = 4
        with f.repeat("n", "cols"):
            f(
                "p",
                "q",
                memory(b"\x2c", 0),
                b"\xb2",
                "scale",
                memory(b"\x2a", 2),
                FMUL,
                memory(b"\x38", 2),
            )
            f.advance("q", 1)
            f.advance("p", step)
        f.advance("scale", 4)
        f.advance("r", 1)


def activation(m, gated, short=False):
    # All channel counts are padded to eight. Interleave independent
    # polynomials to expose instruction-level parallelism without reassociation.
    name = "sigmoid" if gated else "silu"
    lanes = 2 if gated else 4
    vectors = " ".join(
        f"{v}{i}" for i in range(lanes) for v in ("x", "y", "n", "r", "p", "power")
    )
    f = m.function(name, "ptr count", vectors=vectors)
    with f.loop("count"):
        for i in range(lanes):
            f.set(f"x{i}", "ptr", load(i * 16))
            f.set(
                f"y{i}", splat(80), splat(-80), f"x{i}", simd(225), simd(235), simd(234)
            )
            f.set(f"n{i}", f"y{i}", splat(1.4426950408889634), VMUL, simd(106))
        for i in range(lanes):
            n = f"n{i}"
            f.set(
                f"r{i}",
                f"y{i}",
                n,
                splat(0.693359375),
                VMUL,
                VSUB,
                n,
                splat(0.00021219444005469),
                VMUL,
                VADD,
            )
            # n is integral in [-115,115]. Adding 1.5*2^23+127 puts n+127
            # in the low bits exactly. Shifting gives FP32 bits for 2**n.
            f.set(f"power{i}", n, splat(12583039), VADD, 23, simd(171))
            f.set(f"p{i}", splat(1 / (120 if short else 5040)))
        for d in [720, 120, 24, 6, 2, 1, 1][2 if short else 0 :]:
            for i in range(lanes):
                f.set(f"p{i}", f"p{i}", f"r{i}", VMUL, splat(1 / d), VADD)
        for i in range(lanes):
            f.set(f"p{i}", splat(1), splat(1), f"p{i}", f"power{i}", VMUL, VADD, VDIV)
        for i in range(lanes):
            f("ptr", f"p{i}")
            if not gated:
                f(f"x{i}", VMUL)
            f(store(i * 16))
        f.advance("ptr", 16 * lanes)
        f.advance("count", -4 * lanes)


def patches(m, buf):
    # NCHW 224x224, stride 2. Only the top and left edges need zero padding.
    # A 16-byte copy for each three-float row overlaps one float, overwritten
    # by the next row. Both regions have an extra guard float at the end.
    f = m.function("patches", locals_i="src dst row col")
    plane = 225 * 225 * 4
    f(buf["padded"], 0, plane * 3 + 4, FILL)
    f.set("src", buf["input"])
    f.set("dst", buf["padded"] + 226 * 4)
    for channel in range(3):
        with f.repeat("row", 224):
            f("dst", "src", 224 * 4, COPY)
            f.advance("src", 224 * 4)
            f.advance("dst", 225 * 4)
        f.advance("dst", 225 * 4)
    f.set("src", buf["padded"])
    f.set("dst", buf["expanded"])
    with f.repeat("row", 112):
        with f.repeat("col", 112):
            for ch in range(3):
                for dy in range(3):
                    f(
                        "dst",
                        "src",
                        load(ch * plane + dy * 900),
                        store((3 * ch + dy) * 12),
                    )
            f.advance("src", 8)
            f.advance("dst", 108)
        f.advance("src", 226 * 4)


def pointwise(m, unroll, relaxed=False):
    # Four neighbouring pixels share a pair of weight vectors. Input channels
    # are accumulated in their original order, with no relaxed SIMD or FMA.
    acc = [f"a{i}" for i in range(8)]
    f = m.function(
        "point" + str(unroll),
        "src dst tiles step out w b",
        "x0 x1 x2 x3 k bias left groups t",
        "u v x " + " ".join(acc),
    )
    with f.repeat("tiles", "tiles"):
        f.set("k", "w")
        f.set("bias", "b")
        f.set("t", "dst")
        with f.repeat("groups", ("out", 5, SHR)):
            f.set("x0", "src")
            for p in range(1, 4):
                f.set(f"x{p}", f"x{p - 1}", "step", ADD)
            for a in acc:
                f.set(a, ZERO)
            f.set("left", "step")
            with f.loop("left"):
                for i in range(unroll):
                    f.set("u", "k", load(i * 32))
                    f.set("v", "k", load(i * 32 + 16))
                    for p in range(4):
                        f.set("x", f"x{p}", broadcast(i * 4))
                        for vec, a in zip(("u", "v"), acc[2 * p : 2 * p + 2]):
                            if relaxed:
                                f.set(a, "x", vec, a, simd(261))  # f32x4.relaxed_madd
                            else:
                                f.set(a, a, "x", vec, VMUL, VADD)
                for p in range(4):
                    f.advance(f"x{p}", 4 * unroll)
                f.advance("k", 32 * unroll)
                f.advance("left", -4 * unroll)
            f.set("u", "bias", load())
            f.set("v", "bias", load(16))
            f.set("x0", "t")
            for p in range(4):
                for half, v in enumerate(("u", "v")):
                    f("x0", acc[p * 2 + half], v, VADD, store(half * 16))
                if p != 3:
                    f.advance("x0", "out")
            f.advance("t", 32)
            f.advance("bias", 32)
        f.advance("src", ("step", 2, SHL))
        f.advance("dst", ("out", 2, SHL))


def spatial(m, buf, kernel, pair=False, *, compact=False):
    # Preserve the original single-kernel ABI for the published direct binary.
    # Adaptive modules reserve the same local indices for both spatial variants.
    indices = "pitch line dst row col channels pos wi bi xi n jump size"
    sums = "a h"
    if pair or not compact:
        indices += " neighbour second"
        sums += " w0 c d"
    f = m.function(
        "depth" + str(kernel) + ("pair" if pair else ""),
        "src side step stride w b",
        indices,
        sums,
    )
    f.set("pitch", "side", kernel - 1, ADD, "step", MUL)
    f.set("line", "side", "step", MUL)
    f(buf["padded"], 0, "pitch", "side", kernel - 1, ADD, MUL, FILL)
    f.set("pos", buf["padded"], "pitch", "step", ADD, kernel // 2, MUL, ADD)
    with f.repeat("row", "side"):
        f("pos", "src", "line", COPY)
        f.advance("src", "line")
        f.advance("pos", "pitch")
    f.set("pos", buf["padded"])
    f.set("dst", buf["depth"])
    f.set("jump", "step", "stride", MUL)
    f.set("size", "side", "stride", b"\x6e")
    with f.repeat("row", "size"):
        with f.repeat("col", ("size", 1, SHR) if pair else "size"):
            f.set("bi", "b")
            f.set("channels", 0)
            with f.loop("channels", "step", LT):
                f.set("xi", "pos", "channels", ADD)
                f.set("wi", "w", "channels", ADD)
                f.set("a", ZERO)
                f.set("h", ZERO)
                if pair:
                    f.set("c", ZERO)
                    f.set("d", ZERO)
                with f.repeat("n", kernel):
                    for j in range(kernel):
                        if pair:
                            f.set("neighbour", "xi", "jump", ADD)
                            for v, u, offset in [("a", "c", 0), ("h", "d", 16)]:
                                f.set("w0", "wi", load(offset))
                                f.set(v, v, "xi", load(offset), "w0", VMUL, VADD)
                                f.set(u, u, "neighbour", load(offset), "w0", VMUL, VADD)
                        else:
                            for v, offset in [("a", 0), ("h", 16)]:
                                f.set(
                                    v,
                                    v,
                                    "xi",
                                    load(offset),
                                    "wi",
                                    load(offset),
                                    VMUL,
                                    VADD,
                                )
                        if j + 1 != kernel:
                            f.advance("xi", "step")
                        f.advance("wi", "step")
                    f.advance("xi", "line")
                for v, offset in [("a", 0), ("h", 16)]:
                    f("dst", v, "bi", load(offset), VADD, store(offset))
                if pair:
                    f.set("second", "dst", "step", ADD)
                    for v, offset in [("c", 0), ("d", 16)]:
                        f("second", v, "bi", load(offset), VADD, store(offset))
                f.advance("bi", 32)
                f.advance("dst", 32)
                f.advance("channels", 32)
            if pair:
                f.advance("dst", "step")
                f.advance("pos", "jump")
            f.advance("pos", "jump")
        f.advance("pos", ("pitch", "stride", MUL, "line", SUB))


def pool(m, buf):
    # Match the C reduction tree, including the final partial group of 64.
    f = m.function(
        "pool", "src pixels step", "out width x left n block", "a b lo hi count"
    )
    f.set("out", buf["pooled"])
    f.set("count", "pixels", b"\xb2", simd(19))
    with f.repeat("width", ("step", 5, SHR)):
        f.set("x", "src")
        f.set("lo", ZERO)
        f.set("hi", ZERO)
        f.set("left", "pixels")
        with f.loop("left"):
            f.set("block", "left", 64, "left", 64, LT, b"\x1b")
            f.set("a", ZERO)
            f.set("b", ZERO)
            with f.repeat("n", "block"):
                f.set("a", "a", "x", load(), VADD)
                f.set("b", "b", "x", load(16), VADD)
                f.advance("x", "step")
            f.set("lo", "lo", "a", VADD)
            f.set("hi", "hi", "b", VADD)
            f.set("left", "left", "block", SUB)
        f("out", "lo", "count", VDIV, store())
        f("out", "hi", "count", VDIV, store(16))
        f.advance("out", 32)
        f.advance("src", 32)


def dense(m):
    f = m.function("dense", "src dst cols rows w b", "x n", "a")
    with f.repeat("rows", "rows"):
        f.set("x", "src")
        f.set("a", ZERO)
        with f.repeat("n", ("cols", 2, SHR)):
            f.set("a", "a", "w", load(), "x", load(), VMUL, VADD)
            f.advance("x", 16)
            f.advance("w", 16)
        f(
            "dst",
            "b",
            memory(b"\x2a", 2),
            "a",
            lane(0),
            "a",
            lane(1),
            FADD,
            FADD,
            "a",
            lane(2),
            "a",
            lane(3),
            FADD,
            FADD,
            memory(b"\x38", 2),
        )
        f.advance("b", 4)
        f.advance("dst", 4)


def combine(m, gated):
    f = m.function("scale" if gated else "residual", "dst src pixels channels", "p n")
    with f.repeat("pixels", "pixels"):
        f.set("p", "src")
        with f.repeat("n", ("channels", 2, SHR)):
            f("dst", "dst", load(), "p", load(), VMUL if gated else VADD, store())
            f.advance("p", 16)
            f.advance("dst", 16)
