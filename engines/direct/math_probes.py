"""Opt-in numerical experiments. Never load these kernels in the camera selector."""

from engines.direct.wasm_binary import (
    ADD,
    FADD,
    FMUL,
    LT,
    ZERO,
    load,
    memory,
    simd,
    splat,
)


def int8_head(module, scratch):
    """Dynamic signed 8-bit activations for the 176 -> 288 convolution, 49 pixels."""
    # The weights in the original payload are contiguous here (no channel padding).
    # All products accumulate as exact signed i32 via sign-extension to 16 bits.
    f = module.function(
        "int8_head", "src dst weights scales bias", "pixels i row wi", "peak scale dot"
    )
    with f.repeat("pixels", 49):
        f.set("peak", splat(1e-8))
        f.set("i", 0)
        with f.loop("i", 176 * 4, LT):
            f.set("peak", "peak", "src", "i", ADD, load(), simd(224), simd(235))
            f.advance("i", 16)
        for i in [1, 2, 3]:
            f.set("peak", "peak", "peak", simd(31), bytes([i]), simd(19), simd(235))
        f.set("scale", "peak", splat(127), simd(231))
        f.set("i", 0)
        with f.loop("i", 176, LT):
            f(
                scratch,
                "i",
                ADD,
                "src",
                memory(b"\x2a", 2),
                "scale",
                simd(31),
                b"\0",
                b"\x95\x90\xa8",
                memory(b"\x3a", 0),
            )  # div, nearest, trunc_s, store8
            f.advance("src", 4)
            f.advance("i", 1)
        f.set("wi", "weights")
        f.set("row", 0)
        with f.loop("row", 288 * 4, LT):
            f.set("dot", ZERO)
            f.set("i", 0)
            with f.loop("i", 176, LT):
                f.set(
                    "dot",
                    "dot",
                    scratch,
                    "i",
                    ADD,
                    memory(simd(1), 0),
                    "wi",
                    memory(simd(1), 0),
                    simd(186),
                    simd(174),
                )
                f.advance("wi", 8)
                f.advance("i", 8)
            f("dst", "dot", simd(27), b"\0")
            for i in [1, 2, 3]:
                f("dot", simd(27), bytes([i]), ADD)
            f(
                b"\xb2",
                "scale",
                simd(31),
                b"\0",
                FMUL,
                "scales",
                "row",
                ADD,
                memory(b"\x2a", 2),
                FMUL,
                "bias",
                "row",
                ADD,
                memory(b"\x2a", 2),
                FADD,
                memory(b"\x38", 2),
            )
            f.advance("dst", 4)
            f.advance("row", 4)
