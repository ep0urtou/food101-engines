"""Small binary encoder for the memory-only WASM32 SIMD module emitted here."""

import struct
from contextlib import contextmanager

I32, F32, V128 = 0x7F, 0x7D, 0x7B


def uleb(value):
    if not 0 <= value < 2**32:
        raise ValueError(value)
    out = bytearray()
    while value >= 128:
        out.append(128 | (value & 127))
        value >>= 7
    out.append(value)
    return bytes(out)


def integer(value):
    if not -(2**31) <= value < 2**31:
        raise ValueError(value)
    out = bytearray([0x41])
    while not -64 <= value < 64:
        out.append(128 | (value & 127))
        value >>= 7
    out.append(value & 127)
    return bytes(out)


def blob(data):
    return uleb(len(data)) + data


def vector(items):
    items = list(items)
    return uleb(len(items)) + b"".join(items)


def section(number, data):
    return bytes([number]) + blob(data)


def simd(opcode):
    return b"\xfd" + uleb(opcode)


def memory(op, alignment, offset=0):
    return op + uleb(alignment) + uleb(offset)


def load(offset=0):
    return memory(simd(0), 2, offset)


def store(offset=0):
    return memory(simd(11), 2, offset)


def broadcast(offset=0):
    return memory(simd(9), 2, offset)


def lane(index):
    return simd(31) + bytes([index])


def splat(value):
    return b"\x43" + struct.pack("<f", value) + simd(19)


ADD, SUB, MUL = b"\x6a", b"\x6b", b"\x6c"
SHL, SHR, AND = b"\x74", b"\x76", b"\x71"
LT = b"\x49"
FADD, FMUL = b"\x92", b"\x94"
VADD, VSUB, VMUL, VDIV = map(simd, (228, 229, 230, 231))
ZERO = integer(0) + simd(17)
COPY, FILL = b"\xfc\x0a\0\0", b"\xfc\x0b\0"


class Function:
    """Emit stack instructions. Strings read named locals, integers push i32.const."""

    def __init__(self, names, locals_i, vectors, result):
        params = names.split()
        scalars = locals_i.split()
        lanes = vectors.split()
        names = params + scalars + lanes
        self.ids = {name: uleb(i) for i, name in enumerate(names)}
        if len(self.ids) != len(names):
            raise ValueError("Duplicate local")
        self.signature = (
            b"\x60" + blob(bytes([I32]) * len(params)) + blob(bytes(result))
        )
        self.locals = vector(
            uleb(len(group)) + bytes([kind])
            for group, kind in [(scalars, I32), (lanes, V128)]
            if group
        )
        self.code = bytearray()

    def __call__(self, *items):
        for item in items:
            if isinstance(item, str):
                self.code.extend(b"\x20" + self.ids[item])
            elif isinstance(item, int):
                self.code.extend(integer(item))
            elif isinstance(item, tuple):
                self(*item)
            else:
                self.code.extend(item)

    def set(self, name, *expr):
        self(*expr, b"\x21", self.ids[name])

    def advance(self, name, step):
        self.set(name, name, step, ADD)

    @contextmanager
    def loop(self, *condition):
        """Post-tested loop. The compiler only admits positive tensor extents."""
        self(b"\x03\x40")
        yield
        self(*condition, b"\x0d\0\x0b")

    @contextmanager
    def repeat(self, counter, count):
        self.set(counter, count)
        with self.loop(counter):
            yield
            self.advance(counter, -1)

    def encode(self):
        return blob(self.locals + self.code + b"\x0b")


class Module:
    def __init__(self):
        self.functions = {}
        self.exports = [blob(b"memory") + b"\x02\0"]

    def function(
        self, name, params="", locals_i="", vectors="", result=(), export=False
    ):
        if name in self.functions:
            raise ValueError(name)
        if export:
            self.exports.append(blob(name.encode()) + b"\0" + uleb(len(self.functions)))
        fn = Function(params, locals_i, vectors, result)
        self.functions[name] = fn
        return fn

    def call(self, name):
        return b"\x10" + uleb(list(self.functions).index(name))

    def encode(self, pages, payload, *, companion=b"", import_memory=False):
        signatures = list(dict.fromkeys(f.signature for f in self.functions.values()))
        indices = vector(
            uleb(signatures.index(f.signature)) for f in self.functions.values()
        )
        bodies = vector(f.encode() for f in self.functions.values())
        limits = b"\1" + uleb(pages) * 2
        imported = blob(b"env") + blob(b"memory") + b"\x02" + limits
        return b"".join(
            [
                b"\0asm\x01\0\0\0",
                section(1, vector(signatures)),
                section(2, vector([imported])) if import_memory else b"",
                section(3, indices),
                b"" if import_memory else section(5, vector([limits])),
                section(7, vector(self.exports)),
                section(10, bodies),
                section(0, blob(b"tiny.fast") + companion) if companion else b"",
                b""
                if import_memory
                else section(
                    11, vector([b"\0" + integer(0) + b"\x0b" + blob(payload)])
                ),
            ]
        )
