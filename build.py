"""Assemble the offline site from the four engines. No network or pip needed."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = ("c", "direct", "adaptive")
PACKED = 629_348


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha(ROOT / name) != digest:
            raise ValueError(f"Unexpected release file: {name}")
    modules = [ROOT / f"engines/{m}/{m}.wasm" for m in MODULES]
    modules.append(ROOT / "engines/direct/profile.wasm")
    weights = {path.read_bytes()[-PACKED:] for path in modules}
    if len(weights) != 1 or len(weights.pop()) != PACKED:
        raise ValueError("The engines must share the same packed parameters")
    gpu = (ROOT / "engines/webgpu/gpu.mjs").read_text()
    if sha(ROOT / "engines/adaptive/adaptive.wasm") not in gpu:
        raise ValueError("Unexpected WebGPU layout")


def recompile():
    compilers = {
        "c": ["engines.c.compile_model"],
        "direct": ["engines.direct.compile_direct"],
        "adaptive": ["engines.direct.compile_direct", "--adaptive", "--fast-math"],
        "profile": ["engines.direct.compile_direct", "--profile"],
    }
    for name, args in compilers.items():
        out = ROOT / "build" / name
        subprocess.run(
            [sys.executable, "-m", *args, "--out", out], cwd=ROOT, check=True
        )
        files = (
            {file: f"engines/direct/{file}" for file in ("profile.wasm", "layers.json")}
            if name == "profile"
            else {"tiny.wasm": f"engines/{name}/{name}.wasm"}
        )
        for file, reference in files.items():
            if sha(out / file) != sha(ROOT / reference):
                raise ValueError(f"{reference} differs. Check toolchain versions.")


def assemble():
    dest = ROOT / "dist"
    shutil.copytree(ROOT / "web", dest, dirs_exist_ok=True)
    for folder in (ROOT / "runtime", *sorted((ROOT / "engines").iterdir())):
        for path in folder.iterdir():
            if path.suffix in {".mjs", ".json", ".wasm"}:
                shutil.copyfile(path, dest / path.name)
    print(
        "Ready in dist/ — python3 -m http.server 8080 --bind 127.0.0.1 --directory dist"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompile",
        action="store_true",
        help="Rebuild and compare all WASM bytes first",
    )
    options = parser.parse_args()
    verify()
    if options.recompile:
        recompile()
    assemble()
