"""Corrupt mesh files at random and check the C++ reader fails cleanly (exit 0/1, never a crash).

python cpp/tests/fuzz_reader.py [n_per_mesh]      (needs g++ and the fvm_mesh package)
"""

import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))

from fvm_mesh import decompose, partition_mesh, save_mesh, structured_box

n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
cxx = shutil.which("g++") or shutil.which("clang++")
d = Path(tempfile.mkdtemp())
exe = d / "t.exe"
flags = ["-static"] if sys.platform == "win32" else ["-fsanitize=address,undefined"]
r = subprocess.run(
    [
        cxx,
        "-std=c++17",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        *flags,
        f"-I{root / 'cpp/include'}",
        str(root / "cpp/tests/test_reader.cpp"),
        "-o",
        str(exe),
    ],
    capture_output=True,
    text=True,
    check=False,
)
if r.returncode:
    sys.exit(r.stderr)
(d / "e.txt").write_text("dim 3\n")

big = structured_box(
    (4, 4, 2), periodic=(True, False, False)
)  # exercises face_shift + periodic_json
meshes = {
    "local": decompose(big, partition_mesh(big, 2, "rcb"))[0],
    "global2d": structured_box((3, 3)),
}
bad = []
for name, mesh in meshes.items():
    save_mesh(mesh, d / "a.npz", compress=False)
    data = (d / "a.npz").read_bytes()
    random.seed(7)
    for i in range(n):
        b = bytearray(data)
        if i % 4 == 0:
            b = b[: random.randrange(len(b))]
        else:
            for _ in range(random.randrange(1, 40)):
                b[random.randrange(len(b))] = random.randrange(256)
        (d / "f.npz").write_bytes(bytes(b))
        r = subprocess.run(
            [str(exe), str(d / "f.npz"), str(d / "e.txt")],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        if r.returncode not in (0, 1):
            bad.append((name, i, r.returncode))
            (d / f"crash_{name}_{i}.npz").write_bytes(bytes(b))
print(f"{2 * n} corrupted files, {len(bad)} crashes", bad[:5], "->", d if bad else "")
sys.exit(1 if bad else 0)
