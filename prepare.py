"""Build the runtime from a pinned source tree. Never execute upstream setup files."""
from pathlib import Path
import hashlib
import os
import json
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
base = Path(sys.argv[1]).resolve()
target = root / "runtime"
if target.exists():
    raise SystemExit("runtime already exists; use a fresh working directory")
with tempfile.TemporaryDirectory(dir=root) as tmp:
    dest = Path(tmp) / "backend"
    dest.mkdir()
    for name, expected in json.loads((root / "upstream.json").read_text()).items():
        data = (base / "backend" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"wrong upstream version for {name}")
        (dest / name).write_bytes(data)
    for item in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md", "licenses/Apache-2.0.txt"):
        out = Path(tmp) / item
        out.parent.mkdir(exist_ok=True)
        shutil.copyfile(base / item, out)
    subprocess.run(["git", "apply", "--unidiff-zero", str(root / "engine.patch")],
                   cwd=tmp, check=True, env={**os.environ, "GIT_CEILING_DIRECTORIES": str(root)})
    for source in (root / "engine").glob("*.py"):
        shutil.copyfile(source, dest / source.name)
    for source in dest.glob("*.py"):
        compile(source.read_bytes(), source.name, "exec")
    Path(tmp).rename(target)
print("Prepared runtime/backend")
