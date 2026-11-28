"""Read-only source/hash and Python-syntax check; imports no training code."""
from pathlib import Path
import ast
import hashlib
import json

root = Path(__file__).resolve().parent
index = json.loads((root / "source_index.json").read_text())
python_files = 0
for entry in index["files"]:
    path = root / entry["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path
    if path.suffix == ".py":
        ast.parse(path.read_text(), filename=str(path))
        python_files += 1
    elif path.suffix == ".ipynb":
        notebook = json.loads(path.read_text())
        assert notebook["nbformat"] == 4
print(f"Verified {len(index['files'])} original files; parsed {python_files} Python sources. No training executed.")
