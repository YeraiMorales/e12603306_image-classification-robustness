"""Refresh readable, standalone Colab cells from the tested package. Run after editing src."""

import argparse
import ast
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path in sorted((ROOT / "Assignment_2").glob("*.ipynb")):
        if int(path.name[:2]) < 6:
            continue
        notebook = nbformat.read(path, as_version=4)
        modules = set()
        changed = False
        for cell in notebook.cells:
            name = cell.metadata.get("source_module")
            if not name:
                continue
            modules.add(name)
            source = (ROOT / "src" / "robustness" / f"{name}.py").read_text(encoding="utf-8")
            expected = ast.parse(f"store_module({name!r}, {source!r})")
            if ast.dump(ast.parse(cell.source)) != ast.dump(expected):
                if args.check:
                    raise SystemExit(f"Run python tools/sync_notebooks.py for {path.name} ({name})")
                cell.source = f"""store_module(
    "{name}",
    r'''{source}''',
)"""
                changed = True
        if not modules:
            raise SystemExit(f"Missing package in {path.name}")
        if changed:
            nbformat.write(notebook, path)
        print(path.name, len(modules), "modules")


if __name__ == "__main__":
    main()
