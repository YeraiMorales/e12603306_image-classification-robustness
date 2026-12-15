import ast
from pathlib import Path

import nbformat
import pytest

NOTEBOOKS = sorted(Path("Assignment_2").glob("*.ipynb"))


@pytest.mark.parametrize("file", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_schema_and_imports(file):
    notebook = nbformat.read(file, as_version=4)
    nbformat.validate(notebook)
    modules = set()
    needed = set()
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        tree = ast.parse(cell.source)
        compile(tree, str(file), "exec")
        assert not any(out.output_type == "error" for out in cell.outputs)
        if "source_module" in cell.metadata:
            name = cell.metadata["source_module"]
            modules.add(name)
            tree = ast.parse(ast.literal_eval(tree.body[0].value.args[1]))
            compile(tree, name, "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    needed.add(node.module)
                elif node.module and node.module.startswith("robustness."):
                    needed.add(node.module.split(".")[1])
    assert needed <= modules
    if file.name[:2] in ("08", "09"):
        assert not {"evaluation", "benchmark"} & modules


def test_all_notebooks_present():
    assert [file.name[:2] for file in NOTEBOOKS] == [f"{i:02}" for i in range(1, 10)]
