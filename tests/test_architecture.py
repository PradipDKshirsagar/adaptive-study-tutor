"""The package is layered; each layer may import only from the layers listed for it.
Keeps the dependency direction honest as the code grows (e.g. retrieval must never import the agent)."""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent / "study_tutor"

ALLOWED = {  # layer -> study_tutor layers it may import
    "config": set(),
    "llm": {"config"},
    "retrieval": {"config", "llm"},
    "learning": {"config"},
    "agent": {"config", "llm", "retrieval", "learning"},
    "auth": {"config", "learning"},
    "ui": {"config", "retrieval", "learning"},
    "cli": {"config", "llm", "learning"},
}


def _layer(path: Path) -> str:
    rel = path.relative_to(PKG)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def _imported_layers(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        names = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else []
        )
        for name in names:
            parts = name.split(".")
            if parts[0] == "study_tutor" and len(parts) > 1:
                out.add(parts[1])
            elif parts[0] == "study_tutor" and isinstance(node, ast.ImportFrom):
                out |= {a.name for a in node.names}  # from study_tutor import config
    return out


def test_every_module_belongs_to_a_known_layer():
    modules = [p for p in PKG.rglob("*.py") if p.name != "__init__.py" or p.parent != PKG]
    assert {_layer(p) for p in modules} <= set(ALLOWED)


def test_layers_only_import_downwards():
    violations = []
    for path in PKG.rglob("*.py"):
        if path.parent == PKG and path.name == "__init__.py":
            continue
        layer = _layer(path)
        bad = _imported_layers(path) - ALLOWED[layer] - {layer}
        if bad:
            violations.append(f"{path.relative_to(PKG)} ({layer}) imports {sorted(bad)}")
    assert not violations, "\n".join(violations)
