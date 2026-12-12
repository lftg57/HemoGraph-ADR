import ast
import hashlib
import io
import json
import tokenize
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Source:
    digest: str
    size: int
    content_lines: int
    definitions: int


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content(source: str) -> int:
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    lines = set()
    for token in tokens:
        if token.type == tokenize.COMMENT:
            raise ValueError("Source comment")
        if token.type in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING):
            lines.add(token.start[0])
    return len(lines)


def symbols(tree: ast.Module) -> set[str]:
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            found.add(node.name)
            if isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, ast.FunctionDef):
                        found.add(node.name + "." + method.name)
    return found


def imports(tree: ast.Module) -> set[str]:
    result = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            result.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            result.update(name.name.split(".")[0] for name in node.names)
    return result


def check_tree(tree: ast.Module, bodies: set[str]) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Pass):
            raise ValueError("Empty statement")
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            if node.value.value is Ellipsis:
                raise ValueError("Unfinished expression")
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            raise ValueError("Constant condition")
        if isinstance(node, ast.FunctionDef):
            if len(node.body) == 1 and isinstance(node.body[0], ast.Return):
                value = node.body[0].value
                if value is None:
                    raise ValueError("Empty function")
            if len(node.body) >= 3:
                key = ast.dump(ast.Module(body=node.body, type_ignores=[]))
                if key in bodies:
                    raise ValueError(f"Repeated function body at {node.name}")
                bodies.add(key)


def reachable(graph: dict[str, set[str]]) -> set[str]:
    work = [name for name in graph if name in {"laboratory", "audit", "figures"}]
    visited = set()
    while work:
        name = work.pop()
        if name in visited:
            continue
        visited.add(name)
        work.extend(other for other in graph[name] if other in graph)
    return visited


def mapping(root: Path, definitions: dict[str, set[str]]) -> int:
    entries = json.loads((root / "claim_to_code.json").read_text())["claims"]
    seen = set()
    for item in entries:
        if item["id"] in seen:
            raise ValueError("Repeated claim")
        seen.add(item["id"])
        if not item["source"] or not item["claim"]:
            raise ValueError("Missing claim provenance")
        if not item["symbols"] and item["status"] != "BLOCKED":
            raise ValueError("Unmapped claim")
        for reference in item["symbols"]:
            module, definition = reference.split(".", 1)
            if definition not in definitions[module]:
                raise ValueError(f"Unresolved symbol {reference}")
    return len(seen)


def inventory(root: Path) -> dict[str, Any]:
    folder = root / "code"
    definitions = {}
    dependencies = {}
    summary = {}
    bodies: set[str] = set()
    counts: Counter[str] = Counter()
    for path in sorted(folder.glob("*.py")):
        source = path.read_text()
        tree = ast.parse(source)
        check_tree(tree, bodies)
        definitions[path.stem] = symbols(tree)
        dependencies[path.stem] = imports(tree)
        lines = content(source)
        counts["analysis"] += lines
        record = Source(digest(path), path.stat().st_size, lines, len(definitions[path.stem]))
        summary[path.name] = asdict(record)
    missing = set(dependencies) - reachable(dependencies)
    if missing:
        raise ValueError("Unlinked study modules")
    if sum(counts.values()) < 4500:
        raise ValueError("Insufficient active source")
    return {
        "source": summary,
        "counts": dict(counts),
        "total": sum(counts.values()),
        "claims": mapping(root, definitions),
    }


def hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected symbolic link")
        if path.name in (".github", "workflows") or (
            path.suffix.lower() == ".md" and path != root / "README.md"
        ):
            raise ValueError("Unexpected project entry")
        if not path.is_file() or path == root / "integrity_manifest.json":
            continue
        if "__pycache__" in path.parts or any(
            part.startswith(".") and part.endswith("cache") for part in path.parts
        ):
            continue
        name = path.relative_to(root).as_posix()
        result[name] = digest(path)
    return result


def verify(root: Path) -> None:
    manifest = json.loads((root / "integrity_manifest.json").read_text())
    actual = hashes(root)
    if manifest["sha256"] != actual:
        raise ValueError("File inventory mismatch")
    if manifest["analysis"] != inventory(root):
        raise ValueError("Source inventory mismatch")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent.parent)
