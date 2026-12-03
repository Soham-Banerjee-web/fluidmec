
"""Audit Fluidmec's public API and release readiness."""

from __future__ import annotations

import ast
import csv
import importlib
import inspect
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "fluidmec"
OUTPUT = ROOT / "outputs" / "lesson25"

MODULES = (
    "fluidmec.core",
    "fluidmec.waves",
    "fluidmec.visualization",
)

REQUIRED_FILES = (
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "CITATION.cff",
    "mkdocs.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/publish.yml",
    "tests/test_wave_visualization.py",
    "tests/test_headless_rendering.py",
)

# These NumPy APIs require investigation when supporting NumPy 1.x.
NUMPY_COMPATIBILITY_APIS = {
    "trapezoid": "2.0",
    "concat": "2.0",
    "isdtype": "2.0",
    "vecdot": "2.0",
    "matrix_transpose": "2.0",
    "unique_counts": "2.0",
    "unique_values": "2.0",
    "unique_inverse": "2.0",
    "unique_all": "2.0",
}


def git_command(*args):
    """Execute a read-only Git command."""
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def audit_api():
    """Inspect exported public API components."""
    records = []

    for module_name in MODULES:
        module = importlib.import_module(module_name)
        exports = getattr(module, "__all__", [])

        for name in exports:
            obj = getattr(module, name)
            doc = inspect.getdoc(obj) or ""

            try:
                signature = inspect.signature(obj)
            except (TypeError, ValueError):
                signature = None

            parameters = (
                list(signature.parameters.values())
                if signature is not None
                else []
            )

            positional = [
                p.name
                for p in parameters
                if p.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
                and p.name not in ("self", "cls")
            ]

            missing_annotations = [
                p.name
                for p in parameters
                if p.annotation is inspect.Parameter.empty
                and p.name not in ("self", "cls")
            ]

            records.append(
                {
                    "namespace": module_name,
                    "name": name,
                    "kind": (
                        "class"
                        if inspect.isclass(obj)
                        else "function"
                        if inspect.isfunction(obj)
                        else "other"
                    ),
                    "signature": (
                        str(signature)
                        if signature is not None
                        else ""
                    ),
                    "has_docstring": bool(doc),
                    "has_parameters_section": (
                        "Parameters" in doc
                    ),
                    "has_returns_section": "Returns" in doc,
                    "has_notes_section": "Notes" in doc,
                    "has_examples_section": "Examples" in doc,
                    "has_references_section": (
                        "References" in doc
                    ),
                    "has_math": (
                        ".. math::" in doc
                        or "\\frac" in doc
                        or "\\sqrt" in doc
                    ),
                    "missing_parameter_annotations": (
                        ", ".join(missing_annotations)
                    ),
                    "has_return_annotation": (
                        signature is not None
                        and signature.return_annotation
                        is not inspect.Signature.empty
                    ),
                    "positional_parameter_count": (
                        len(positional)
                    ),
                    "positional_parameters": (
                        ", ".join(positional)
                    ),
                    "review_positional_arguments": (
                        len(positional) >= 3
                    ),
                }
            )

    return records


def audit_numpy_compatibility():
    """Locate selected NumPy APIs introduced in version 2."""
    findings = []

    directories = (
        SOURCE,
        ROOT / "tests",
        ROOT / "examples",
        ROOT / "scripts",
    )

    for directory in directories:
        for path in directory.rglob("*.py"):
            tree = ast.parse(
                path.read_text(encoding="utf-8-sig")
            )

            aliases = set()

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "numpy":
                            aliases.add(
                                alias.asname or alias.name
                            )

                elif isinstance(node, ast.ImportFrom):
                    if node.module == "numpy":
                        for alias in node.names:
                            if (
                                alias.name
                                in NUMPY_COMPATIBILITY_APIS
                            ):
                                findings.append(
                                    {
                                        "file": str(
                                            path.relative_to(ROOT)
                                        ),
                                        "line": node.lineno,
                                        "api": alias.name,
                                        "minimum_numpy": (
                                            NUMPY_COMPATIBILITY_APIS[
                                                alias.name
                                            ]
                                        ),
                                    }
                                )

            for node in ast.walk(tree):
                if not isinstance(node, ast.Attribute):
                    continue

                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id in aliases
                    and node.attr in NUMPY_COMPATIBILITY_APIS
                ):
                    findings.append(
                        {
                            "file": str(
                                path.relative_to(ROOT)
                            ),
                            "line": node.lineno,
                            "api": node.attr,
                            "minimum_numpy": (
                                NUMPY_COMPATIBILITY_APIS[
                                    node.attr
                                ]
                            ),
                        }
                    )

    return findings


def audit_tracking():
    """Identify Python source files not tracked by Git."""
    tracked = set(git_command("ls-files").splitlines())

    untracked = []

    for path in SOURCE.rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()

        if relative not in tracked:
            untracked.append(relative)

    return sorted(untracked)


def write_csv(path, records):
    """Write audit records to a CSV file."""
    if not records:
        path.write_text("", encoding="utf-8")
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(records[0]),
        )
        writer.writeheader()
        writer.writerows(records)


def main():
    """Generate the complete release audit."""
    OUTPUT.mkdir(parents=True, exist_ok=True)

    metadata = tomllib.loads(
        (ROOT / "pyproject.toml").read_text(
            encoding="utf-8-sig"
        )
    )

    project = metadata["project"]

    api = audit_api()
    compatibility = audit_numpy_compatibility()
    untracked = audit_tracking()

    missing_files = [
        name
        for name in REQUIRED_FILES
        if not (ROOT / name).is_file()
    ]

    namespace_counts = {
        module: sum(
            row["namespace"] == module
            for row in api
        )
        for module in MODULES
    }

    report = {
        "project": project["name"],
        "version": project["version"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "branch": git_command("branch", "--show-current"),
        "commit": git_command("rev-parse", "HEAD"),
        "working_tree_clean": not bool(
            git_command("status", "--porcelain")
        ),
        "requires_python": project.get("requires-python"),
        "dependencies": project.get("dependencies", []),
        "optional_dependencies": project.get(
            "optional-dependencies", {}
        ),
        "public_api_components": len(api),
        "namespace_counts": namespace_counts,
        "missing_docstrings": [
            row["name"]
            for row in api
            if not row["has_docstring"]
        ],
        "positional_argument_review_count": sum(
            row["review_positional_arguments"]
            for row in api
        ),
        "numpy_compatibility_findings": compatibility,
        "untracked_source_files": untracked,
        "missing_required_files": missing_files,
    }

    write_csv(OUTPUT / "api_inventory.csv", api)

    write_csv(
        OUTPUT / "numpy_compatibility.csv",
        compatibility,
    )

    (OUTPUT / "repository_audit.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nFLUIDMEC RELEASE AUDIT")
    print("=" * 60)

    print("Version:", report["version"])
    print("Branch:", report["branch"])
    print("Python:", report["python"])
    print("NumPy:", report["numpy"])
    print("Public API components:", len(api))

    for module, count in namespace_counts.items():
        print(f"  {module}: {count}")

    print(
        "Missing docstrings:",
        len(report["missing_docstrings"]),
    )

    print(
        "Positional argument reviews:",
        report["positional_argument_review_count"],
    )

    print(
        "NumPy compatibility findings:",
        len(compatibility),
    )

    print("Untracked source files:", len(untracked))
    print("Missing required files:", len(missing_files))

    print("=" * 60)
    print("Reports:", OUTPUT)

    if missing_files or untracked:
        print("STATUS: RELEASE BLOCKERS FOUND")
        return 1

    print("STATUS: INVENTORY COMPLETE")
    print("Scientific and compatibility reviews pending.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
