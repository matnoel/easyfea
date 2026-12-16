# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The tests follow the source: `src/easyfea/<pkg>/_x.py` is tested by `tests/<pkg>/x_test.py`, and every test file tests a module.

The layout rules (#82) read `tests/` with `ast` and report `tests/<file>:<line>  <what>`. They have no offender list: they fail until the migration fixes the offenders. `tests/api/` checks the tree, not the library, so the rules skip it.
"""

import ast
from functools import cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.api

ROOT = Path(__file__).parents[2]
SRC = ROOT / "src" / "easyfea"
TESTS = ROOT / "tests"


def _expected_test(module: Path) -> Path:
    """`fem/_mesh.py` -> `fem/mesh_test.py`, `__init__.py` -> `root_test.py`."""
    if module.name == "__init__.py":
        return module.parent / "root_test.py"
    return module.parent / f"{module.stem.strip('_')}_test.py"


def _modules(src: Path) -> list[Path]:
    """Source modules relative to `src`; the package `__init__` files only re-export, except the root."""
    return sorted(
        file.relative_to(src)
        for file in src.rglob("*.py")
        if "__pycache__" not in file.parts
        and (file.name != "__init__.py" or file.parent == src)
    )


def _issues(src: Path, tests: Path) -> list[str]:
    """One line per missing or orphan test file."""
    modules = _modules(src)
    expected = {_expected_test(m) for m in modules}
    issues = []
    for module in modules:
        test = _expected_test(module)
        if not (tests / test).exists():
            issues.append(
                f"MISSING tests/{test.as_posix()}  for src/easyfea/{module.as_posix()}"
            )
    for file in sorted(tests.rglob("*_test.py")):
        relative = file.relative_to(tests)
        if relative.parts[0] == "api" or relative in expected:
            continue
        issues.append(f"ORPHAN  tests/{relative.as_posix()}  mirrors no module")
    return issues


@cache
def _tree(file: Path) -> ast.Module:
    return ast.parse(file.read_text(), filename=str(file))


def _python_files(tests: Path) -> list[Path]:
    return sorted(
        file
        for file in tests.rglob("*.py")
        if "__pycache__" not in file.parts and file.relative_to(tests).parts[0] != "api"
    )


def _test_files(tests: Path) -> list[Path]:
    return [file for file in _python_files(tests) if file.name.endswith("_test.py")]


def _at(tests: Path, file: Path, line: int, what: str) -> str:
    return f"tests/{file.relative_to(tests).as_posix()}:{line}  {what}"


def _non_tests(tests: Path) -> list[str]:
    """Rule 1: a top-level function other than `test_*`, or a class, in a test file."""
    issues = []
    for file in _test_files(tests):
        body = _tree(file).body
        for node in body + [n for i in body if isinstance(i, ast.If) for n in i.body]:
            is_def = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            if isinstance(node, ast.ClassDef) or (
                is_def and not node.name.startswith("test_")
            ):
                issues.append(_at(tests, file, node.lineno, node.name))
    return issues


def _helper_modules(tests: Path) -> list[str]:
    """Rule 2: a module under `tests/` other than a test file, a `conftest.py`, an `__init__.py`, `_checks.py` and `_ranks.py`."""
    allowed = {"_checks.py", "_ranks.py"}
    return [
        _at(tests, file, 1, "helper module")
        for file in _python_files(tests)
        if not file.name.endswith("_test.py")
        and file.name not in ("conftest.py", "__init__.py")
        and file.relative_to(tests).as_posix() not in allowed
    ]


def _write(root: Path, files: dict[str, str]) -> Path:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    return root / "tests"


def test_tests_follow_the_source():
    issues = _issues(SRC, TESTS)
    assert not issues, "\n" + "\n".join(issues)


def test_the_walk_reports_missing_and_orphans(tmp_path):
    src, tests = tmp_path / "src", tmp_path / "tests"
    for path in (
        "src/__init__.py",
        "src/a/__init__.py",
        "src/a/_x.py",
        "src/a/_y.py",
        "src/a/_z.py",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    for path in (
        "tests/root_test.py",
        "tests/a/x_test.py",
        "tests/a/z_test.py",
        "tests/a/old_test.py",
        "tests/api/s_test.py",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    issues = _issues(src, tests)
    assert issues == [
        "MISSING tests/a/y_test.py  for src/easyfea/a/_y.py",
        "ORPHAN  tests/a/old_test.py  mirrors no module",
    ]


def test_test_files_define_only_tests():
    issues = _non_tests(TESTS)
    assert not issues, f"\n{len(issues)} offenders\n" + "\n".join(issues)


def test_the_walk_reports_non_tests(tmp_path):
    tests = _write(
        tmp_path,
        {
            "tests/a/x_test.py": "def test_x():\n    def inner(): ...\n",
            "tests/a/y_test.py": "def _mesh(): ...\n\n\nclass Load: ...\n",
            "tests/a/conftest.py": "def mesh(): ...\n",
            "tests/api/z_test.py": "def _issues(): ...\n",
        },
    )
    assert _non_tests(tests) == [
        "tests/a/y_test.py:1  _mesh",
        "tests/a/y_test.py:4  Load",
    ]


def test_no_helper_module_but_checks_and_ranks():
    issues = _helper_modules(TESTS)
    assert not issues, f"\n{len(issues)} offenders\n" + "\n".join(issues)


def test_the_walk_reports_helper_modules(tmp_path):
    names = ("__init__", "conftest", "_checks", "_ranks", "a/x_test", "a/_checks")
    files = {f"tests/{name}.py": "" for name in (*names, "a/_builders", "api/_x")}
    assert _helper_modules(_write(tmp_path, files)) == [
        "tests/a/_builders.py:1  helper module",
        "tests/a/_checks.py:1  helper module",
    ]
