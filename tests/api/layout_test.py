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


def _subclasses(src: Path, base: str) -> frozenset[str]:
    """The classes of `src` that derive from `base`, at any depth."""
    bases = {
        node.name: {b.id for b in node.bases if isinstance(b, ast.Name)}
        for file in src.rglob("*.py")
        for node in ast.walk(_tree(file))
        if isinstance(node, ast.ClassDef)
    }
    found = {base}
    while grown := {c for c, b in bases.items() if b & found} - found:
        found |= grown
    return frozenset(found - {base})


def _aliases(tree: ast.Module) -> dict[str, str]:
    """Each imported name to its dotted origin: `geoms` -> `easyfea.geoms`."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                aliases[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _dotted(func: ast.expr, aliases: dict[str, str]) -> str:
    parts = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return ""
    return ".".join([aliases.get(func.id, func.id), *reversed(parts)])


def _library_calls(file: Path, names: frozenset[str], package: str):
    """The calls in `file` of a name in `names` from `package`: (line, name)."""
    tree = _tree(file)
    aliases = _aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dotted = _dotted(node.func, aliases)
            name = dotted.rsplit(".", 1)[-1]
            if dotted.startswith(f"{package}.") and name in names:
                yield node.lineno, name


# the `_Geom` classes and the mesher; a `Point` is a coordinate, not a geometry
GEOMETRY = _subclasses(SRC / "geoms", "_Geom") | {"Mesher"}


def _geometry(tests: Path) -> list[str]:
    """Rule 3: a geometry or a `Mesher` built, or a `.create_mesh*` called, in a test file outside `geoms/` and `fem/mesher_test.py`."""
    issues = []
    for file in _test_files(tests):
        relative = file.relative_to(tests)
        if relative.parts[0] == "geoms" or relative.as_posix() == "fem/mesher_test.py":
            continue
        found = list(_library_calls(file, GEOMETRY, "easyfea"))
        found += [
            (node.lineno, node.func.attr)
            for node in ast.walk(_tree(file))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("create_mesh")
        ]
        issues += [_at(tests, file, line, name) for line, name in sorted(found)]
    return issues


# the `_Simu` classes of the library
SIMULATION = _subclasses(SRC / "simulations", "_Simu") | {"_Simu"}


def _simulations(tests: Path) -> list[str]:
    """Rule 4: a simulation built in a test file, of a library class or of a class the file derives from one."""
    issues = []
    for file in _test_files(tests):
        tree = _tree(file)
        aliases = _aliases(tree)
        bases = {
            node.name: {_dotted(b, aliases).rsplit(".", 1)[-1] for b in node.bases}
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
        }
        local: set[str] = set()
        while (
            grown := {c for c, b in bases.items() if b & (SIMULATION | local)} - local
        ):
            local |= grown
        found = list(_library_calls(file, SIMULATION, "easyfea.simulations"))
        found += [
            (node.lineno, node.func.id)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in local
        ]
        issues += [_at(tests, file, line, name) for line, name in sorted(found)]
    return issues


def _imported(tests: Path, file: Path, node: ast.stmt) -> list[Path]:
    """The modules or packages under `tests/` that an import reaches."""
    if isinstance(node, ast.Import):
        modules = [alias.name.split(".") for alias in node.names]
        return [tests.parent.joinpath(*m) for m in modules if m[0] == tests.name]
    if not isinstance(node, ast.ImportFrom):
        return []
    parts = (node.module or "").split(".") if node.module else []
    if node.level:
        base = file.parents[node.level - 1]
    elif parts[:1] == [tests.name]:
        base = tests.parent
    else:
        return []
    module = base.joinpath(*parts)
    targets = (
        module / alias.name
        if (module / f"{alias.name}.py").exists() or (module / alias.name).is_dir()
        else module
        for alias in node.names
    )
    return list(dict.fromkeys(targets))


def _foreign_imports(tests: Path) -> list[str]:
    """Rule 5: an import, in `tests/`, of a module of a test package that is not the file's own or one it sits in."""
    issues = []
    for file in _python_files(tests):
        for node in ast.walk(_tree(file)):
            for target in _imported(tests, file, node):
                package = target if target.is_dir() else target.parent
                if not file.parent.is_relative_to(package):
                    what = target.relative_to(tests).as_posix()
                    issues.append(_at(tests, file, node.lineno, f"imports {what}"))
    return issues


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


def test_no_geometry_in_test_files():
    issues = _geometry(TESTS)
    assert not issues, f"\n{len(issues)} offenders\n" + "\n".join(issues)


def test_the_walk_reports_geometry(tmp_path):
    build = (
        "from easyfea import geoms\n"
        "from easyfea.geoms import Line as L\n"
        "\n"
        "\n"
        "def test_x(construct_mesh, Domain):\n"
        "    construct_mesh()\n"
        "    geoms.Point(0, 0)\n"
        "    Domain()\n"
        "    L().create_mesh_1d()\n"
        "    geoms.Circle()\n"
    )
    tests = _write(
        tmp_path,
        {
            "tests/a/x_test.py": "def test_x(construct_mesh):\n    construct_mesh()\n",
            "tests/a/y_test.py": build,
            "tests/a/conftest.py": build,
            "tests/geoms/domain_test.py": build,
            "tests/fem/mesher_test.py": build,
        },
    )
    assert _geometry(tests) == [
        "tests/a/y_test.py:9  Line",
        "tests/a/y_test.py:9  create_mesh_1d",
        "tests/a/y_test.py:10  Circle",
    ]


def test_no_simulation_in_test_files():
    issues = _simulations(TESTS)
    assert not issues, f"\n{len(issues)} offenders\n" + "\n".join(issues)


def test_the_walk_reports_simulations(tmp_path):
    build = (
        "from easyfea import models, simulations\n"
        "from easyfea.simulations import _Simu\n"
        "\n"
        "\n"
        "class Mine(_Simu): ...\n"
        "class Yours(Mine): ...\n"
        "\n"
        "\n"
        "def test_x(mesh):\n"
        "    models.scalar.Heat(1)\n"
        "    simulations.scalar.Heat(mesh, None)\n"
        "    Mine(mesh)\n"
        "    Yours(mesh)\n"
    )
    tests = _write(
        tmp_path,
        {
            "tests/a/x_test.py": "def test_x(heat):\n    heat.assemble()\n",
            "tests/a/y_test.py": build,
            "tests/a/conftest.py": build,
        },
    )
    assert _simulations(tests) == [
        "tests/a/y_test.py:11  Heat",
        "tests/a/y_test.py:12  Mine",
        "tests/a/y_test.py:13  Yours",
    ]


def test_no_import_of_another_test_package():
    issues = _foreign_imports(TESTS)
    assert not issues, f"\n{len(issues)} offenders\n" + "\n".join(issues)


def test_the_walk_reports_foreign_imports(tmp_path):
    tests = _write(
        tmp_path,
        {
            "tests/_checks.py": "",
            "tests/a/__init__.py": "",
            "tests/a/_builders.py": "",
            "tests/a/b/__init__.py": "",
            "tests/a/b/conftest.py": "",
            "tests/a/b/x_test.py": (
                "import os\n"
                "from tests._checks import rel_error\n"
                "from .. import _builders\n"
                "from tests.a._builders import mesh\n"
            ),
            "tests/c/y_test.py": (
                "from tests.a import _builders\n"
                "import tests.a.b.conftest\n"
                "from ..a.b.conftest import heat, beam\n"
            ),
        },
    )
    assert _foreign_imports(tests) == [
        "tests/c/y_test.py:1  imports a/_builders",
        "tests/c/y_test.py:2  imports a/b/conftest",
        "tests/c/y_test.py:3  imports a/b/conftest",
    ]
