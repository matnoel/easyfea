Contributors are welcome! **easyfea** is an emerging project and your ideas are
invaluable. Please keep our exchanges respectful and kind.

# Set up

1. Fork https://github.com/matnoel/easyfea on GitHub, then clone your fork.

2. Install [pixi](https://pixi.sh) and open the development environment:

   ```bash
   cd easyfea
   pixi shell
   ```

   The first time, this installs easyfea in editable mode with every tool needed to
   test, format and lint. Leave the shell with `exit`.

   In your IDE, select `.pixi/envs/default/bin/python` as the interpreter.

# Contribute

Inside `pixi shell`:

```bash
git checkout -b my_new_feature
# ... edit, then test
pytest
pixi run format              # the Lint check fails on unformatted code
git add ... && git commit -m "Update ..."
git push -u origin my_new_feature
```

Then open a pull request at https://github.com/YOURNAME/easyfea.

# Update your copy of the main base of your patch

1. To update the **main** of your fork to the same state as the **main** of the
   **easyfea** repository:

   - inform your local git repository once of the existence of the remote repository:
     `git remote add upstream https://github.com/matnoel/easyfea`
   - make sure you're on the right branch: `git checkout main`
   - **rebase** your current branch on top of the matnoel/easyfea **main**:
     `git pull --rebase upstream main`

2. To update a branch with patches onto the updated **main** branch:

   - `git checkout my_new_feature`
   - `git rebase main`, this may generate rebase/merge-conflicts you should resolve now.
     If you get lost, you can always use `git rebase --abort` to abort the rebase
     attempt.
   - after a rebase of a branch with commits which was already pushed to a remote, you
     have to force-push: `git push --force`

# Running tests

Inside `pixi shell`:

```bash
pytest                       # whole suite, in parallel
pytest -n0 tests/fem/...     # one file, serially (e.g. under a debugger)
pytest --cov                 # with branch coverage; fails below `fail_under` (pyproject.toml)
pixi run test-mpi            # the `@pytest.mark.mpi` tests, on 3 ranks (Linux, macOS)
pixi run lint                # the checks of the Lint job
```

Plain `pytest` skips the MPI tests: `pixi run test-mpi` runs them. A name that has both
serial and parallel behaviours keeps one test, marked `@pytest.mark.mpi(serial=True)`:
it also runs under plain `pytest`, and guards its parallel subtests with `mpi.SIZE > 1`.
The environment brings PETSc prebuilt with MPI, except on Windows.

# Writing tests

## What gets a test

Every name a user can reach: what a package `__init__` imports, what a public submodule
it imports defines (e.g. `io.gmsh.load_mesh`), and all their methods and properties,
`_single` ones included.

Everything else (`__private` names, helpers no package exports) is internal. It gets no
test of its own: it is tested through the names that use it. A plumbing module that is a
pure value object (`simulations/_state.py`, `_iterations.py`) may have its own mirrored
test file: checking it directly costs milliseconds, checking it through `_Simu` costs a
simulation per case.

## Rules

1. **One test per name.** The test file mirrors the module that defines the name, and
   the name has exactly one test, called after it:

   ```python
   # src/easyfea/fem/_mesh.py  ->  tests/fem/mesh_test.py
   def test_Mesh_area(construct_mesh, subtests): ...
   ```

   Use `test_<function>`, or `test_<Class>_<member>` for a method or a property, the
   class and the member spelled as written in the source: CamelCase and a leading `_`
   stay (`test_GroupElem_nodes` for `GroupElem.nodes`, `test__Simu__set_dofs_values` for
   `_Simu._set_dofs_values`). No `_behaviour` suffix and no second test on the same
   name. A method several classes inherit is tested once, in its defining module's file.
   A member a simulation overrides is tested in that simulation's file
   (`test_Heat_assemble` in `tests/simulations/scalar/heat_test.py`).

   A behaviour belongs to the test of the member it exercises. The class's own test
   covers only what constructing it does, and what the constructor's arguments make is
   construction (what `Custom`'s fields and terms assemble to is a subtest of
   `test_Custom`); it never collects its members' behaviours:

   ```python
   def test_Custom(...): ...            # construction, what __init__ and its arguments make
   def test_Custom_get_field(...): ...  # every get_field behaviour, as subtests
   def test__Simu_solve(...): ...       # every solve behaviour, as subtests
   ```

2. **Behaviours are subtests inside that test.** Set up once, then give each behaviour
   its own `with subtests.test(...)` block. Each block passes or fails on its own, so
   one failure never hides the others:

   ```python
   def test_Mesh_area(construct_mesh, subtests):
       for elem_type in ElemType.get_list_elem_type(2):
           mesh = construct_mesh(elem_type, num_cells=(3, 2))
           with subtests.test("fills the rectangle", elem_type=elem_type):
               assert mesh.area == pytest.approx(6)
           free = construct_mesh(elem_type, num_cells=(3, 2), is_organised=False)
           with subtests.test("is the same on a free mesh", elem_type=elem_type):
               assert free.area == pytest.approx(6)
   ```

   Reach for `parametrize` only when each case needs its own expensive setup.

   Looping over every element type costs time, so do it only where the result really
   depends on the element type:

   - `tests/fem`, when the value comes from element-specific code;
   - `tests/io` and `tests/viz`;
   - the boundary-condition methods of the simulations;
   - `Beam`.

   Anywhere else, one element type is enough.

3. **Test through the public API.** A test sees easyfea the way a user does: it builds
   its objects and checks its results with the names listed above, never with internal
   ones. Assert on `simu.assemble()` or `mesh.area`, not on a `__private` attribute;
   import from `easyfea.fem`, not from `easyfea.fem._mesh`. Then refactoring the
   internals never breaks a test. If a check seems to need an internal name, either that
   name deserves to be public, or another public result can be checked instead.

4. **Check exact values, without solving.** Compare to a result known in closed form (a
   bar in tension, a linear heat slab), or to the assembled system (`Assembly`). When a
   test needs a solution, set it with `_set_dofs_values` rather than calling `Solve`.
   Solve only when the solve itself is under test (`Solve`, `SolverType`,
   `Solver_Set_*`, `DIC.solve`, …), on at most 4 elements, or for a `Beam` closed form.
   Full simulations are covered by the examples, which the documentation build runs.

5. **Plots only in `tests/viz/`.**

6. **Fixtures, not helpers.** A `*_test.py` defines only `test_*` functions: no helper
   function, no class. Meshes and simulations are fixtures in a `conftest.py`:

   - **Meshes** come from the session fixture
     `construct_mesh(*elem_types, num_cells=1, is_organised=True)`. The cells are unit
     (segment, square, cube) and the dimension comes from the element type; `num_cells`
     is an int or one count per direction; several types give side-by-side blocks, one
     group each; `is_organised=False` is gmsh's free mesh. Every call returns a copy, so
     a test may edit its mesh.

   - **A shape `construct_mesh` doesn't make** (hole, inclusion, crack, cylinder) is a
     fixture named after the shape, coarse, in the `conftest.py` of its user, or in
     `tests/conftest.py` once two packages share it. Build it once, return a copy:

     ```python
     @functools.cache
     def _plate_with_hole() -> Mesh:
         contour = Domain((0, 0), (4, 4), 1)
         return contour.create_mesh_2d([Circle((2, 2), 1, 1)])


     @pytest.fixture
     def plate_with_hole() -> Mesh:
         return _plate_with_hole().copy()
     ```

     A test file builds no geometry or mesher: only `tests/geoms/` and
     `tests/fem/mesher_test.py` do, because the geometry is under test.

   - **Simulations** are built in the `conftest.py` of the package that mirrors them
     (the heat one in `tests/simulations/scalar/`), on `construct_mesh`, never in a test
     file. A package that only needs *a* simulation (`io` to save it, `viz` to draw it)
     builds its own small one:

     ```python
     @pytest.fixture
     def heat(construct_mesh) -> simulations.scalar.Heat:
         mesh = construct_mesh(ElemType.QUAD4, num_cells=(4, 2))
         return simulations.scalar.Heat(mesh, models.scalar.Heat(k=1.0))
     ```

   - **No import of another test package**: its fixtures reach a test by name, and its
     builders stay in it.

   - **Plain functions in `_checks.py`, fixtures in `conftest.py`.** A `_checks.py`
     holds plain functions that compute or assert and build no mesh and no simulation
     (`rel_error`, tangent checks, closed forms, the readers of a written file); a
     fixture goes in a `conftest.py`. A helper lives in the lowest `_checks.py` that all
     its callers can reach: it starts next to the tests that call it
     (`tests/io/_checks.py` for the file readers,
     `tests/simulations/mechanics/structural/_checks.py` for the beam closed forms) and
     moves up one level only when a second folder needs it. `tests/_checks.py` holds
     only what two top-level packages use (for example `rel_error`, `owned_nodes`). A
     `_checks.py` imports from a `_checks.py` above it, never from a sibling or a child.
     `tests/_ranks.py` holds the MPI children, which a child process imports.
