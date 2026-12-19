(howto-install-with-mpi)=

# Install petsc4py

Install `petsc4py` (with `mpi4py` and an MPI) so that EasyFEA can run in parallel.

```{seealso}
- {doc}`run_with_mpi`
```

## With pixi (recommended)

[pixi](https://pixi.sh) installs prebuilt `petsc` (MUMPS and SuperLU_DIST included),
`petsc4py`, `mpi4py` and `openmpi` from conda-forge: nothing to compile, no system MPI,
and a single MPI by construction. In a clone of EasyFEA, the pixi environment has all of
it:

```bash
pixi shell
python -c "from petsc4py import PETSc; print(PETSc.Sys.getVersion())"
mpirun -n 4 python -m mpi4py my_simulation.py
```

`pixi shell` installs the environment on first use, then opens a shell in it; leave it
with `exit`.

Linux and macOS only: conda-forge has no PETSc build for Windows, use
[WSL2](https://petsc.org/release/install/windows/).

## With conda

The same packages, without pixi:

```bash
conda install -c conda-forge petsc petsc4py mpi4py openmpi
```

Take all of them from conda-forge: a conda PETSc with a pip `mpi4py` loads two MPI
libraries and fails at run time.

## Build from source

Use this where the site MPI is the one to use (a cluster, `module load openmpi`) or for
custom PETSc options. [`petsc`](https://pypi.org/project/petsc/) and
[`petsc4py`](https://pypi.org/project/petsc4py/) are published as source only, so both
are compiled during the install, a few minutes. They are built against the MPI installed
on the machine, which must provide `mpicc` and `mpifort`, and need a BLAS and LAPACK:

```bash
brew install open-mpi              # macOS
sudo apt install libopenmpi-dev libopenblas-dev liblapack-dev    # Debian, Ubuntu
module load openmpi                # cluster, where the site MPI is the one to use
```

```bash
python -m pip install mpi4py "cython<3.3" setuptools numpy
export PETSC_CONFIGURE_OPTIONS="--with-debugging=0 --download-mumps --download-scalapack --download-parmetis --download-metis --download-superlu_dist"
python -m pip install petsc
python -m pip install --no-build-isolation petsc4py
```

- `PETSC_CONFIGURE_OPTIONS` selects the external packages: here MUMPS and SuperLU_DIST,
  the two direct solvers that run in parallel. Without them only `cg` + `gamg` and
  PETSc's built-in LU are available. See
  {ref}`Tune the linear solver <howto-run-with-mpi-tune-solver>`.
- `petsc` and `petsc4py` are installed by two separate commands, and
  `--no-build-isolation` lets the second import the first to locate PETSc.
- `cython` is capped: `petsc4py` 3.25.4 does not compile with Cython >= 3.3.

To change the options afterwards, rebuild both with `--force-reinstall --no-cache-dir`,
otherwise pip reinstalls the wheel it built from the previous ones.

```{warning}
Install a single MPI. The wheels [`mpich`](https://pypi.org/project/mpich/) and [`openmpi`](https://pypi.org/project/openmpi/) provide `mpicc` and `mpirun` but no `mpifort`, so alongside a system MPI the build mixes both — `mpicc` from the wheel, `mpifort` from the system — and stops at `Error configuring SCALAPACK with CMake`. `mpi4py` needs no such wheel: it binds to the MPI found at run time.
```

## Check the installation

```bash
python -c "from petsc4py import PETSc; print(PETSc.Sys.getVersion())"
python -c "from petsc4py import PETSc; print([(p, PETSc.Sys.hasExternalPackage(p)) for p in ('mumps', 'superlu_dist')])"
```
