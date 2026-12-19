(concepts-parallel)=

# Parallel

A parallel run in EasyFEA is the same script with the mesh split between ranks.
{py:class}`~easyfea.fem.Mesher` builds the partition when the mesh is created under MPI,
each rank keeps its piece, and the solvers in {py:mod}`easyfea.solvers` solve on the
owned rows.

```{seealso}
- {ref}`howto-run-with-mpi`
- {ref}`howto-install-with-mpi`
```

## The 3x3 mesh on two ranks

The figure below is the mesh of {ref}`concepts-simulation`: nine nodes numbered
`3 6 2 / 7 8 5 / 0 4 1` from the top row, four QUAD4 elements. The Laplacian there has
value 0 on nodes `0 4 1` and 1.0 on nodes `3 6 2`. It is drawn here, not solved. Each
panel shows what one rank holds. Colours are by owner: blue is rank 0, orange is rank 1,
grey is a ghost element. A white node is a ghost node: the rank holds it, another rank
owns it.

```{eval-rst}
.. jupyter-execute:: scripts/parallel_partition.py
   :hide-code:
```

A two-rank probe of this mesh (`mpirun -n 2`) gives a split by rows. Rank 0 owns the
bottom elements 0 and 2 and the nodes `0 1 4 5 7 8`. It holds the top elements 1 and 3
as ghosts, and the nodes `2 3 6` as ghosts. Rank 1 owns the top elements 1 and 3 and the
nodes `2 3 6`. It holds the nodes `5 7 8` as ghosts and no ghost element: every element
touching one of its owned nodes is already its own.

## How assembly needs no exchange

The mesher gives a node to the lowest rank whose main dimension elements use it. A rank
then holds, as ghosts, every other element touching a node it owns. Rank 0 needs the two
top elements this way: they contribute to the rows of its owned nodes `5 7 8`.

Each rank integrates its owned and ghost elements and scatters each local block at the
dofs of its elements. Ghost rows get PETSc row id `-1` in `System.set_known`
(`easyfea/solvers/_system.py`), and the PETSc backend drops the `-1` rows. Each owned
row is therefore complete on the rank that owns it, and no assembly contribution is
exchanged between ranks.

After the solve, the solver copies each ghost value from its owner, so every rank holds
the full solution on the nodes it holds. The same script runs under `mpirun`: meshing
returns this rank's piece, and solving is collective. To see the whole simulation on one
rank, call `simu._gather()`: rank 0 gets the whole mesh and the current state, placed by
global id, and the other ranks keep their partition.
