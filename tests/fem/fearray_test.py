# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import operator

import pytest
import numpy as np

from easyfea.fem import (
    FeArray,
    transpose,
    trace,
    det,
    inv,
    tensor_prod,
    norm,
    normalize,
)

from tests._checks import rel_error
from tests.fem._checks import (
    COLLIDING as N,
    TENSOR_SHAPES,
    colliding_fields,
    padded,
    random_field,
    random_plain,
    shape_of,
)

OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}

MATMUL = {
    "i,i": ("vector", "vector", "...i,...i->..."),
    "i,ij": ("vector", "matrix", "...i,...ij->...j"),
    "i,ijkl": ("vector", "tensor", "...i,...ijkl->...jkl"),
    "ij,j": ("matrix", "vector", "...ij,...j->...i"),
    "ij,jk": ("matrix", "matrix", "...ij,...jk->...ik"),
    "ij,jklm": ("matrix", "tensor", "...ij,...jklm->...iklm"),
    "ijkl,l": ("tensor", "vector", "...ijkl,...l->...ijk"),
    "ijkl,lm": ("tensor", "matrix", "...ijkl,...lm->...ijkm"),
    "ijkl,lmno": ("tensor", "tensor", "...ijkl,...lmno->...ijkmno"),
}

DDOT = {
    "ij,ij": ("matrix", "matrix", "...ij,...ij->..."),
    "ij,ijkl": ("matrix", "tensor", "...ij,...ijkl->...kl"),
    "ijkl,kl": ("tensor", "matrix", "...ijkl,...kl->...ij"),
    "ijkl,klmn": ("tensor", "tensor", "...ijkl,...klmn->...ijmn"),
}

# (value, tensor shape, accepted, meaning): value "" is a float, "fe:..." a FeArray;
# meaning "full" (constant or already per point), "e" per element, "q" per point (the hole), None ill-formed
S, V, M = "", "n", "n, n"
CASES = [
    ("", S, True, "full"),
    ("Ne", S, True, "e"),
    ("Ne, Nq", S, True, "full"),
    ("fe:Ne, Nq", S, True, "full"),
    ("Nq", S, False, "q"),
    ("Ne, 1", S, False, "full"),
    ("1, Nq", S, False, "full"),
    ("Ne, Nq + 2", S, False, None),
    ("Ne + 1", S, False, None),
    ("n", S, False, None),
    ("Ne, Nq, n", S, False, None),
    ("fe:Ne, 1", S, False, "full"),
    ("fe:Ne, Nq, n", S, False, None),
    ("n", V, True, "full"),
    ("Ne, n", V, True, "e"),
    ("Ne, Nq, n", V, True, "full"),
    ("fe:Ne, Nq, n", V, True, "full"),
    ("", V, False, None),
    ("Ne, Nq", V, False, None),
    ("Nq, n", V, False, "q"),
    ("n + 1", V, False, None),
    ("n, n", M, True, "full"),
    ("Ne, n, n", M, True, "e"),
    ("Ne, Nq, n, n", M, True, "full"),
    ("fe:Ne, Nq, n, n", M, True, "full"),
    ("Ne", M, False, None),
    ("n", M, False, None),
    ("Nq, n, n", M, False, "q"),
    ("Ne, 1, n, n", M, False, "full"),
    ("Ne, n, n + 1", M, False, None),
    ("fe:1, 1, n, n", M, False, "full"),
]

SIZES = {
    "regular": (5, 4, 3),
    "Ne==Nq": (4, 4, 3),
    "Nq==n": (5, 3, 3),
    "Ne==Nq==n": (3, 3, 3),
    "Ne==1": (1, 4, 3),
    "Nq==1": (5, 1, 3),
}

MATRICES = {
    "1x1": np.ones((1, 1)) * 3,
    "eye": np.eye(3),
    "(10, 3, 3)": np.eye(3)[np.newaxis].repeat(10, axis=0),
    "fe 1x1": FeArray.asfearray(np.random.default_rng(1).random((10, 4, 1, 1)) + 1),
    "fe 2x2": FeArray.asfearray(
        np.random.default_rng(2).random((10, 4, 2, 2)) + 2 * np.eye(2)
    ),
    "fe 3x3": FeArray.asfearray(
        np.random.default_rng(3).random((10, 4, 3, 3)) + 3 * np.eye(3)
    ),
    "fe 5x5": FeArray.asfearray(
        np.random.default_rng(4).random((10, 4, 3, 5, 5)) + 5 * np.eye(5)
    ),
}


def test_FeArray(subtests):
    scalar, vector, matrix = colliding_fields()

    with subtests.test("needs the two fe axes"):
        assert FeArray(np.ones((2, 3))).shape == (2, 3)
        for value in [0, [0], np.ones(3)]:
            with pytest.raises(ValueError):
                FeArray(value)

    for symbol, op in OPERATORS.items():
        for left in TENSOR_SHAPES:
            for right in TENSOR_SHAPES:
                with subtests.test(
                    "elementwise operators pad the field ranks, a plain array is a "
                    "constant tensor",
                    op=symbol,
                    left=left,
                    right=right,
                ):
                    a, b = random_field(left), random_plain(right)
                    rank = max(a._ndim, b.ndim)

                    for res, expected in [
                        (op(a, b), op(padded(a, rank), b)),
                        (op(b, a), op(b, padded(a, rank))),
                    ]:
                        assert isinstance(res, FeArray)
                        assert rel_error(res, expected) < 1e-12

    with subtests.test("a plain array is always a constant tensor"):
        scalar_field = FeArray.asfearray(np.ones((4, 3)))
        plain = np.full((4, 3), 2.0)

        assert (scalar_field * plain).shape == (4, 3, 4, 3)
        assert (scalar_field * FeArray.asfearray(plain)).shape == (4, 3)

        assert (scalar_field * np.ones(6)).shape == (4, 3, 6)
        assert (scalar_field * np.ones((6, 6))).shape == (4, 3, 6, 6)
        assert (scalar_field * 2.0).shape == (4, 3)

    with subtests.test("a field is never re-read from a shape coincidence"):
        # ne == nq == N, so numpy alone would read these elementwise; the field reading wins
        assert (scalar * np.ones(N)).shape == (N, N, N)
        assert (scalar * np.ones((N, N))).shape == (N, N, N, N)
        assert (scalar * matrix).shape == (N, N, N, N)
        expected = np.asarray(matrix) * np.asarray(scalar)[..., None, None]
        assert rel_error(scalar * matrix, expected) < 1e-12

    with subtests.test("the rank rule holds even when every dimension collides"):
        # a constant (N, N) tensor is shaped exactly like the scalar field and is still constant
        expected = np.asarray(scalar)[..., None, None] * np.ones((N, N))
        assert rel_error(scalar * np.ones((N, N)), expected) < 1e-12
        # and saying "field" gives the elementwise answer instead
        assert (scalar * FeArray.asfearray(np.asarray(scalar))).shape == scalar.shape
        assert (vector * FeArray.asfearray(np.asarray(vector))).shape == vector.shape

    with subtests.test("dispatched reductions read the axis too"):
        assert not isinstance(np.mean(vector, 1), FeArray)
        assert not isinstance(np.sum(vector, axis=0), FeArray)
        assert isinstance(np.sum(matrix, axis=-1), FeArray)

    with subtests.test("the type survives exactly where the fe axes do"):
        for kept in [
            np.einsum("...i,...i->...", vector, vector),
            np.where(scalar > 0.5, scalar, 0.0),
            np.linalg.solve(matrix + N * np.eye(N), vector[..., None]),
            np.concatenate([vector, vector], axis=-1),
            np.maximum(matrix, vector),
            matrix > scalar,
            matrix.T,
        ]:
            assert isinstance(kept, FeArray), np.shape(kept)
        for dropped in [
            np.reshape(matrix, (N * N, N, N)),
            np.ravel(vector),
            vector.integrate(),
        ]:
            assert not isinstance(dropped, FeArray), np.shape(dropped)

    with subtests.test("a broadcast constant keeps its type against a mesh field"):
        const = FeArray.broadcast(np.eye(3), 7, 2, tensor_shape=(3, 3))
        mesh = FeArray.asfearray(np.ones((7, 2, 3, 3)))

        assert isinstance(const @ mesh, FeArray)
        assert (const @ mesh).shape == (7, 2, 3, 3)
        # but reshaping one out of field-land must not be undone
        assert not isinstance(np.reshape(const, (14, 3, 3)), FeArray)

    with subtests.test("out and where do not recurse"):
        got = np.zeros_like(matrix)
        np.multiply(matrix, scalar, out=got)
        expected = np.asarray(matrix) * np.asarray(scalar)[:, :, None, None]
        assert rel_error(got, expected) < 1e-12

        safe = np.divide(1.0, scalar, out=np.zeros_like(scalar), where=scalar > 0.5)
        assert isinstance(safe, FeArray) and safe.shape == (N, N)

    with subtests.test("reflected operands agree"):
        assert rel_error(np.eye(N) * matrix, matrix * np.eye(N)) < 1e-12
        assert rel_error(2.0 * scalar, scalar * 2.0) < 1e-12

    with subtests.test("an integer on a fe axis gives a plain array"):
        # sig[:, 0] or sig[e, 0] is no longer laid out (ne, nq, ...)
        sig = FeArray.asfearray(np.arange(48.0).reshape(4, 3, 2, 2))
        mask = np.asarray(sig[:, :, 0, 0]) > 20

        for consumed in [sig[0], sig[:, 0], sig[1, 2], sig[..., 0, :, :], sig[np.int64(0)], sig[mask], sig[:, None], sig[None]]:  # fmt: skip
            assert type(consumed) is np.ndarray, np.shape(consumed)
        for kept in [
            sig[:, :, 0],
            sig[..., 0, 1],
            sig[[0, 2]],
            sig[1:3],
            sig[mask[:, 0]],
            sig[:, :, None],
            sig[..., None],
        ]:
            assert isinstance(kept, FeArray), np.shape(kept)

    for name, (left, right, subscripts) in MATMUL.items():
        with subtests.test("matmul contracts the inner index", subscripts=name):
            a, b = random_field(left), random_field(right)

            res = a @ b

            assert isinstance(res, FeArray)
            assert rel_error(res, np.einsum(subscripts, a, b)) < 1e-12

    for nq in [4, 3]:
        with subtests.test("matmul applies a plain matrix at every point", Nq=nq):
            rng = np.random.default_rng(0)
            R = rng.random((3, 3))
            u = FeArray.asfearray(rng.random((5, nq, 3)))
            M = FeArray.asfearray(rng.random((5, nq, 3, 3)))

            Ru = R @ u
            assert isinstance(Ru, FeArray) and Ru.shape == (5, nq, 3)
            assert rel_error(Ru, np.einsum("ij,eqj->eqi", R, np.asarray(u))) < 1e-12
            expected = np.einsum("ij,eqjk->eqik", R, np.asarray(M))
            assert rel_error(R @ M, expected) < 1e-12
            assert rel_error(u @ R, np.einsum("eqi,ij->eqj", np.asarray(u), R)) < 1e-12

    with subtests.test("matmul rejects a non-array"):
        with pytest.raises(TypeError):
            random_field("vector") @ [1.0, 2.0, 3.0]


def test_FeArray__shape(subtests):
    with subtests.test("is the tensor shape"):
        assert random_field("scalar")._shape == ()
        assert random_field("matrix")._shape == (3, 3)


def test_FeArray__ndim(subtests):
    with subtests.test("is the tensor rank"):
        assert [random_field(t)._ndim for t in TENSOR_SHAPES] == [0, 1, 2, 4]
    with subtests.test("reports a view that lost the fe axes"):
        with pytest.raises(ValueError, match="lost the leading"):
            np.ones(3).view(FeArray)._ndim


def test_FeArray__align(subtests):
    scalar, vector, matrix = colliding_fields()

    with subtests.test("pads field ranks and right-aligns constants"):
        assert FeArray._align((matrix, matrix)) == (matrix, matrix)
        aligned = FeArray._align((scalar, vector, np.eye(N)))
        assert [np.shape(op) for op in aligned] == [(N, N, 1, 1), (N, N, 1, N), (N, N)]
    with subtests.test("by value, not just shape: the vector scales each matrix row"):
        expected = np.asarray(matrix) * np.asarray(vector)[:, :, None, :]
        assert rel_error(matrix * vector, expected) < 1e-12


def test_FeArray__lift_plain(subtests):
    with subtests.test("holds plain operands at every point"):
        vector = random_field("vector")
        plain = random_plain("matrix")

        assert FeArray._lift_plain((vector, 2.0)) is None
        assert FeArray._lift_plain((plain, plain)) is None

        lifted, kept = FeArray._lift_plain((plain, vector))
        assert kept is vector
        assert lifted.shape == (5, 4, 3, 3)
        assert np.array_equal(np.asarray(lifted)[2, 1], plain)


def test_FeArray_T(subtests):
    with subtests.test("reverses the tensor axes"):
        scalar, vector, matrix, tensor = (random_field(t) for t in TENSOR_SHAPES)

        assert np.array_equal(scalar.T, scalar)
        assert np.array_equal(vector.T, vector)
        assert np.array_equal(matrix.T, np.asarray(matrix).transpose((0, 1, 3, 2)))
        assert np.array_equal(
            tensor.T, np.asarray(tensor).transpose((0, 1, 5, 4, 3, 2))
        )


def test_FeArray__get_dot_subscript(subtests):
    with subtests.test("contracts the last index with the first"):
        assert FeArray._get_dot_subscript(1, 1) == "...i,...i->..."
        assert FeArray._get_dot_subscript(2, 2) == "...ij,...jk->...ik"
        assert FeArray._get_dot_subscript(4, 1) == "...ijkl,...l->...ijk"


def test_FeArray__get_ddot_subscript(subtests):
    with subtests.test("contracts the last two indices"):
        assert FeArray._get_ddot_subscript(2, 2) == "...ij,...ij->..."
        assert FeArray._get_ddot_subscript(2, 4) == "...ij,...ijkl->...kl"
        assert FeArray._get_ddot_subscript(4, 2) == "...ijkl,...kl->...ij"


def test_FeArray_dot(subtests):
    for name, (left, right, subscripts) in MATMUL.items():
        with subtests.test("contracts the inner index", subscripts=name):
            a, b = random_field(left), random_field(right)

            assert rel_error(a.dot(b), np.einsum(subscripts, a, b)) < 1e-12
        with subtests.test("holds a plain operand constant", subscripts=name):
            a, b = random_field(left), random_plain(right)

            expected = np.einsum(subscripts, a, np.broadcast_to(b, (5, 4, *b.shape)))
            assert rel_error(a.dot(b), expected) < 1e-12
    with subtests.test("needs two tensors"):
        for a, b in [
            (random_field("scalar"), random_field("vector")),
            (random_field("vector"), random_field("scalar")),
        ]:
            with pytest.raises(ValueError):
                a.dot(b)
        with pytest.raises(TypeError):
            random_field("vector").dot([1.0, 2.0, 3.0])


def test_FeArray_ddot(subtests):
    for name, (left, right, subscripts) in DDOT.items():
        with subtests.test("contracts the two inner indices", subscripts=name):
            a, b = random_field(left), random_field(right)
            plain = random_plain(right)

            assert rel_error(a.ddot(b), np.einsum(subscripts, a, b)) < 1e-12
            expected = np.einsum(subscripts, a, np.broadcast_to(plain, b.shape))
            assert rel_error(a.ddot(plain), expected) < 1e-12
    for left, right in [
        ("vector", "matrix"),
        ("matrix", "vector"),
        ("tensor", "vector"),
    ]:
        with subtests.test("needs two matrices at least", left=left, right=right):
            with pytest.raises(ValueError):
                random_field(left).ddot(random_field(right))


def test_FeArray__make_reducer(subtests):
    with subtests.test("keeps the type over tensor axes only"):
        # with ne == nq == tensor width every reduction looks like a field: only the axis says
        _, vector, matrix = colliding_fields()

        assert isinstance(vector.sum(axis=-1), FeArray)
        assert isinstance(matrix.max(axis=(2, 3)), FeArray)
        assert not isinstance(vector.sum(axis=0), FeArray)
        assert not isinstance(vector.mean(axis=1), FeArray)
        assert not isinstance(vector.sum(), FeArray)
        assert not isinstance(vector.ravel(), FeArray)


def test_FeArray_reshape(subtests):
    with subtests.test("keeps the type with the fe axes"):
        matrix = random_field("matrix")

        assert isinstance(matrix.reshape(5, 4, 9), FeArray)
        assert not isinstance(matrix.reshape(20, 3, 3), FeArray)


def test_FeArray_integrate(subtests):
    with subtests.test("sums over the quadrature points"):
        values = FeArray.asfearray(np.arange(24.0).reshape(2, 3, 4))

        res = values.integrate()

        assert type(res) is np.ndarray
        assert np.array_equal(res, np.asarray(values).sum(axis=1))


def test_FeArray__get_idx(subtests):
    with subtests.test("spans elements, points and the given tensor indices"):
        matrix = FeArray.zeros(5, 4, 3, 3)

        idx = matrix._get_idx(np.array([0, 2]), np.array([1]))

        assert [i.shape for i in idx] == [
            (5, 1, 1, 1),
            (1, 4, 1, 1),
            (1, 1, 2, 1),
            (1, 1, 1, 1),
        ]


def test_FeArray__assemble(subtests):
    with subtests.test("writes the block at every point"):
        matrix = FeArray.zeros(5, 4, 3, 3)

        matrix._assemble(np.array([0, 2]), np.array([1, 2]), value=1.0)

        expected = np.zeros((3, 3))
        expected[np.ix_([0, 2], [1, 2])] = 1.0
        assert np.array_equal(
            np.asarray(matrix), np.broadcast_to(expected, (5, 4, 3, 3))
        )


def test_FeArray_asfearray(subtests):
    with subtests.test("views without copying"):
        values = np.ones((2, 3, 3))

        res = FeArray.asfearray(values)

        assert isinstance(res, FeArray) and np.shares_memory(res, values)
        assert isinstance(FeArray.asfearray([[1.0, 2.0]]), FeArray)
    with subtests.test("rejects an array without fe axes"):
        with pytest.raises(ValueError, match="no \\(ne, nq\\) axes"):
            FeArray.asfearray(np.ones(N))


def test_FeArray_from_quadrature_values(subtests):
    with subtests.test("repeats the reference values over the elements"):
        value_q = np.arange(6.0).reshape(3, 2)

        res = FeArray.from_quadrature_values(value_q, 4)

        assert res.shape == (4, 3, 2) and not res.flags.writeable
        assert all(np.array_equal(res[e], value_q) for e in range(4))


def test_FeArray_from_element_values(subtests):
    with subtests.test("repeats the element values over the points"):
        value_e = np.arange(6.0).reshape(3, 2)

        res = FeArray.from_element_values(value_e, 4)

        assert res.shape == (3, 4, 2) and not res.flags.writeable
        assert all(np.array_equal(np.asarray(res)[:, p], value_e) for p in range(4))


def test_FeArray_broadcast(subtests):
    for spec, tensor, accepted, meaning in CASES:
        for size_name, sizes in SIZES.items():
            # a rejected value may become valid where sizes coincide; it must then be right
            with subtests.test(
                "is right or raises", value=f"{spec}|{tensor}", sizes=size_name
            ):
                ne, nq, n = sizes
                if meaning == "q" and ne == nq:
                    continue  # (Nq, ...) at Ne == Nq reads per element: the accepted hole
                shape = shape_of(spec.removeprefix("fe:"), ne, nq, n)
                # distinct values, so a misread axis cannot pass for the right one
                value = (
                    np.arange(1.0, np.prod(shape) + 1).reshape(shape) if shape else 2.0
                )
                if spec.startswith("fe:"):
                    value = FeArray.asfearray(value)
                t = shape_of(tensor, ne, nq, n)

                try:
                    res = FeArray.broadcast(value, ne, nq, tensor_shape=t)
                except ValueError:
                    assert not accepted, f"{spec} raised at {sizes}"
                    continue
                assert accepted or sizes != SIZES["regular"], f"{spec} accepted"

                assert isinstance(res, FeArray) or (
                    isinstance(res, float) and shape == t == ()
                )
                assert np.shape(res) in [(), (ne, nq, *t)]
                if meaning is not None:
                    v = np.asarray(value)
                    v = (
                        v[:, None]
                        if meaning == "e"
                        else v[None]
                        if meaning == "q"
                        else v
                    )
                    expected = np.broadcast_to(v, (ne, nq, *t))
                    assert np.array_equal(
                        np.broadcast_to(np.asarray(res), (ne, nq, *t)), expected
                    )
    with subtests.test("holds a constant as a read-only view"):
        C = np.eye(3)
        C_e_q = FeArray.broadcast(C, 5, 4, tensor_shape=(3, 3))
        assert not C_e_q.flags.writeable
        assert np.shares_memory(C_e_q, C)
    with subtests.test("requires the tensor shape"):
        with pytest.raises(TypeError):
            FeArray.broadcast(np.ones(5), 5, 4)  # type: ignore [call-arg]


def test_FeArray_broadcast_coef(subtests):
    with subtests.test("a scalar stays a float"):
        coef = FeArray.broadcast_coef(2, 5, 4)
        assert coef == 2.0 and isinstance(coef, float)
    with subtests.test("a per-element value is held at every point"):
        coef = FeArray.broadcast_coef(np.arange(5.0), 5, 4)
        assert isinstance(coef, FeArray) and coef.shape == (5, 4)
        assert np.array_equal(np.asarray(coef)[:, 2], np.arange(5.0))
    with subtests.test("any other shape raises"):
        with pytest.raises(ValueError):
            FeArray.broadcast_coef(np.zeros(6), 5, 4)


def test_FeArray_zeros(subtests):
    with subtests.test("takes the shape either way"):
        a, b = FeArray.zeros(2, 3, 4), FeArray.zeros((2, 3, 4))

        assert isinstance(a, FeArray) and a.shape == b.shape == (2, 3, 4)
        assert FeArray.zeros(2, 3, dtype=int).dtype.kind == "i"
    with subtests.test("is zero"):
        assert not np.any(FeArray.zeros(2, 3))


def test_FeArray_ones(subtests):
    with subtests.test("takes the shape either way"):
        a, b = FeArray.ones(2, 3, 4), FeArray.ones((2, 3, 4))

        assert isinstance(a, FeArray) and a.shape == b.shape == (2, 3, 4)
        assert FeArray.ones(2, 3, dtype=int).dtype.kind == "i"
    with subtests.test("is one"):
        assert np.all(FeArray.ones(2, 3) == 1)


def test_transpose(subtests):
    for name, mat in MATRICES.items():
        with subtests.test("swaps the last two axes", mat=name):
            res = transpose(mat)

            assert np.array_equal(res, np.swapaxes(mat, -1, -2))
            assert isinstance(res, FeArray) == isinstance(mat, FeArray)


def test_trace(subtests):
    for name, mat in MATRICES.items():
        with subtests.test("sums the diagonal", mat=name):
            res = trace(mat)

            assert rel_error(res, np.trace(mat, axis1=-2, axis2=-1)) < 1e-12
            assert isinstance(res, FeArray) == isinstance(mat, FeArray)


def test_det(subtests):
    for name, mat in MATRICES.items():
        with subtests.test("matches numpy", mat=name):
            res = det(mat)

            assert rel_error(res, np.linalg.det(mat)) < 1e-12
            assert isinstance(res, FeArray) == isinstance(mat, FeArray)


def test_inv(subtests):
    for name, mat in MATRICES.items():
        with subtests.test("times the matrix is the identity", mat=name):
            res = inv(mat)

            identity = np.broadcast_to(np.eye(mat.shape[-1]), mat.shape)
            assert rel_error(np.asarray(mat) @ np.asarray(res), identity) < 1e-12
            assert isinstance(res, FeArray) == isinstance(mat, FeArray)
    with subtests.test("rejects a non-square matrix"):
        with pytest.raises(AssertionError):
            inv(np.ones((2, 3)))


def test_tensor_prod(subtests):
    with subtests.test("of vectors is the outer product"):
        a, b = random_field("vector"), random_field("vector")

        res = tensor_prod(a, b)

        assert isinstance(res, FeArray)
        assert rel_error(res, np.einsum("...i,...j->...ij", a, b)) < 1e-12
        assert np.array_equal(
            tensor_prod(np.ones(3), np.arange(3.0)), np.ones((3, 1)) * np.arange(3.0)
        )
    with subtests.test("of matrices is the fourth order product"):
        A, B = random_field("matrix"), random_field("matrix")

        res = tensor_prod(A, B)

        assert rel_error(res, np.einsum("...ij,...kl->...ijkl", A, B)) < 1e-12
    with subtests.test("symmetric of identities maps a symmetric matrix to itself"):
        # (I ⊗ₛ I) : S = S for S symmetric
        eye = np.eye(3)
        S = random_plain("matrix")
        S = S + S.T

        identity = tensor_prod(eye, eye, symmetric=True)

        assert rel_error(np.einsum("ijkl,kl->ij", identity, S), S) < 1e-12
    for nq in [4, 3]:
        with subtests.test("with a plain operand", Nq=nq):
            rng = np.random.default_rng(0)
            a = rng.random(3)
            u = FeArray.asfearray(rng.random((5, nq, 3)))

            au = tensor_prod(a, u)
            assert isinstance(au, FeArray) and au.shape == (5, nq, 3, 3)
            assert rel_error(au, np.einsum("i,eqj->eqij", a, np.asarray(u))) < 1e-12
            expected = np.einsum("eqi,j->eqij", np.asarray(u), a)
            assert rel_error(tensor_prod(u, a), expected) < 1e-12
    with subtests.test("rejects mismatched operands"):
        with pytest.raises(AssertionError):
            tensor_prod(random_field("vector"), random_field("matrix"))
        with pytest.raises(AssertionError):
            tensor_prod(np.ones(3), np.ones(4))
        with pytest.raises(AssertionError):
            tensor_prod(random_field("tensor"), random_field("tensor"))


def test_norm(subtests):
    with subtests.test("reduces over tensor axes only"):
        rng = np.random.default_rng(0)
        for t in [(), (3,), (3, 3), (2, 2, 2, 2)]:
            x = FeArray.asfearray(rng.random((5, 4, *t)))
            res = norm(x)
            assert isinstance(res, FeArray) and res.shape == (5, 4), t
            expected = np.sqrt((np.asarray(x) ** 2).reshape(5, 4, -1).sum(-1))
            assert rel_error(res, expected) < 1e-12
        scalar = FeArray.asfearray(-rng.random((5, 4)))
        assert rel_error(norm(scalar, ord=2), np.abs(np.asarray(scalar))) < 1e-12
    with subtests.test("passes ord and axis to numpy"):
        vector, matrix = random_field("vector"), random_field("matrix")

        expected = np.abs(np.asarray(vector)).sum(-1)
        assert rel_error(norm(vector, ord=1), expected) < 1e-12
        expected = np.linalg.norm(np.asarray(matrix), ord=np.inf, axis=(-2, -1))
        assert rel_error(norm(matrix, ord=np.inf), expected) < 1e-12
        expected = np.linalg.norm(np.asarray(vector), axis=-1)
        assert rel_error(norm(np.asarray(vector), axis=-1), expected) < 1e-12


def test_normalize(subtests):
    with subtests.test("gives unit slices and leaves zeros"):
        vector = random_field("vector")
        vector[0, 0] = 0.0

        res = normalize(vector)

        assert isinstance(res, FeArray)
        norms = np.linalg.norm(np.asarray(res), axis=-1)
        assert np.array_equal(np.asarray(res)[0, 0], np.zeros(3))
        assert rel_error(norms.ravel()[1:], 1.0) < 1e-12
        expected = np.array([[0.6, 0.8]])
        assert rel_error(normalize(np.array([[3.0, 4.0]]), axis=-1), expected) < 1e-12
