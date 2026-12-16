# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Kelvin–Mandel notation: ``[xx, yy, zz, √2 yz, √2 xz, √2 xy]``, the only internal one; Voigt at input only."""

from functools import lru_cache

import numpy as np

from ._fearray import FeArray, det, norm, tensor_prod, trace
from ..utilities import Tic, _types

ORDER = ("xx", "yy", "zz", "yz", "xz", "xy")
"""Component names, in Kelvin–Mandel order."""

INDEX = {name: i for i, name in enumerate(ORDER)}
"""Component name → index in the (6,) Kelvin vector."""

IDX = {1: np.array([0]), 2: np.array([0, 1, 5]), 3: np.arange(6)}
"""Indices of the (6,) Kelvin vector kept in each dimension."""

VTK_ORDER = np.array([0, 1, 2, 5, 3, 4])
"""Reorders a (6,) Kelvin vector to VTK's ``[xx, yy, zz, xy, yz, xz]``."""

R2 = np.sqrt(2)
"""Kelvin–Mandel weight of a shear component."""

BASIS = np.array(
    [
        [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 1]],
        [[0, 0, 0], [0, 0, 1 / R2], [0, 1 / R2, 0]],
        [[0, 0, 1 / R2], [0, 0, 0], [1 / R2, 0, 0]],
        [[0, 1 / R2, 0], [1 / R2, 0, 0], [0, 0, 0]],
    ]
)
"""The six Kelvin basis tensors, (6, 3, 3), ordered as ``ORDER``."""


def get_weights(dim: int) -> _types.FloatArray:
    """Kelvin weights of the ``dim`` components, ``[1, 1, √2]`` or ``[1, 1, 1, √2, √2, √2]``."""
    return np.where(IDX[dim] < 3, 1.0, R2)


def get_components(vector: _types.FloatArray) -> dict[str, _types.FloatArray]:
    """Tensor components of a (…, 3) or (…, 6) Kelvin vector, by name, √2 removed."""
    dim = {3: 2, 6: 3}.get(vector.shape[-1])
    if dim is None:
        raise ValueError("A Kelvin vector is (…, 3) or (…, 6).")
    vector = np.asarray(vector) / get_weights(dim)
    return {ORDER[i]: vector[..., k] for k, i in enumerate(IDX[dim])}


def from_voigt(C: _types.FloatArray) -> _types.FloatArray:
    """Voigt stiffness (…, 3, 3) or (…, 6, 6) → Kelvin–Mandel."""
    w = get_weights(2 if C.shape[-1] == 3 else 3)
    return C * np.outer(w, w)


def reduce_vector(x: _types.AnyArray, dim: int) -> FeArray.FeArrayALike:
    """The ``dim`` components of a (…, 6) Kelvin vector."""
    return x[..., IDX[dim]]


def expand_vector(x: _types.AnyArray, dim: int) -> FeArray:
    """(…, 6) Kelvin vector of the ``dim`` components ``x``, zero elsewhere; inverse of ``reduce_vector``."""
    return x @ np.eye(6)[IDX[dim]]


def reduce_matrix(x: _types.AnyArray, dim: int) -> FeArray.FeArrayALike:
    """The ``dim`` components of a (…, 6, 6) Kelvin matrix."""
    idx = IDX[dim]
    return x[..., idx, :][..., idx]


def _get_basis(dim: int) -> _types.FloatArray:
    """(n, dim·dim) flattened Kelvin basis tensors of the ``dim`` components."""
    idx = IDX[dim]
    return BASIS[idx][:, :dim, :dim].reshape(idx.size, dim * dim)


def vector_to_matrix(vector: _types.FloatArray) -> FeArray.FeArrayALike:
    """Kelvin (…, 3) or (…, 6) vector → symmetric (…, 2, 2) or (…, 3, 3) matrix."""
    dim = {3: 2, 6: 3}[vector.shape[-1]]
    return (vector @ _get_basis(dim)).reshape(*vector.shape[:-1], dim, dim)


def matrix_to_vector(matrix: _types.FloatArray) -> FeArray.FeArrayALike:
    """(…, 2, 2) or (…, 3, 3) matrix → Kelvin (…, 3) or (…, 6) vector of its symmetric part."""
    dim = matrix.shape[-1]
    return matrix.reshape(*matrix.shape[:-2], dim * dim) @ _get_basis(dim).T


def tensor_to_kelvin(
    A: _types.FloatArray, order_a: int | None = None
) -> FeArray.FeArrayALike:
    """Order-2 (…, 3, 3) or order-4 (…, 3, 3, 3, 3) tensor → Kelvin–Mandel (…, 6) or (…, 6, 6); ``order_a`` inferred when None."""
    if order_a is None:
        order_a = len(A.shape[2:] if isinstance(A, FeArray) else A.shape)
    if A.shape[-order_a:] != (3,) * order_a:
        raise ValueError(f"A must be a (…, {', '.join('3' * order_a)}) tensor.")
    if order_a == 2:
        return matrix_to_vector(A)
    if order_a == 4:
        basis = _get_basis(3)
        return basis @ A.reshape(*A.shape[:-4], 9, 9) @ basis.T
    raise ValueError("A must be an order 2 or 4 tensor.")


def _get_dim(vector_e_q: FeArray) -> int:
    """The dimension of a Kelvin (..., 3) or (..., 6) vector."""
    return 2 if vector_e_q.shape[-1] == 3 else 3


@lru_cache(maxsize=2)
def compute_ixi(dim: int) -> np.ndarray:
    """Build the Kelvin-Mandel identity tensor IxI for the given dimension.

    Result is cached — dim is either 2 or 3, so at most 2 entries are stored.
    Do NOT modify the returned array in-place.
    """
    if dim == 2:
        Id = np.array([1.0, 1.0, 0.0]).reshape((3, 1))
    else:
        Id = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]).reshape((6, 1))
    return Id @ Id.T


def compute_trace_signs(vector_e_q: FeArray) -> tuple[FeArray, FeArray]:
    """Returns Rp_e_q, Rm_e_q"""

    dim = _get_dim(vector_e_q)

    trace = vector_e_q[:, :, 0] + vector_e_q[:, :, 1]

    if dim == 3:
        trace += vector_e_q[:, :, 2]

    if not isinstance(trace, FeArray):
        trace = FeArray.asfearray(trace)

    Rp_e_q = (1 + np.sign(trace)) / 2
    Rm_e_q = (1 + np.sign(-trace)) / 2

    return FeArray.asfearray(Rp_e_q), FeArray.asfearray(Rm_e_q)


def compute_eigen_values_vectors_projectors(
    vector_e_q: FeArray, verif=False
) -> tuple[FeArray, list[FeArray], list[FeArray]]:
    """Computes the eigen values and eigen projectors of a second-order tensor (as a vector)."""

    dim = _get_dim(vector_e_q)

    ne, nq = vector_e_q.shape[:2]

    tic = Tic()

    # Initialize the second-order tensor [e,q,dim,dim]
    matrix_e_q = vector_to_matrix(vector_e_q)

    tic.tac("Split", "vector_e_q -> matrix_e_q", False)

    I_e_q = np.zeros_like(matrix_e_q)
    for d in range(dim):
        I_e_q[..., d, d] = 1

    def normalize_matrix(M):
        return M / norm(M, axis=(-2, -1))

    if dim == 2:
        # invariants of the strain tensor [e,q]
        det_e_q = det(matrix_e_q)

        tr_e_q = trace(matrix_e_q)

        # Eigenvalue calculations [e,q]
        delta = tr_e_q**2 - (4 * det_e_q)

        eigs_e_q = FeArray.zeros(ne, nq, 2)
        eigs_e_q[:, :, 0] = (tr_e_q - np.sqrt(delta)) / 2
        eigs_e_q[:, :, 1] = (tr_e_q + np.sqrt(delta)) / 2

        tic.tac("Split", "Eigenvalues", False)

        # m1 = (matrice_e_q - v2*I)/(v1-v2)
        v1_m_v2 = eigs_e_q[:, :, 0] - eigs_e_q[:, :, 1]

        # element identification and quadrature points where vp1 != vp2
        elems, pdgs = np.where(eigs_e_q[:, :, 0] != eigs_e_q[:, :, 1])

        # m1 and m2 [e,q,dim,dim]
        M1 = FeArray.zeros(ne, nq, 2, 2)
        M1[:, :, 0, 0] = 1
        if elems.size > 0:
            v1_m_v2[v1_m_v2 == 0] = 1  # to avoid dividing by 0
            m1_tot = (matrix_e_q - eigs_e_q[:, :, 1] * I_e_q) / v1_m_v2
            M1[elems, pdgs] = m1_tot[elems, pdgs]
        M2 = I_e_q - M1

        tic.tac("Split", "Eigenprojectors", False)

    elif dim == 3:
        # [Q.-C. He Closed-form coordinate-free]

        # Invariants
        I1_e_q = trace(matrix_e_q)
        I2_e_q = 1 / 2 * (I1_e_q**2 - trace(matrix_e_q @ matrix_e_q))
        I3_e_q = det(matrix_e_q)

        tic.tac("Split", "Invariants", False)

        g_e_q = I1_e_q**2 - 3 * I2_e_q
        sqrt_g_e_q = np.sqrt(g_e_q)

        g_neq_0 = g_e_q != 0

        arg = 1 / 2 * (2 * I1_e_q**3 - 9 * I1_e_q * I2_e_q + 27 * I3_e_q)
        np.divide(
            arg,
            g_e_q ** (3 / 2),
            out=arg,
            where=g_neq_0,
        )

        # Lode's angle such that 0 <= theta <= pi/3
        # a double eigenvalue puts arg at ±1 up to round-off
        theta = 1 / 3 * np.arccos(np.clip(arg, -1, 1))

        # -------------------------------------
        # Init eigenvalues an eigenprojectors for case 4
        # 𝜖1 = 𝜖2 = 𝜖3 ⇐⇒ 𝑔 = 0.
        # -------------------------------------
        val1_e_q = I1_e_q / 3
        val2_e_q = I1_e_q / 3
        val3_e_q = I1_e_q / 3

        # Init proj matrices
        M1 = FeArray.zeros(*matrix_e_q.shape)
        M1[..., 0, 0] = 1
        # M2 = FeArray.zeros(*matrix_e_q.shape)
        # M2[..., 1, 1] = 1
        M3 = FeArray.zeros(*matrix_e_q.shape)
        M3[..., 2, 2] = 1

        tic.tac("Split", "proj case 4", False)

        I_rg = 1 / 3 * ((I1_e_q - sqrt_g_e_q) * I_e_q)

        # -------------------------------------
        # 2. Two maximum eigenvalues
        # 𝜖1 < 𝜖2 = 𝜖3 ⇐⇒ 𝑔 ≠ 0, 𝜃 = 𝜋∕3.
        # arg = -1
        # -------------------------------------

        test2 = g_neq_0 & (theta == np.pi / 3)

        case2 = np.unique(np.where(test2)[0])

        if len(case2) > 0:
            val1_e_q[case2] += -2 / 3 * sqrt_g_e_q[case2]
            val2_e_q[case2] += 1 / 3 * sqrt_g_e_q[case2]
            val3_e_q[case2] += 1 / 3 * sqrt_g_e_q[case2]

            M1[case2] = (g_e_q ** (-1 / 2) * (I_rg - matrix_e_q))[case2]
            # M2[case2] = 1 / 2 * (I_e_q - M1)[case2]
            M3[case2] = 1 / 2 * (I_e_q - M1)[case2]

            tic.tac("Split", "proj case 2", False)

        # -------------------------------------
        # 3. Two minimum eigenvalues
        # 𝜖1 = 𝜖2 < 𝜖3 ⇐⇒ 𝑔 ≠ 0, 𝜃 = 0.
        # arg = 1
        # -------------------------------------

        test3 = g_neq_0 & (theta == 0)

        case3 = np.unique(np.where(test3)[0])

        if len(case3) > 0:
            val1_e_q[case3] += -1 / 3 * sqrt_g_e_q[case3]
            val2_e_q[case3] += -1 / 3 * sqrt_g_e_q[case3]
            val3_e_q[case3] += 2 / 3 * sqrt_g_e_q[case3]

            M3[case3] = (g_e_q ** (-1 / 2) * (matrix_e_q - I_rg))[case3]
            M1[case3] = 1 / 2 * (I_e_q - M3)[case3]
            # M2[case3] = 1 / 2 * (I_e_q - M3)[case3]

            tic.tac("Split", "proj case 3", False)

        # -------------------------------------
        # 1. Three distinct eigenvalues
        # 𝜖1 < 𝜖2 < 𝜖3 ⇐⇒ 𝑔 ≠ 0, 𝜃 ≠ 0, 𝜃 ≠ 𝜋∕3.
        # -------------------------------------

        test1 = g_neq_0 & (theta != 0) & (theta != np.pi / 3)

        case1 = np.setdiff1d(np.unique(np.where(test1)[0]), np.union1d(case2, case3))

        if len(case1) > 0:
            val1_e_q[case1] += (
                2 / 3 * (sqrt_g_e_q * np.cos(2 * np.pi / 3 + theta))[case1]
            )
            val2_e_q[case1] += (
                2 / 3 * (sqrt_g_e_q * np.cos(2 * np.pi / 3 - theta))[case1]
            )
            val3_e_q[case1] += 2 / 3 * (sqrt_g_e_q * np.cos(theta))[case1]

            # Compute projectors only on the case1 subset — avoids full-(ne,nq) matmuls
            v1_c1 = val1_e_q[case1]
            v2_c1 = val2_e_q[case1]
            v3_c1 = val3_e_q[case1]
            mat_c1 = matrix_e_q[case1]

            M1[case1] = (
                (mat_c1 - v2_c1 * np.eye(3))
                @ (mat_c1 - v3_c1 * np.eye(3))
                / ((v1_c1 - v2_c1) * (v1_c1 - v3_c1))
            )
            M3[case1] = (
                (mat_c1 - v1_c1 * np.eye(3))
                @ (mat_c1 - v2_c1 * np.eye(3))
                / ((v3_c1 - v1_c1) * (v3_c1 - v2_c1))
            )

            tic.tac("Split", "proj case 1", False)

        # -------------------------------------
        # merge values in eigs_e_q
        # -------------------------------------
        eigs_e_q = FeArray.zeros(ne, nq, 3)
        eigs_e_q[:, :, 0] = val1_e_q
        eigs_e_q[:, :, 1] = val2_e_q
        eigs_e_q[:, :, 2] = val3_e_q

        M1 = normalize_matrix(M1)
        # M2 = normalize_matrix(M2)
        M3 = normalize_matrix(M3)

        M2 = I_e_q - (M1 + M3)

    # transform eigenbases in the form of a vector [e,q,3] or [e,q,6].
    if dim == 2:
        # [x, y, xy]
        m1 = FeArray.asfearray(matrix_to_vector(M1))
        m2 = FeArray.asfearray(matrix_to_vector(M2))

        list_m: list[FeArray] = [m1, m2]
        list_M: list[FeArray] = [M1, M2]

    elif dim == 3:
        # [x, y, z, yz, xz, xy]
        m1 = FeArray.asfearray(matrix_to_vector(M1))
        m2 = FeArray.asfearray(matrix_to_vector(M2))
        m3 = FeArray.asfearray(matrix_to_vector(M3))

        list_m = [m1, m2, m3]
        list_M = [M1, M2, M3]

    tic.tac("Split", "Eigenvectors", False)

    if verif:
        valnum, vectnum = np.linalg.eigh(matrix_e_q)
        valnum, vectnum = FeArray.asfearray(valnum), FeArray.asfearray(vectnum)

        def func_mi(mi):
            return tensor_prod(mi, mi, ndim=1)

        M1_num = func_mi(vectnum[:, :, :, 0])
        M1_num = normalize_matrix(M1_num)
        M2_num = func_mi(vectnum[:, :, :, 1])
        M2_num = normalize_matrix(M2_num)

        matrix = eigs_e_q[:, :, 0] * M1 + eigs_e_q[:, :, 1] * M2
        matrix_eig = valnum[:, :, 0] * M1_num + valnum[:, :, 1] * M2_num

        if dim == 3:
            M3_num = func_mi(vectnum[:, :, :, 2])
            M3_num = normalize_matrix(M3_num)
            matrix += eigs_e_q[:, :, 2] * M3
            matrix_eig += valnum[:, :, 2] * M3_num

        # check if the eigen values are correct
        if valnum.max() > 0:
            diff_val = eigs_e_q - valnum
            test_val = norm(diff_val, axis=-1) / norm(valnum, axis=-1)
            assert np.max(test_val) < 1e-12, (
                f"Error in eigenvalues ({np.max(test_val):.3e})."
            )

        def checks_is_close(values1, values2):
            error = f"max(|values1 - values2|) = {np.max(np.max(values1 - values2))}"
            assert np.all(np.isclose(values1, values2, 1e-12)), error

        # Check that: matrix = E1*M1 + E2*M2 + E3*M3
        if matrix_e_q.max() > 0:
            # matrix
            diff_matrix = matrix - matrix_e_q
            test_diff = norm(diff_matrix, axis=(-2, -1)) / norm(
                matrix_e_q, axis=(-2, -1)
            )
            error = f"matrix != matrix_e_q -> {np.max(test_diff):.3e}"
            assert np.max(test_diff) < 1e-12, error
            # matrix_eig
            diff_matrix_eig = matrix_eig - matrix_e_q
            test_diff_eig = norm(diff_matrix_eig, axis=(-2, -1)) / norm(
                matrix_e_q, axis=(-2, -1)
            )
            error = f"matrix_eig != matrix_e_q -> {np.max(test_diff_eig):.3e}"
            assert np.max(test_diff_eig) < 1e-12, error

        if np.max(matrix) > 0:
            test_eig = norm(matrix_eig - matrix, axis=(-2, -1)) / norm(
                matrix, axis=(-2, -1)
            )
            error = f"matrix_eig != matrix -> {np.max(test_eig):.3e}"
            assert np.max(test_eig) < 1e-12, error

        # Mi = Mi_num
        checks_is_close(M1, M1_num)
        checks_is_close(M2, M2_num)
        if dim == 3:
            checks_is_close(M3, M3_num)

        # I = sum(Mi)
        if dim == 2:
            assert np.all(np.isclose(I_e_q, M1 + M2, 1e-12))
        elif dim == 3:
            assert np.all(np.isclose(I_e_q, M1 + M2 + M3, 1e-12))

    return eigs_e_q, list_m, list_M


def compute_spectral_projectors(
    vector_e_q: FeArray, verif=False
) -> tuple[FeArray, FeArray]:
    """Computes spectral projectors projP and projM such that:\n

    In 2D:
    ------

    vector_e_q = [1 1 sqrt(2)] \n

    vectorP = projP • vector -> [1, 1, sqrt(2)]\n
    vectorM = projM • vector -> [1, 1, sqrt(2)]\n

    In 3D:
    ------

    vector_e_q = [1 1 1 sqrt(2) sqrt(2) sqrt(2)] \n

    vectorP = projP • vector -> [1 1 1 sqrt(2) sqrt(2) sqrt(2)]\n
    vectorM = projM • vector -> [1 1 1 sqrt(2) sqrt(2) sqrt(2)]\n

    returns projP, projM
    """

    dim = _get_dim(vector_e_q)

    # compute eigenvalues, eigenvectors and eigenprojectors
    val_e_q, list_m, list_M = compute_eigen_values_vectors_projectors(vector_e_q, verif)

    tic = Tic()

    # compute positive and negative parts of the eigenvalues [e,q,2].
    valp = (val_e_q + np.abs(val_e_q)) / 2
    # valm = (val_e_q - np.abs(val_e_q)) / 2

    # compute of di [e,q,2].
    dvalp = np.heaviside(val_e_q, 0.5)
    # dvalm = np.heaviside(-val_e_q, 0.5)

    if dim == 2:
        # eigenvectors
        m1, m2 = list_m[0], list_m[1]

        # elements and pdgs where eigenvalues 1 and 2 are different
        v1_m_v2 = val_e_q[..., 0] - val_e_q[..., 1]  # val1 - val2
        v1_m_v2[v1_m_v2 == 0] = 1

        # compute beta_p and BetaM [e,q]
        beta_p = (valp[..., 0] - valp[..., 1]) / v1_m_v2
        # BetaM = (valm[..., 0] - valm[..., 1]) / v1_m_v2

        # compute gammap and gammam
        gammap = dvalp - beta_p
        # gammam = dvalm - BetaM

        tic.tac("Split", "Betas and gammas", False)

        m1xm1 = tensor_prod(m1, m1, ndim=1)
        m2xm2 = tensor_prod(m2, m2, ndim=1)

        tic.tac("Split", "mi ⊗ mi", False)

        # Projector P such that EpsP = projP • Eps
        projP = (
            (beta_p * np.eye(3)) + (gammap[..., 0] * m1xm1) + (gammap[..., 1] * m2xm2)
        )

        # Projector M such that EpsM = projM • Eps
        # projM = (
        #     (BetaM * np.eye(3))
        #     + (gammam[..., 0] * m1xm1)
        #     + (gammam[..., 1] * m2xm2)
        # )
        projM = np.eye(3) - projP

        tic.tac("Split", "projP and projM", False)

    elif dim == 3:
        m1, m2, m3 = list_m
        M1, M2, M3 = list_M

        coef = np.sqrt(2)

        # [Remark M]
        # projP + projM = I (partition of unity) — derive projM exactly from projP
        # rather than assembling it independently from eigenvectors. The independent
        # formula accumulated ~1e-11 rounding errors in 3D from 4th-power products
        # of eigenvector components.

        thetap = dvalp / 2
        # thetam = dvalm / 2 # [Remark M]

        v1_m_v2 = val_e_q[..., 0] - val_e_q[..., 1]
        v1_m_v2[v1_m_v2 == 0] = 1
        v1_m_v3 = val_e_q[..., 0] - val_e_q[..., 2]
        v1_m_v3[v1_m_v3 == 0] = 1
        v2_m_v3 = val_e_q[..., 1] - val_e_q[..., 2]
        v2_m_v3[v2_m_v3 == 0] = 1

        thetap[..., 0] = (valp[..., 0] - valp[..., 1]) / (2 * v1_m_v2)
        thetap[..., 1] = (valp[..., 0] - valp[..., 2]) / (2 * v1_m_v3)
        thetap[..., 2] = (valp[..., 1] - valp[..., 2]) / (2 * v2_m_v3)

        # [Remark M]
        # thetam[..., 0] = (valm[..., 0] - valm[..., 1]) / (2 * v1_m_v2)
        # thetam[..., 1] = (valm[..., 0] - valm[..., 2]) / (2 * v1_m_v3)
        # thetam[..., 2] = (valm[..., 1] - valm[..., 2]) / (2 * v2_m_v3)

        tic.tac("Split", "thetap and thetam", False)

        # Diagonal terms Σ_k dvalp_k · mk⊗mk — all 3 in one vectorized pass.
        m_all = np.stack([m1, m2, m3])
        # (3, ne, nq, 6)
        mxm = m_all[..., :, np.newaxis] * m_all[..., np.newaxis, :]
        # (3, ne, nq, 6, 6)
        dvalp_w = np.moveaxis(dvalp, -1, 0)[..., None, None]
        # (3, ne, nq, 1, 1)
        diag_sum = (mxm * dvalp_w).sum(axis=0)
        # (ne, nq, 6, 6)

        tic.tac("Split", "Σ_a d_a^+ ma ⊗ ma", False)

        # index maps (_rI = _cK, _rJ = _cL by convention)
        _rI = np.array([0, 1, 2, 1, 0, 0])
        _rJ = np.array([0, 1, 2, 2, 2, 1])
        _km_scale = np.ones((6, 6))
        _km_scale[3:, :3] = coef
        _km_scale[:3, 3:] = coef
        _km_scale[3:, 3:] = 2.0

        # Cross terms Σ_{i<j} thetap_ij · G_ij — 3 pairs batched.
        # Pairs: (M1,M2), (M1,M3), (M2,M3).
        # M symmetry: A_jk = A_il^T, B_jk = B_il^T → 6 gathers instead of 8.
        Ma = np.stack([M1, M1, M2])  # (3, ne, nq, 3, 3)
        Mb = np.stack([M2, M3, M3])  # (3, ne, nq, 3, 3)

        A_ik = Ma[..., _rI[:, None], _rI[None, :]]
        A_il = Ma[..., _rI[:, None], _rJ[None, :]]
        A_jl = Ma[..., _rJ[:, None], _rJ[None, :]]
        B_ik = Mb[..., _rI[:, None], _rI[None, :]]
        B_il = Mb[..., _rI[:, None], _rJ[None, :]]
        B_jl = Mb[..., _rJ[:, None], _rJ[None, :]]
        # all shaped (3, ne, nq, 6, 6)

        G_all = (
            A_ik * B_jl
            + A_il * B_il.swapaxes(-2, -1)
            + B_ik * A_jl
            + B_il * A_il.swapaxes(-2, -1)
        ) * _km_scale
        # (3, ne, nq, 6, 6)

        thetap_w = np.moveaxis(thetap, -1, 0)[..., None, None]
        # (3, ne, nq, 1, 1)
        G_sum = (G_all * thetap_w).sum(axis=0)
        # (ne, nq, 6, 6)

        tic.tac("Split", "Σ_a Σ_b!=a θ_ab G_ab", False)

        projP = FeArray.asfearray(diag_sum + G_sum)

        # [Remark M] projP + projM = I (partition of unity) — derive projM exactly
        # to avoid independent rounding errors in the 4th-power eigenvector products.
        # projM = (
        #     (dvalm[:, :, 0] * m1xm1)
        #     + (dvalm[:, :, 1] * m2xm2)
        #     + (dvalm[:, :, 2] * m3xm3)
        #     + (thetam[:, :, 0] * G12)
        #     + (thetam[:, :, 1] * G13)
        #     + (thetam[:, :, 2] * G23)
        # )
        projM = np.eye(6) - projP

        tic.tac("Split", "projP and projM", False)

    if verif:
        vectorP = projP @ vector_e_q
        vectorM = projM @ vector_e_q

        # check orthogonality
        ortho_vP_vM = np.abs(vectorP @ vectorM)
        ortho_vM_vP = np.abs(vectorM @ vectorP)
        ortho_v_v = np.abs(vector_e_q @ vector_e_q)
        if np.min(ortho_v_v) > 0:
            verif_PM = np.max(ortho_vP_vM / ortho_v_v)
            assert verif_PM < 1e-12, f"{verif_PM:.3e}"
            verif_MP = np.max(ortho_vM_vP / ortho_v_v)
            assert verif_MP < 1e-12, f"{verif_MP:.3e}"

        # check that: vector_e_q = vectorP_e_q + vectorM_e_q
        diff_vect = vector_e_q - (vectorP + vectorM)
        if np.max(norm(vector_e_q, axis=-1)) > 0:
            test_vect = norm(diff_vect, axis=-1) / norm(vector_e_q, axis=-1)
            error = (
                f"vector_e_q != vectorP_e_q + vectorM_e_q -> {np.max(test_vect):.3e}"
            )
            assert np.max(test_vect) < 1e-12, error

    return projP, projM
