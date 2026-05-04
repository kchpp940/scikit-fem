from unittest import TestCase

import numpy as np
import scipy.sparse
from numpy.testing import assert_almost_equal

from skfem.assembly import CellBasis, Basis, LinearForm, asm, BilinearForm
from skfem.element import ElementTriP1, ElementQuad1, ElementTriP2
from skfem.mesh import MeshTri, MeshQuad
from skfem.utils import projection, enforce, condense, solve, mpc
from skfem.models import laplace, mass, unit_load


class InitializeScalarField(TestCase):

    def runTest(self):

        mesh = MeshTri().refined(5)
        basis = CellBasis(mesh, ElementTriP1())

        def fun(X):
            x, y = X
            return x ** 2 + y ** 2

        x = projection(fun, basis)
        y = fun(mesh.p)

        normest = np.linalg.norm(x - y)

        self.assertTrue(normest < 0.011,
                        msg="|x-y| = {}".format(normest))


class TestEnforce(TestCase):

    mesh = MeshTri()

    def runTest(self):

        m = self.mesh
        e = ElementTriP1()
        basis = CellBasis(m, e)

        A = laplace.assemble(basis)
        M = mass.assemble(basis)
        D = m.boundary_nodes()

        assert_almost_equal(enforce(A, D=D).toarray(), np.eye(A.shape[0]))
        assert_almost_equal(enforce(M, D=D, diag=0.).toarray(),
                            np.zeros(M.shape))

        enforce(A, D=D, overwrite=True)
        assert_almost_equal(A.toarray(), np.eye(A.shape[0]))


def test_simple_cg_solver():

    m = MeshTri().refined(3)
    basis = CellBasis(m, ElementTriP1())

    A0 = laplace.coo_data(basis)
    A1 = laplace.assemble(basis)

    f = unit_load.assemble(basis)

    D = m.boundary_nodes()

    x1 = solve(*condense(A1, f, D=D))

    f[D] = 0

    x0 = A0.solve(f, D=D)

    assert_almost_equal(x0, x1)


def test_mpc_periodic():

    m = MeshQuad().refined(3).with_defaults()
    basis = Basis(m, ElementQuad1())
    A = laplace.assemble(basis)
    b = unit_load.assemble(basis)
    y = solve(*mpc(A, b,
                   S=np.concatenate((
                       m.nodes_satisfying(lambda x: (x[0] == 0) * (x[1] < 1) * (x[1] > 0)),
                       basis.get_dofs({'top', 'bottom'}),
                   )),
                   M=m.nodes_satisfying(lambda x: (x[0] == 1) * (x[1] < 1) * (x[1] > 0))))

    assert_almost_equal(y[basis.get_dofs('left')], y[basis.get_dofs('right')])
    assert_almost_equal(y[basis.get_dofs('left')], y[basis.get_dofs(lambda x: x[0] == .5)])


def test_mpc_2x_periodic():

    m = MeshTri.init_sqsymmetric().refined(4).with_defaults()
    e = ElementTriP2()

    basis = Basis(m, e)

    left = basis.get_dofs(facets='left').sort()[1:-1]
    right = basis.get_dofs(facets='right').sort()[1:-1]
    dirichlet = basis.get_dofs(facets={'top', 'bottom'})

    A = asm(laplace, basis)
    f = asm(LinearForm(lambda v, w: 1. * v), basis)

    # doubly periodic
    M = left
    S = np.concatenate((right, dirichlet))
    T = 2. * scipy.sparse.eye(len(S), len(M)).tocsr()

    y = solve(*mpc(A, f, M=M, S=S, T=T))

    assert_almost_equal(2 * y[basis.get_dofs('left')], y[basis.get_dofs('right')])



def test_mpc_doubly_periodic():

    m = MeshTri.init_sqsymmetric().refined(5).with_defaults()
    e = ElementTriP1()

    basis = Basis(m, e)

    left = basis.get_dofs(facets='left').sort()
    right = basis.get_dofs(facets='right').sort()
    top = basis.get_dofs(facets='top').sort()
    bottom = basis.get_dofs(facets='bottom').sort()

    topleft = basis.get_dofs(nodes=(0, 1))
    others = basis.get_dofs(nodes=[(1, 1), (1, 0), (0, 0)])
    A = asm(laplace, basis)
    f = asm(LinearForm(lambda v, w: (np.sin(2. * np.pi * w.x[0])
                                     + np.sin(2. * np.pi * w.x[1])) * v), basis)

    # doubly periodic
    M = np.concatenate((
        left[1:-1],
        top[1:-1],
        topleft,
    ))
    S = np.concatenate((
        right[1:-1],
        bottom[1:-1],
        others
    ))
    T = scipy.sparse.eye(len(S), len(M)).tocsr()
    T[-1, -1] = 1
    T[-2, -1] = 1
    T[-3, -1] = 1
    # periodic x2
    # M = right
    # S = np.concatenate((left, top, bottom))
    # T = 2 * scipy.sparse.eye(len(S), len(M))

    y = solve(*mpc(A, f, M=M, S=S, T=T))

    assert_almost_equal(y[basis.get_dofs('left')], y[basis.get_dofs('right')])
    assert_almost_equal(y[basis.get_dofs('bottom')], y[basis.get_dofs('top')])


def test_mpc_dirichlet():

    m = MeshTri().refined(3)
    basis = Basis(m, ElementTriP1())
    A = laplace.assemble(basis)
    b = unit_load.assemble(basis)
    D = basis.get_dofs()
    # these two should be equal
    y1 = solve(*mpc(A, b, S=D))
    y2 = solve(*condense(A, b, D=D))
    assert_almost_equal(y1, y2)
    # inhomogeneous
    y1 = solve(*mpc(A, b, S=D, g=m.p[0, D]))
    y2 = solve(*condense(A, b, D=D, x=m.p[0]))
    assert_almost_equal(y1, y2)


def test_adaptive_theta_indicator_validation():
    import logging
    from skfem.utils import adaptive_theta

    est = np.array([0.1, 0.5, 1.0, 0.8, 0.3])

    result_normal = adaptive_theta(est, theta=0.5)
    assert np.array_equal(result_normal, np.array([2, 3])), \
        f"Expected [2, 3], got {result_normal}"

    est_nan = np.array([0.1, np.nan, 1.0, 0.8, 0.3])
    try:
        result_nan = adaptive_theta(est_nan, theta=0.5)
        has_exception = False
    except Exception:
        has_exception = True
    assert not has_exception, "adaptive_theta should not raise exception for NaN values"

    est_neg = np.array([0.1, -0.5, 1.0, 0.8, 0.3])
    try:
        result_neg = adaptive_theta(est_neg, theta=0.5)
        has_exception = False
    except Exception:
        has_exception = True
    assert not has_exception, "adaptive_theta should not raise exception for negative values"
    assert np.array_equal(result_neg, np.array([2, 3])), \
        f"Expected [2, 3], got {result_neg}"

    est_inf = np.array([0.1, np.inf, 1.0, 0.8, 0.3])
    try:
        result_inf = adaptive_theta(est_inf, theta=0.5)
        has_exception = False
    except Exception:
        has_exception = True
    assert not has_exception, "adaptive_theta should not raise exception for inf values"

    with np.errstate(over='ignore', invalid='ignore'):
        max_est = np.max(est_inf)
        assert np.isinf(max_est) or np.isnan(max_est), \
            f"Expected inf or nan, got {max_est}"


def test_adaptive_theta_returns_int32():
    from skfem.utils import adaptive_theta
    est = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = adaptive_theta(est, theta=0.5)
    assert result.dtype == np.int32


def test_adaptive_theta_with_max_param_semantics():
    from skfem.utils import adaptive_theta
    est = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = adaptive_theta(est, theta=0.3, max=10.0)
    assert np.array_equal(result, np.array([3, 4])), \
        f"Expected [3, 4] for theta=0.3, max=10.0, got {result}"


def test_adaptive_theta_default_theta_semantics():
    from skfem.utils import adaptive_theta
    est = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = adaptive_theta(est)
    assert np.array_equal(result, np.array([2, 3, 4])), \
        f"Expected [2, 3, 4] for default theta=0.5, got {result}"


def test_adaptive_theta_edge_cases():
    """Contract: edge cases for adaptive_theta.
    
    - theta=0 should select all elements (est > 0 is always true for positive est)
    - theta=1 should select elements strictly greater than max (usually none)
    """
    from skfem.utils import adaptive_theta
    from numpy.testing import assert_array_equal
    
    est = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    
    theta_0 = adaptive_theta(est, theta=0.0)
    expected_0 = np.array([0, 1, 2], dtype=np.int32)
    assert_array_equal(theta_0, expected_0)
    
    theta_1 = adaptive_theta(est, theta=1.0)
    expected_1 = np.array([], dtype=np.int32)
    assert_array_equal(theta_1, expected_1)


def test_adaptive_theta_in_adaptive_workflow():
    """Contract test mimicking adaptive refinement workflow from ex22.py.
    
    Ensures the complete chain works:
    1. Compute element-wise error indicators
    2. Use adaptive_theta to select elements for refinement
    3. Pass indices to Mesh.refined
    """
    from skfem.utils import adaptive_theta
    from skfem.mesh import MeshTri
    
    m = MeshTri().refined(2)
    
    eta_K = np.array([0.1, 0.5, 0.9, 2.0, 1.5, 0.3, 0.8, 1.2], dtype=np.float64)
    
    refine_indices = adaptive_theta(eta_K, theta=0.5)
    
    assert refine_indices.dtype == np.int32
    assert all(0 <= idx < m.nelements for idx in refine_indices)
    
    expected_max = np.max(eta_K)
    for idx in refine_indices:
        assert eta_K[idx] > 0.5 * expected_max, \
            f"Element {idx} should have error > {0.5 * expected_max}"

