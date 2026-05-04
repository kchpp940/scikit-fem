"""Tests for error estimation module."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_less

from skfem import *
from skfem.helpers import dot, grad
from skfem.models.poisson import laplace, unit_load
from skfem.error_estimation import (
    ErrorSummary,
    compute_errors,
    refinement_suggestion,
    error_metrics
)


class TestErrorSummary(unittest.TestCase):
    """Test ErrorSummary dataclass."""

    def test_creation(self):
        """Test that ErrorSummary can be created with correct types."""
        n_elems = 10
        error_summary = ErrorSummary(
            L2=0.01,
            H1=0.1,
            element_L2=np.zeros(n_elems),
            element_H1=np.zeros(n_elems),
            element_indicators=np.zeros(n_elems),
            global_indicator=0.0,
            ncomponents=1,
            component_errors=None
        )
        self.assertEqual(error_summary.L2, 0.01)
        self.assertEqual(error_summary.H1, 0.1)
        self.assertEqual(error_summary.ncomponents, 1)
        self.assertIsNone(error_summary.component_errors)

    def test_multicomponent(self):
        """Test ErrorSummary with multiple components."""
        n_elems = 10
        component_errors = [
            {'L2': 0.01, 'H1': 0.1, 'element_L2': np.zeros(n_elems),
             'element_H1': np.zeros(n_elems), 'element_indicators': np.zeros(n_elems)},
            {'L2': 0.02, 'H1': 0.2, 'element_L2': np.zeros(n_elems),
             'element_H1': np.zeros(n_elems), 'element_indicators': np.zeros(n_elems)},
        ]
        error_summary = ErrorSummary(
            L2=np.sqrt(0.01**2 + 0.02**2),
            H1=np.sqrt(0.1**2 + 0.2**2),
            element_L2=np.zeros(n_elems),
            element_H1=np.zeros(n_elems),
            element_indicators=np.zeros(n_elems),
            global_indicator=0.0,
            ncomponents=2,
            component_errors=component_errors
        )
        self.assertEqual(error_summary.ncomponents, 2)
        self.assertEqual(len(error_summary.component_errors), 2)


class TestComputeErrors(unittest.TestCase):
    """Test compute_errors function."""

    def test_with_exact_solution_p1(self):
        """Test error computation with analytical solution using P1 elements."""
        m = MeshTri().refined(4)
        basis = CellBasis(m, ElementTriP1())

        def exact_u(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        def exact_grad(x):
            return np.array([
                np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
                np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
            ])

        @BilinearForm
        def a(u, v, w):
            return dot(grad(u), grad(v))

        @LinearForm
        def l(v, w):
            return 2.0 * np.pi**2 * np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1]) * v

        A = a.assemble(basis)
        b = l.assemble(basis)
        u = solve(*condense(A, b, D=m.boundary_nodes()))

        errors = compute_errors(
            basis, u,
            exact=exact_u,
            grad_exact=exact_grad
        )

        self.assertGreater(errors.L2, 0)
        self.assertGreater(errors.H1, 0)
        self.assertEqual(len(errors.element_L2), m.nelements)
        self.assertEqual(len(errors.element_H1), m.nelements)
        self.assertEqual(len(errors.element_indicators), m.nelements)
        self.assertGreater(errors.global_indicator, 0)
        self.assertEqual(errors.ncomponents, 1)
        self.assertIsNone(errors.component_errors)

    def test_convergence_rate_p1(self):
        """Test that P1 elements show optimal convergence rates."""
        errors_L2 = []
        errors_H1 = []
        hs = []

        for refinement in range(2, 5):
            m = MeshTri().refined(refinement)
            basis = CellBasis(m, ElementTriP1())

            def exact_u(x):
                return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

            def exact_grad(x):
                return np.array([
                    np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
                    np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
                ])

            @BilinearForm
            def a(u, v, w):
                return dot(grad(u), grad(v))

            @LinearForm
            def l(v, w):
                return 2.0 * np.pi**2 * np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1]) * v

            A = a.assemble(basis)
            b = l.assemble(basis)
            u = solve(*condense(A, b, D=m.boundary_nodes()))

            errors = compute_errors(
                basis, u,
                exact=exact_u,
                grad_exact=exact_grad
            )

            errors_L2.append(errors.L2)
            errors_H1.append(errors.H1)
            hs.append(m.param())

        rate_L2 = np.polyfit(np.log(hs), np.log(errors_L2), 1)[0]
        rate_H1 = np.polyfit(np.log(hs), np.log(errors_H1), 1)[0]

        self.assertAlmostEqual(rate_L2, 2.0, delta=0.3)
        self.assertAlmostEqual(rate_H1, 1.0, delta=0.3)

    def test_with_reference_solution(self):
        """Test error computation using reference solution on the SAME basis.

        Uses a perturbed solution as "numerical" solution and the exact
        projected solution as "reference" solution, both on the same basis.
        """
        m = MeshTri().refined(3)
        basis = CellBasis(m, ElementTriP1())

        def exact_u(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        def exact_grad(x):
            return np.array([
                np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
                np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
            ])

        @BilinearForm
        def a(u, v, w):
            return dot(grad(u), grad(v))

        @LinearForm
        def l(v, w):
            return 2.0 * np.pi**2 * np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1]) * v

        A = a.assemble(basis)
        b = l.assemble(basis)
        u = solve(*condense(A, b, D=m.boundary_nodes()))

        u_perturbed = u + 0.1 * np.random.randn(len(u))

        errors_with_exact = compute_errors(
            basis, u_perturbed,
            exact=exact_u,
            grad_exact=exact_grad
        )

        errors_with_reference = compute_errors(
            basis, u_perturbed,
            reference=u
        )

        self.assertGreater(errors_with_reference.L2, 0)
        self.assertEqual(len(errors_with_reference.element_L2), m.nelements)
        self.assertEqual(len(errors_with_reference.element_H1), m.nelements)
        self.assertEqual(len(errors_with_reference.element_indicators), m.nelements)

    def test_with_reference_solution_array_at_quadrature(self):
        """Test error computation with reference solution as array at quadrature points."""
        m = MeshTri().refined(3)
        basis = CellBasis(m, ElementTriP1())

        def exact_u(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        def exact_grad(x):
            return np.array([
                np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
                np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
            ])

        x = basis.global_coordinates()
        x_arr = np.array(x)

        u_exact_at_quad = exact_u(x_arr)
        grad_exact_at_quad = exact_grad(x_arr)

        @BilinearForm
        def a(u, v, w):
            return dot(grad(u), grad(v))

        @LinearForm
        def l(v, w):
            return 2.0 * np.pi**2 * np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1]) * v

        A = a.assemble(basis)
        b = l.assemble(basis)
        u = solve(*condense(A, b, D=m.boundary_nodes()))

        errors_with_callable = compute_errors(
            basis, u,
            exact=exact_u,
            grad_exact=exact_grad
        )

        errors_with_array = compute_errors(
            basis, u,
            exact=u_exact_at_quad,
            grad_exact=grad_exact_at_quad
        )

        self.assertAlmostEqual(errors_with_callable.L2, errors_with_array.L2, places=10)
        self.assertAlmostEqual(errors_with_callable.H1, errors_with_array.H1, places=10)
        np.testing.assert_allclose(
            errors_with_callable.element_L2,
            errors_with_array.element_L2,
            rtol=1e-10
        )

    def test_element_errors_shape(self):
        """Test that element-wise errors have correct shape."""
        m = MeshTri().refined(3)
        basis = CellBasis(m, ElementTriP1())

        def exact_u(x):
            return x[0] * x[1]

        def exact_grad(x):
            return np.array([x[1], x[0]])

        A = laplace.assemble(basis)
        b = unit_load.assemble(basis)
        u = solve(*condense(A, b, D=m.boundary_nodes()))

        errors = compute_errors(
            basis, u,
            exact=exact_u,
            grad_exact=exact_grad
        )

        self.assertEqual(errors.element_L2.shape, (m.nelements,))
        self.assertEqual(errors.element_H1.shape, (m.nelements,))
        self.assertEqual(errors.element_indicators.shape, (m.nelements,))

    def test_global_indicator_consistency(self):
        """Test that global indicator is sum of element indicators."""
        m = MeshTri().refined(3)
        basis = CellBasis(m, ElementTriP1())

        def exact_u(x):
            return x[0] * x[1]

        A = laplace.assemble(basis)
        b = unit_load.assemble(basis)
        u = solve(*condense(A, b, D=m.boundary_nodes()))

        errors = compute_errors(basis, u, exact=exact_u)

        expected_global = np.sum(errors.element_indicators)
        self.assertAlmostEqual(errors.global_indicator, expected_global, places=10)


class TestRefinementSuggestion(unittest.TestCase):
    """Test refinement_suggestion function."""

    def test_maximum_strategy(self):
        """Test 'maximum' refinement strategy."""
        np.random.seed(42)
        indicators = np.array([1.0, 0.8, 0.5, 0.3, 0.1])

        refine_elems = refinement_suggestion(indicators, theta=0.5, strategy='maximum')

        expected = np.array([0, 1])
        np.testing.assert_array_equal(refine_elems, expected)

    def test_total_strategy(self):
        """Test 'total' refinement strategy."""
        indicators = np.array([4.0, 3.0, 2.0, 1.0])
        total = np.sum(indicators)

        refine_elems = refinement_suggestion(indicators, theta=0.7, strategy='total')

        sorted_idx = np.argsort(indicators)[::-1]
        sorted_indicators = indicators[sorted_idx]
        cumulative = np.cumsum(sorted_indicators)
        expected_count = np.searchsorted(cumulative, 0.7 * total) + 1

        self.assertEqual(len(refine_elems), expected_count)

        selected_sum = np.sum(indicators[refine_elems])
        self.assertGreaterEqual(selected_sum, 0.7 * total)

    def test_fixed_strategy(self):
        """Test 'fixed' refinement strategy."""
        np.random.seed(42)
        indicators = np.random.rand(100)

        refine_elems = refinement_suggestion(indicators, max_elems=10, strategy='fixed')

        self.assertEqual(len(refine_elems), 10)

        sorted_indicators = np.sort(indicators)[::-1]
        self.assertGreaterEqual(np.min(indicators[refine_elems]), sorted_indicators[9])

    def test_max_elems_limit(self):
        """Test that max_elems limits the number of elements in 'maximum' strategy."""
        indicators = np.array([1.0, 0.9, 0.8, 0.7, 0.1])

        refine_elems = refinement_suggestion(indicators, theta=0.5, max_elems=2, strategy='maximum')

        self.assertEqual(len(refine_elems), 2)

    def test_empty_indicators(self):
        """Test with empty indicators array."""
        indicators = np.array([])

        refine_elems = refinement_suggestion(indicators, theta=0.5, strategy='maximum')

        self.assertEqual(len(refine_elems), 0)

    def test_invalid_strategy(self):
        """Test that invalid strategy raises ValueError."""
        indicators = np.array([1.0, 0.5, 0.3])

        with self.assertRaises(ValueError):
            refinement_suggestion(indicators, theta=0.5, strategy='invalid')

    def test_fixed_strategy_without_max_elems(self):
        """Test that 'fixed' strategy without max_elems raises ValueError."""
        indicators = np.array([1.0, 0.5, 0.3])

        with self.assertRaises(ValueError):
            refinement_suggestion(indicators, strategy='fixed')

    def test_return_type(self):
        """Test that return type is int32 array."""
        indicators = np.array([1.0, 0.5, 0.3])

        refine_elems = refinement_suggestion(indicators, theta=0.5, strategy='maximum')

        self.assertEqual(refine_elems.dtype, np.int32)


class TestErrorMetrics(unittest.TestCase):
    """Test error_metrics function."""

    def test_basic_metrics(self):
        """Test basic error metrics computation."""
        n_elems = 10
        errors = ErrorSummary(
            L2=0.01,
            H1=0.1,
            element_L2=np.zeros(n_elems),
            element_H1=np.zeros(n_elems),
            element_indicators=np.zeros(n_elems),
            global_indicator=0.02,
            ncomponents=1,
            component_errors=None
        )

        metrics = error_metrics(errors, mesh_size=0.1)

        self.assertEqual(metrics['L2'], 0.01)
        self.assertEqual(metrics['H1'], 0.1)
        self.assertAlmostEqual(metrics['effectivity_index'], 2.0)

    def test_effectivity_index_zero_error(self):
        """Test effectivity index when L2 error is zero."""
        n_elems = 10
        errors = ErrorSummary(
            L2=0.0,
            H1=0.1,
            element_L2=np.zeros(n_elems),
            element_H1=np.zeros(n_elems),
            element_indicators=np.zeros(n_elems),
            global_indicator=0.02,
            ncomponents=1,
            component_errors=None
        )

        metrics = error_metrics(errors, mesh_size=0.1)

        self.assertEqual(metrics['effectivity_index'], 0.0)

    def test_convergence_rates(self):
        """Test convergence rate computation."""
        n_elems = 10
        errors = ErrorSummary(
            L2=0.0025,
            H1=0.05,
            element_L2=np.zeros(n_elems),
            element_H1=np.zeros(n_elems),
            element_indicators=np.zeros(n_elems),
            global_indicator=0.01,
            ncomponents=1,
            component_errors=None
        )

        metrics = error_metrics(
            errors,
            mesh_size=0.05,
            reference_mesh_size=0.1,
            reference_L2=0.01,
            reference_H1=0.1
        )

        self.assertAlmostEqual(metrics['L2_rate'], 2.0, places=5)
        self.assertAlmostEqual(metrics['H1_rate'], 1.0, places=5)

    def test_convergence_rates_with_zero_reference(self):
        """Test convergence rate with zero reference errors."""
        n_elems = 10
        errors = ErrorSummary(
            L2=0.01,
            H1=0.1,
            element_L2=np.zeros(n_elems),
            element_H1=np.zeros(n_elems),
            element_indicators=np.zeros(n_elems),
            global_indicator=0.02,
            ncomponents=1,
            component_errors=None
        )

        metrics = error_metrics(
            errors,
            mesh_size=0.05,
            reference_mesh_size=0.1,
            reference_L2=0.0,
            reference_H1=0.1
        )

        self.assertNotIn('L2_rate', metrics)


class TestMultiComponent(unittest.TestCase):
    """Test multi-component/vector field support (currently NOT supported)."""

    def test_vector_field_raises_not_implemented(self):
        """Test that ElementVector basis raises NotImplementedError.

        Vector fields are not yet supported. This test ensures that
        users get a clear error message instead of silent failures.
        """
        m = MeshTri().refined(3)
        elem_vector = ElementVector(ElementTriP1())
        basis_vector = CellBasis(m, elem_vector)

        u = np.zeros(basis_vector.N)

        with self.assertRaises(NotImplementedError) as context:
            compute_errors(basis_vector, u, exact=lambda x: np.zeros((m.nelements, 3)))

        self.assertIn("ElementVector", str(context.exception))
        self.assertIn("not yet supported", str(context.exception))

    def test_composite_element_raises_not_implemented(self):
        """Test that ElementComposite raises NotImplementedError.

        Composite elements are not yet supported. This test ensures that
        users get a clear error message instead of silent failures.
        """
        m = MeshTri().refined(3)
        elem_composite = ElementComposite(ElementTriP1(), ElementTriP1())
        basis_composite = CellBasis(m, elem_composite)

        u = np.zeros(basis_composite.N)

        with self.assertRaises(NotImplementedError) as context:
            compute_errors(basis_composite, u, exact=lambda x: np.zeros((m.nelements, 3)))

        self.assertIn("ElementComposite", str(context.exception))
        self.assertIn("not yet supported", str(context.exception))

    def test_missing_exact_or_reference_raises(self):
        """Test that compute_errors raises when neither exact nor reference is provided."""
        m = MeshTri().refined(3)
        basis = CellBasis(m, ElementTriP1())

        u = np.zeros(basis.N)

        with self.assertRaises(ValueError) as context:
            compute_errors(basis, u)

        self.assertIn("exact", str(context.exception))
        self.assertIn("reference", str(context.exception))

    def test_scalar_basis_works(self):
        """Verify that scalar basis (ElementTriP1, etc.) works correctly.

        This test confirms that the supported use case works as expected.
        """
        m = MeshTri().refined(3)
        basis = CellBasis(m, ElementTriP1())

        def exact_u(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        @BilinearForm
        def a(u, v, w):
            return dot(grad(u), grad(v))

        @LinearForm
        def l(v, w):
            return 2.0 * np.pi**2 * np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1]) * v

        A = a.assemble(basis)
        b = l.assemble(basis)
        u = solve(*condense(A, b, D=m.boundary_nodes()))

        errors = compute_errors(basis, u, exact=exact_u)

        self.assertEqual(errors.ncomponents, 1)
        self.assertIsNone(errors.component_errors)
        self.assertGreater(errors.L2, 0)
        self.assertEqual(len(errors.element_L2), m.nelements)


class TestIntegration(unittest.TestCase):
    """Integration tests for error estimation workflow."""

    def test_complete_adaptive_workflow(self):
        """Test a complete adaptive refinement workflow."""
        m = MeshTri().refined(2)

        def exact_u(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        def exact_grad(x):
            return np.array([
                np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
                np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
            ])

        initial_elements = m.nelements
        errors_history = []

        for _ in range(2):
            basis = CellBasis(m, ElementTriP1())

            @BilinearForm
            def a(u, v, w):
                return dot(grad(u), grad(v))

            @LinearForm
            def l(v, w):
                return 2.0 * np.pi**2 * np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1]) * v

            A = a.assemble(basis)
            b = l.assemble(basis)
            u = solve(*condense(A, b, D=m.boundary_nodes()))

            errors = compute_errors(
                basis, u,
                exact=exact_u,
                grad_exact=exact_grad
            )
            errors_history.append(errors)

            refine_elems = refinement_suggestion(errors.element_indicators, theta=0.5)
            m = m.refined(refine_elems)

        self.assertGreater(m.nelements, initial_elements)
        self.assertLess(errors_history[-1].L2, errors_history[0].L2)

    def test_element_indicators_positive(self):
        """Test that element indicators are non-negative."""
        m = MeshTri().refined(3)
        basis = CellBasis(m, ElementTriP1())

        def exact_u(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        A = laplace.assemble(basis)
        b = unit_load.assemble(basis)
        u = solve(*condense(A, b, D=m.boundary_nodes()))

        errors = compute_errors(basis, u, exact=exact_u)

        self.assertTrue(np.all(errors.element_indicators >= 0))
        self.assertTrue(np.all(errors.element_L2 >= 0))
        self.assertTrue(np.all(errors.element_H1 >= 0))


if __name__ == '__main__':
    unittest.main()
