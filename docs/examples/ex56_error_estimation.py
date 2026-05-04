"""Example 56: Error estimation and adaptive mesh refinement.

This example demonstrates how to use the error estimation module to:
1. Compute L2 and H1 errors with analytical solutions
2. Compute errors using reference solutions (no analytical solution)
3. Handle multi-physics/vector field problems
4. Suggest elements for adaptive refinement
"""

import numpy as np
from skfem import *
from skfem.helpers import dot, grad
from skfem.models.poisson import laplace, unit_load


def example1_analytical_solution():
    """Example 1: Error estimation with analytical solution.

    Demonstrate computing L2/H1 errors when the exact solution is known.
    """
    print("=" * 60)
    print("Example 1: Error estimation with analytical solution")
    print("=" * 60)

    m = MeshTri().refined(3)
    basis = CellBasis(m, ElementTriP1())

    A = laplace.assemble(basis)
    b = unit_load.assemble(basis)
    u = solve(*condense(A, b, D=m.boundary_nodes()))

    def exact_u(x):
        """Exact solution: u = sin(pi*x) * sin(pi*y)"""
        return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

    def exact_grad(x):
        """Gradient of exact solution."""
        return np.array([
            np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
            np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
        ])

    errors = compute_errors(
        basis, u,
        exact=exact_u,
        grad_exact=exact_grad
    )

    print(f"\nError Summary:")
    print(f"  L2 error: {errors.L2:.6e}")
    print(f"  H1 error: {errors.H1:.6e}")
    print(f"  Global indicator: {errors.global_indicator:.6e}")
    print(f"  Number of elements: {m.nelements}")

    refine_elems = refinement_suggestion(errors.element_indicators, theta=0.5)
    print(f"\nRefinement suggestion:")
    print(f"  Elements to refine: {len(refine_elems)} ({len(refine_elems)/m.nelements*100:.1f}%)")

    metrics = error_metrics(errors, mesh_size=m.param())
    print(f"\nAdditional metrics:")
    print(f"  Effectivity index: {metrics['effectivity_index']:.2f}")

    return errors


def example2_reference_solution():
    """Example 2: Error estimation with reference solution.

    Demonstrate computing errors when no analytical solution is available,
    using a fine-grid solution as reference.
    """
    print("\n" + "=" * 60)
    print("Example 2: Error estimation with reference solution")
    print("=" * 60)

    m_coarse = MeshTri().refined(2)
    m_fine = m_coarse.refined(2)

    basis_coarse = CellBasis(m_coarse, ElementTriP1())
    basis_fine = CellBasis(m_fine, ElementTriP1())

    A_coarse = laplace.assemble(basis_coarse)
    b_coarse = unit_load.assemble(basis_coarse)
    u_coarse = solve(*condense(A_coarse, b_coarse, D=m_coarse.boundary_nodes()))

    A_fine = laplace.assemble(basis_fine)
    b_fine = unit_load.assemble(basis_fine)
    u_fine = solve(*condense(A_fine, b_fine, D=m_fine.boundary_nodes()))

    errors = compute_errors(
        basis_coarse, u_coarse,
        reference=u_fine,
        reference_basis=basis_fine
    )

    print(f"\nError Summary (coarse vs fine):")
    print(f"  L2 error (relative to fine grid): {errors.L2:.6e}")
    print(f"  H1 error (relative to fine grid): {errors.H1:.6e}")
    print(f"  Coarse elements: {m_coarse.nelements}")
    print(f"  Fine elements: {m_fine.nelements}")

    refine_elems = refinement_suggestion(errors.element_indicators, theta=0.5)
    print(f"\nRefinement suggestion:")
    print(f"  Elements to refine: {len(refine_elems)} ({len(refine_elems)/m_coarse.nelements*100:.1f}%)")

    return errors


def example3_multiphysics():
    """Example 3: Multi-physics/vector field error estimation.

    Demonstrate error estimation for vector-valued problems or
    multi-physics simulations with multiple components.
    """
    print("\n" + "=" * 60)
    print("Example 3: Multi-physics/vector field error estimation")
    print("=" * 60)

    m = MeshTri().refined(3)

    elem_u = ElementTriP1()
    elem_p = ElementTriP1()
    elem = ElementComposite((elem_u, elem_u, elem_p))

    basis = CellBasis(m, elem)

    @BilinearForm
    def Stokes_block(u, v, w):
        from skfem.helpers import grad, div, ddot, sym_grad
        u1, u2, p = u
        v1, v2, q = v

        (u1, du1), (u2, du2), (p, dp) = u.astuple
        (v1, dv1), (v2, dv2), (q, dq) = v.astuple

        a11 = ddot(2 * sym_grad(du1), sym_grad(dv1))
        a12 = ddot(2 * sym_grad(du1), sym_grad(dv2))
        a21 = ddot(2 * sym_grad(du2), sym_grad(dv1))
        a22 = ddot(2 * sym_grad(du2), sym_grad(dv2))

        b1 = -p * div(dv1)
        b2 = -p * div(dv2)
        b1t = -q * div(du1)
        b2t = -q * div(du2)

        return a11 + a12 + a21 + a22 + b1 + b2 + b1t + b2t

    @LinearForm
    def Stokes_rhs(v, w):
        v1, v2, q = v
        (v1, dv1), (v2, dv2), (q, dq) = v.astuple
        f1 = 1.0
        f2 = 0.0
        return f1 * v1 + f2 * v2

    u_analytical = np.zeros(basis.N)

    def exact_velocity_x(x):
        return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

    def exact_velocity_y(x):
        return np.cos(np.pi * x[0]) * np.cos(np.pi * x[1])

    def exact_pressure(x):
        return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

    def exact_velocity_x_grad(x):
        return np.array([
            np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
            np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
        ])

    def exact_velocity_y_grad(x):
        return np.array([
            -np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1]),
            -np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1])
        ])

    def exact_pressure_grad(x):
        return np.array([
            np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
            np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
        ])

    u_approx = basis.project([
        exact_velocity_x,
        exact_velocity_y,
        exact_pressure
    ])

    print("\nNote: For demonstration, we project the exact solution")
    print("      onto the finite element space to create an approximate solution.")

    errors = compute_errors(
        basis, u_approx,
        exact=[exact_velocity_x, exact_velocity_y, exact_pressure],
        grad_exact=[exact_velocity_x_grad, exact_velocity_y_grad, exact_pressure_grad]
    )

    print(f"\nError Summary (Multi-component):")
    print(f"  Number of components: {errors.ncomponents}")
    print(f"  Combined L2 error: {errors.L2:.6e}")
    print(f"  Combined H1 error: {errors.H1:.6e}")

    if errors.component_errors is not None:
        component_names = ['Velocity x', 'Velocity y', 'Pressure']
        for i, comp_err in enumerate(errors.component_errors):
            print(f"\n  Component {i+1} ({component_names[i]}):")
            print(f"    L2 error: {comp_err['L2']:.6e}")
            print(f"    H1 error: {comp_err['H1']:.6e}")

    refine_elems = refinement_suggestion(errors.element_indicators, theta=0.5)
    print(f"\nRefinement suggestion (based on combined error):")
    print(f"  Elements to refine: {len(refine_elems)} ({len(refine_elems)/m.nelements*100:.1f}%)")

    return errors


def example4_refinement_strategies():
    """Example 4: Different refinement strategies.

    Demonstrate the three different refinement strategies:
    1. 'maximum': Refine elements with indicator > theta * max(indicator)
    2. 'total': Refine elements until sum >= theta * total_indicator
    3. 'fixed': Refine exactly max_elems elements with largest indicators
    """
    print("\n" + "=" * 60)
    print("Example 4: Different refinement strategies")
    print("=" * 60)

    m = MeshTri().refined(3)
    basis = CellBasis(m, ElementTriP1())

    np.random.seed(42)
    fake_indicators = np.random.rand(m.nelements)
    fake_indicators = fake_indicators * np.exp(-5 * ((m.doflocs[0, m.t].mean(axis=0) - 0.5)**2 +
                                                       (m.doflocs[1, m.t].mean(axis=0) - 0.5)**2))

    print(f"\nTotal elements: {m.nelements}")
    print(f"Total indicator sum: {np.sum(fake_indicators):.4f}")

    print("\n--- Strategy: 'maximum' (theta=0.5) ---")
    refine_max = refinement_suggestion(fake_indicators, theta=0.5, strategy='maximum')
    print(f"  Elements selected: {len(refine_max)}")
    if len(refine_max) > 0:
        print(f"  Min indicator in selection: {np.min(fake_indicators[refine_max]):.4f}")
        print(f"  Max indicator in selection: {np.max(fake_indicators[refine_max]):.4f}")

    print("\n--- Strategy: 'total' (theta=0.5, 50% of total error) ---")
    refine_total = refinement_suggestion(fake_indicators, theta=0.5, strategy='total')
    print(f"  Elements selected: {len(refine_total)}")
    print(f"  Fraction of total error: {np.sum(fake_indicators[refine_total])/np.sum(fake_indicators)*100:.1f}%")

    print("\n--- Strategy: 'fixed' (max_elems=50) ---")
    refine_fixed = refinement_suggestion(fake_indicators, max_elems=50, strategy='fixed')
    print(f"  Elements selected: {len(refine_fixed)}")
    print(f"  Fraction of total error: {np.sum(fake_indicators[refine_fixed])/np.sum(fake_indicators)*100:.1f}%")

    return {
        'maximum': refine_max,
        'total': refine_total,
        'fixed': refine_fixed
    }


def example5_adaptive_loop():
    """Example 5: Complete adaptive refinement loop.

    Demonstrate a complete adaptive finite element loop:
    1. Solve the problem
    2. Estimate errors
    3. Mark elements for refinement
    4. Refine the mesh
    5. Repeat
    """
    print("\n" + "=" * 60)
    print("Example 5: Complete adaptive refinement loop")
    print("=" * 60)

    m = MeshTri().refined(2)
    max_iterations = 4
    target_L2_error = 1e-3

    def exact_u(x):
        return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

    def exact_grad(x):
        return np.array([
            np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
            np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
        ])

    print(f"\nTarget L2 error: {target_L2_error}")
    print(f"Maximum iterations: {max_iterations}")

    errors_history = []
    elements_history = []

    for iteration in range(max_iterations):
        print(f"\n--- Iteration {iteration + 1} ---")

        basis = CellBasis(m, ElementTriP1())
        print(f"  Mesh: {m.nelements} elements, {m.nvertices} vertices")

        A = laplace.assemble(basis)
        b = unit_load.assemble(basis)
        u = solve(*condense(A, b, D=m.boundary_nodes()))

        errors = compute_errors(
            basis, u,
            exact=exact_u,
            grad_exact=exact_grad
        )

        errors_history.append(errors)
        elements_history.append(m.nelements)

        print(f"  L2 error: {errors.L2:.6e}")
        print(f"  H1 error: {errors.H1:.6e}")

        if errors.L2 < target_L2_error:
            print(f"\n  ✓ Target error achieved!")
            break

        refine_elems = refinement_suggestion(errors.element_indicators, theta=0.5)
        print(f"  Refining {len(refine_elems)} elements...")

        m = m.refined(refine_elems)
    else:
        print(f"\n  ✗ Maximum iterations reached without achieving target error")

    print("\n" + "-" * 60)
    print("Convergence Summary:")
    print("-" * 60)
    for i, (err, nelem) in enumerate(zip(errors_history, elements_history)):
        print(f"  Iteration {i+1}: {nelem:4d} elements, L2={err.L2:.6e}, H1={err.H1:.6e}")

    if len(errors_history) >= 2:
        h_ratio = elements_history[0] / elements_history[-1]
        L2_rate = np.log(errors_history[0].L2 / errors_history[-1].L2) / np.log(len(errors_history))
        print(f"\n  Approximate L2 convergence rate: {L2_rate:.2f}")

    return errors_history, elements_history


if __name__ == "__main__":
    print("=" * 60)
    print("scikit-fem Error Estimation Examples")
    print("=" * 60)

    example1_analytical_solution()
    example2_reference_solution()
    example3_multiphysics()
    example4_refinement_strategies()
    example5_adaptive_loop()

    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)
