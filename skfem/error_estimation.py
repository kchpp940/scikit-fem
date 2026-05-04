"""Error estimation and adaptive mesh refinement suggestions.

This module provides functions for:
- Computing L2 and H1 errors between numerical and exact/reference solutions
- Computing element-wise error distributions
- Computing global error indicators
- Suggesting elements for mesh refinement

Notes
-----
1. **Supported basis types**: Currently only supports scalar basis (ElementTriP1, ElementTriP2, etc.).
   Vector fields (ElementVector) and composite elements (ElementComposite) are NOT YET SUPPORTED.

2. **Reference solution comparison**: Currently limited to the SAME basis:
   - Use `reference` parameter with a solution vector on the same basis
   - Use `exact` parameter for analytical solutions (callable or array at quadrature points)
   - Different mesh or different order basis comparisons are not yet supported

Examples
--------
>>> import numpy as np
>>> from skfem import *
>>> from skfem.models.poisson import laplace, unit_load
>>> from skfem.error_estimation import compute_errors, refinement_suggestion

# Example 1: Error evaluation with analytical solution
>>> m = MeshTri().refined(3)
>>> basis = CellBasis(m, ElementTriP1())
>>> A = laplace.assemble(basis)
>>> b = unit_load.assemble(basis)
>>> u = solve(*condense(A, b, D=m.boundary_nodes()))

# Define analytical solution and its gradient
>>> def exact_solution(x):
...     return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])
>>> def exact_gradient(x):
...     return np.array([
...         np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
...         np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
...     ])

# Compute errors
>>> errors = compute_errors(basis, u, exact=exact_solution, grad_exact=exact_gradient)
>>> print(f"L2 error: {errors.L2:.6f}")
>>> print(f"H1 error: {errors.H1:.6f}")

# Get refinement suggestions
>>> refine_elems = refinement_suggestion(errors.element_L2, theta=0.5)
>>> print(f"Number of elements to refine: {len(refine_elems)}")

# Example 2: Error evaluation with reference solution (same basis)
# Use a higher-resolution solution on the same basis as reference
>>> errors_ref = compute_errors(basis, u, reference=u_reference)
"""

from typing import Callable, Dict, List, Optional, Union
from dataclasses import dataclass

import numpy as np
from numpy import ndarray

from skfem.assembly.basis import AbstractBasis
from skfem.element import DiscreteField, ElementComposite, ElementVector


@dataclass
class ErrorSummary:
    """Summary of error estimation results.

    Attributes
    ----------
    L2
        The L2 norm of the error.
    H1
        The H1 norm of the error (includes gradient).
    element_L2
        Element-wise L2 error contributions (shape: (nelements,)).
    element_H1
        Element-wise H1 error contributions (shape: (nelements,)).
    element_indicators
        Combined error indicators for each element (sqrt(L2^2 + H1^2)).
    global_indicator
        Global error indicator (sum of element_indicators).
    ncomponents
        Number of components in the solution. Currently always 1
        (only scalar basis is supported).
    component_errors
        Error information for each component. Currently always None
        (only scalar basis is supported).
    """
    L2: float
    H1: float
    element_L2: ndarray
    element_H1: ndarray
    element_indicators: ndarray
    global_indicator: float
    ncomponents: int = 1
    component_errors: Optional[List[Dict[str, Union[float, ndarray]]]] = None


def _interpolate_function(basis: AbstractBasis,
                          fun: Callable,
                          is_gradient: bool = False) -> ndarray:
    """Interpolate a function at quadrature points.

    Parameters
    ----------
    basis
        The basis object.
    fun
        The function to interpolate.
    is_gradient
        If True, the function returns a gradient (vector) value.

    Returns
    -------
    ndarray
        The function values at quadrature points.
    """
    x = basis.global_coordinates()
    x_arr = np.array(x)

    val = fun(x_arr)

    if is_gradient:
        if isinstance(val, ndarray):
            if val.shape[0] != basis.mesh.dim():
                raise ValueError(f"Gradient function must return array of "
                               f"shape ({basis.mesh.dim()}, ...), got {val.shape}")
        else:
            raise ValueError("Gradient function must return numpy array")
    return val


def _compute_component_errors(basis: AbstractBasis,
                              uh: DiscreteField,
                              u_exact: Optional[Union[Callable, ndarray]] = None,
                              du_exact: Optional[Union[Callable, ndarray]] = None) -> Dict[str, Union[float, ndarray]]:
    """Compute errors for a single component.

    Parameters
    ----------
    basis
        The basis object.
    uh
        The interpolated numerical solution.
    u_exact
        The exact solution (callable or array at quadrature points).
    du_exact
        The exact gradient (callable or array at quadrature points).

    Returns
    -------
    dict
        Dictionary containing:
        - 'L2': Global L2 error
        - 'H1': Global H1 error
        - 'element_L2': Element-wise L2 errors
        - 'element_H1': Element-wise H1 errors
        - 'element_indicators': Combined error indicators
    """
    dx = basis.dx
    uh_arr = np.array(uh)
    uh_grad = uh.grad

    if callable(u_exact):
        u_exact_arr = _interpolate_function(basis, u_exact, is_gradient=False)
        if du_exact is not None and callable(du_exact):
            du_exact_arr = _interpolate_function(basis, du_exact, is_gradient=True)
        else:
            du_exact_arr = None
    elif isinstance(u_exact, ndarray):
        u_exact_arr = u_exact
        du_exact_arr = du_exact if isinstance(du_exact, ndarray) else None
    else:
        raise ValueError("Must provide exact solution (callable or array at quadrature points)")

    error_L2 = uh_arr - u_exact_arr

    element_L2 = np.sqrt(np.sum(error_L2 ** 2 * dx, axis=1))
    global_L2 = np.sqrt(np.sum(element_L2 ** 2))

    if uh_grad is not None and du_exact_arr is not None:
        error_H1_sq = np.zeros_like(element_L2)
        for i in range(uh_grad.shape[0]):
            error_H1_sq += np.sum((uh_grad[i] - du_exact_arr[i]) ** 2 * dx, axis=1)

        element_H1 = np.sqrt(error_H1_sq)
        global_H1 = np.sqrt(np.sum(element_H1 ** 2))
    else:
        element_H1 = np.zeros_like(element_L2)
        global_H1 = 0.0

    element_indicators = np.sqrt(element_L2 ** 2 + element_H1 ** 2)

    return {
        'L2': float(global_L2),
        'H1': float(global_H1),
        'element_L2': element_L2,
        'element_H1': element_H1,
        'element_indicators': element_indicators,
    }


def compute_errors(basis: AbstractBasis,
                   solution: ndarray,
                   exact: Optional[Union[Callable, ndarray]] = None,
                   grad_exact: Optional[Union[Callable, ndarray]] = None,
                   reference: Optional[ndarray] = None) -> ErrorSummary:
    """Compute L2 and H1 errors between numerical and exact/reference solutions.

    Supports two main use cases for SCALAR basis:
    1. With analytical solution: provide `exact` (callable or ndarray at quadrature points)
       and optionally `grad_exact` for H1 error
    2. With reference solution on the SAME basis: provide `reference` as a solution vector

    .. note::
        Currently only supports **scalar basis** (ElementTriP1, ElementTriP2, etc.).
        Vector fields (ElementVector) and composite elements (ElementComposite)
        are NOT YET SUPPORTED and will raise NotImplementedError.

    Parameters
    ----------
    basis
        The basis used for the numerical solution. Must be a scalar basis.
    solution
        The numerical solution vector.
    exact
        The exact/analytical solution. Can be:
        - A callable that takes coordinates (shape: (dim, nelems, nquad))
          and returns values (shape: (nelems, nquad))
        - An ndarray of values at quadrature points
    grad_exact
        The exact gradient. Can be:
        - A callable that takes coordinates and returns gradient values
          (shape: (dim, nelems, nquad))
        - An ndarray of gradient values at quadrature points
    reference
        Reference solution vector on the SAME basis. When provided,
        `exact` and `grad_exact` are ignored. The reference is interpolated
        to quadrature points for error computation.

    Returns
    -------
    ErrorSummary
        A dataclass containing error information:
        - L2: Global L2 error norm
        - H1: Global H1 error norm
        - element_L2: Element-wise L2 error contributions
        - element_H1: Element-wise H1 error contributions
        - element_indicators: Combined error indicators for refinement
        - global_indicator: Sum of element indicators
        - ncomponents: Number of solution components (always 1 for scalar basis)
        - component_errors: Component-wise errors (always None for scalar basis)

    Raises
    ------
    ValueError
        If neither `exact` nor `reference` is provided.
    NotImplementedError
        If the basis is a vector field (ElementVector) or composite element
        (ElementComposite), which are not yet supported.

    Examples
    --------
    >>> # With analytical solution
    >>> def exact_u(x):
    ...     return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])
    >>> def exact_grad(x):
    ...     return np.array([
    ...         np.pi * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]),
    ...         np.pi * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
    ...     ])
    >>> errors = compute_errors(basis, u, exact=exact_u, grad_exact=exact_grad)

    >>> # With reference solution (same basis)
    >>> # Use a more accurate solution on the same basis as reference
    >>> errors = compute_errors(basis, u, reference=u_reference)
    """
    if exact is None and reference is None:
        raise ValueError("Must provide either `exact` or `reference` parameter")

    is_vector = isinstance(basis.elem, ElementVector)
    is_composite = isinstance(basis.elem, ElementComposite)

    if is_vector:
        raise NotImplementedError(
            "Vector field basis (ElementVector) is not yet supported. "
            "Currently only scalar basis is supported."
        )
    if is_composite:
        raise NotImplementedError(
            "Composite element (ElementComposite) is not yet supported. "
            "Currently only scalar basis is supported."
        )

    dfs = basis.interpolate(solution)

    if reference is not None:
        reference_dfs = basis.interpolate(reference)
        u_exact_arr = np.array(reference_dfs)
        du_exact_arr = reference_dfs.grad if reference_dfs.grad is not None else None
        result = _compute_component_errors(
            basis, dfs,
            u_exact=u_exact_arr,
            du_exact=du_exact_arr
        )
    else:
        result = _compute_component_errors(
            basis, dfs,
            u_exact=exact,
            du_exact=grad_exact
        )

    element_indicators = result['element_indicators']
    global_indicator = float(np.sum(element_indicators))

    return ErrorSummary(
        L2=result['L2'],
        H1=result['H1'],
        element_L2=result['element_L2'],
        element_H1=result['element_H1'],
        element_indicators=element_indicators,
        global_indicator=global_indicator,
        ncomponents=1,
        component_errors=None,
    )


def refinement_suggestion(element_indicators: ndarray,
                           theta: float = 0.5,
                           max_elems: Optional[int] = None,
                           strategy: str = 'maximum') -> ndarray:
    """Suggest elements for mesh refinement based on error indicators.

    Implements common adaptive refinement strategies:
    - 'maximum': Refine elements with indicator > theta * max_indicator
    - 'total': Refine elements with largest indicators until sum >= theta * total
    - 'fixed': Refine at most max_elems elements with largest indicators

    Parameters
    ----------
    element_indicators
        Element-wise error indicators from compute_errors().
    theta
        Threshold parameter (0 < theta < 1).
        - For 'maximum' strategy: fraction of maximum indicator
        - For 'total' strategy: fraction of total indicator sum
    max_elems
        Maximum number of elements to refine (used in 'fixed' strategy
        or as upper limit in other strategies).
    strategy
        The refinement strategy:
        - 'maximum': Use theta * max_indicator as threshold (default)
        - 'total': Accumulate largest indicators until sum >= theta * total
        - 'fixed': Select top max_elems elements

    Returns
    -------
    ndarray
        Indices of elements recommended for refinement.

    Examples
    --------
    >>> errors = compute_errors(basis, u, exact=exact_sol)
    >>> refine_elems = refinement_suggestion(errors.element_indicators, theta=0.5)
    >>> new_mesh = old_mesh.refined(refine_elems)

    >>> # Using 'total' strategy to refine 50% of total error
    >>> refine_elems = refinement_suggestion(errors.element_indicators,
    ...                                        theta=0.5, strategy='total')

    >>> # Using 'fixed' strategy to refine top 100 elements
    >>> refine_elems = refinement_suggestion(errors.element_indicators,
    ...                                        max_elems=100, strategy='fixed')
    """
    if strategy not in ['maximum', 'total', 'fixed']:
        raise ValueError(f"Unknown strategy: {strategy}. "
                         f"Use 'maximum', 'total', or 'fixed'.")

    if len(element_indicators) == 0:
        return np.array([], dtype=np.int32)

    if strategy == 'fixed':
        if max_elems is None:
            raise ValueError("max_elems must be specified for 'fixed' strategy")
        sorted_indices = np.argsort(element_indicators)[::-1]
        n_select = min(max_elems, len(sorted_indices))
        refine_elems = sorted_indices[:n_select]
    elif strategy == 'total':
        total = np.sum(element_indicators)
        target = theta * total
        sorted_indices = np.argsort(element_indicators)[::-1]
        sorted_indicators = element_indicators[sorted_indices]
        cumulative = np.cumsum(sorted_indicators)
        n_select = np.searchsorted(cumulative, target) + 1
        n_select = min(n_select, len(sorted_indices))
        if max_elems is not None:
            n_select = min(n_select, max_elems)
        refine_elems = sorted_indices[:n_select]
    else:
        max_val = np.max(element_indicators)
        threshold = theta * max_val
        refine_elems = np.nonzero(element_indicators > threshold)[0].astype(np.int32)

        if max_elems is not None and len(refine_elems) > max_elems:
            sorted_indices = np.argsort(element_indicators)[::-1]
            refine_elems = sorted_indices[:max_elems]

    return refine_elems.astype(np.int32)


def error_metrics(errors: ErrorSummary,
                  mesh_size: Optional[float] = None,
                  reference_mesh_size: Optional[float] = None,
                  reference_L2: Optional[float] = None,
                  reference_H1: Optional[float] = None) -> Dict[str, float]:
    """Compute additional error metrics and convergence rates.

    Parameters
    ----------
    errors
        ErrorSummary from compute_errors().
    mesh_size
        Current mesh size parameter (e.g., h = m.param()).
    reference_mesh_size
        Mesh size parameter for reference solution (for convergence rate).
    reference_L2
        L2 error at reference mesh size (for convergence rate).
    reference_H1
        H1 error at reference mesh size (for convergence rate).

    Returns
    -------
    dict
        Dictionary containing:
        - 'L2': L2 error
        - 'H1': H1 error
        - 'effectivity_index': Global indicator / L2 error (if available)
        - 'L2_rate': Convergence rate in L2 norm (if reference data provided)
        - 'H1_rate': Convergence rate in H1 norm (if reference data provided)

    Examples
    --------
    >>> metrics = error_metrics(errors, mesh_size=m.param())
    >>> print(f"Effectivity index: {metrics['effectivity_index']:.2f}")

    >>> # With reference data from previous refinement
    >>> metrics = error_metrics(errors, mesh_size=m.param(),
    ...                          reference_mesh_size=m_prev.param(),
    ...                          reference_L2=errors_prev['L2'],
    ...                          reference_H1=errors_prev['H1'])
    >>> print(f"L2 convergence rate: {metrics['L2_rate']:.2f}")
    """
    metrics = {
        'L2': errors.L2,
        'H1': errors.H1,
    }

    if errors.L2 > 0:
        metrics['effectivity_index'] = errors.global_indicator / errors.L2
    else:
        metrics['effectivity_index'] = 0.0

    if (reference_mesh_size is not None and mesh_size is not None and
            reference_L2 is not None and reference_H1 is not None):
        if reference_L2 > 0 and reference_H1 > 0 and mesh_size > 0 and reference_mesh_size > 0:
            h_ratio = reference_mesh_size / mesh_size
            metrics['L2_rate'] = np.log(reference_L2 / errors.L2) / np.log(h_ratio)
            metrics['H1_rate'] = np.log(reference_H1 / errors.H1) / np.log(h_ratio)

    return metrics
