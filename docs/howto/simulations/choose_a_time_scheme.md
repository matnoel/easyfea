(howto-choose-a-time-scheme)=

# Choose a time scheme

Set the time integration of a transient {py:class}`~easyfea.simulations._Simu`: the algorithm, the time step `dt`, and the state it starts from.

A new simulation is elliptic (static) by default: {py:meth}`~easyfea.simulations._Simu.solve` returns the static solution, and {py:attr}`~easyfea.simulations._Simu.time_scheme` shows the scheme in use.

______________________________________________________________________

(howto-choose-a-time-scheme-problems)=

## Elliptic, parabolic, hyperbolic

| Problem    | System                                                                  | Set with                                                              |
| ---------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Elliptic   | $\Krm \, \urm = \Frm$                                                   | {py:meth}`~easyfea.simulations._Simu.set_solver_elliptic_algorithm`   |
| Parabolic  | $\Krm \, \urm + \Crm \, \vrm = \Frm$                                    | {py:meth}`~easyfea.simulations._Simu.set_solver_parabolic_algorithm`  |
| Hyperbolic | $\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm$                     | {py:meth}`~easyfea.simulations._Simu.set_solver_hyperbolic_algorithm` |

Once a parabolic or hyperbolic scheme is set, each {py:meth}`~easyfea.simulations._Simu.solve` advances the simulation by one step `dt`; call {py:meth}`~easyfea.simulations._Simu.save_iter` to keep it.

______________________________________________________________________

(howto-choose-a-time-scheme-parabolic)=

## Parabolic schemes

{py:meth}`~easyfea.simulations._Simu.set_solver_parabolic_algorithm` integrates $\urm^{n+1} = \urm^n + \dt \, \vrm^{n+\alpha}$
with `alpha` in ]0, 1]: `1` is backward Euler (first order), `1/2` Crank-Nicolson (second order, the default).

______________________________________________________________________

(howto-choose-a-time-scheme-hyperbolic)=

## Hyperbolic schemes

{py:meth}`~easyfea.simulations._Simu.set_solver_hyperbolic_algorithm` takes a class of
{py:mod}`easyfea.simulations.time_schemes.hyperbolic`, imported with `from easyfea.simulations import time_schemes`:

- {py:class}`~easyfea.simulations.time_schemes.hyperbolic.Newmark`: the default, average acceleration, second order; `beta` must be positive.
- {py:class}`~easyfea.simulations.time_schemes.hyperbolic.HHT`: Newmark with numerical damping of the high frequencies, `alpha` in [0, 1/3] (0 is Newmark).
- {py:class}`~easyfea.simulations.time_schemes.hyperbolic.Midpoint`: second order, no parameter.
- {py:class}`~easyfea.simulations.time_schemes.hyperbolic.EulerImplicit`: first order, dissipative, no parameter.
- {py:class}`~easyfea.simulations.time_schemes.hyperbolic.EulerExplicit`: first order, no parameter.

______________________________________________________________________

(howto-choose-a-time-scheme-dt)=

## Time step and initial state

`dt` is strictly positive; to change it, call the setter again. A simulation starts at $\urm = \vrm = \arm = 0$.
For another state, solve once with the elliptic scheme, then set the transient scheme and release the load.

Worked examples of the gallery:

- {ref}`sphx_glr_examples_scalar_heat_heat2.py`: a transient parabolic problem with `alpha=0.5`.
- {ref}`sphx_glr_examples_mechanics_elastic_elas9.py`: a dynamic elastic cantilever with the default Newmark.
- {ref}`sphx_glr_examples_mechanics_elastic_elas10.py`: wave propagation with Newmark, `beta` and `gamma` given.
- {ref}`sphx_glr_examples_mechanics_hyperelastic_hyperelas4.py`: a dynamic hyperelastic cantilever with the default Newmark.

______________________________________________________________________

## Pitfalls

```{warning}
- **EasyFEA does not store the time.** The simulation only keeps the state of the step; you track the time yourself (`t += dt`) in your loop.
- **Bad values raise `AssertionError`.** `dt <= 0`, `beta <= 0` ({py:class}`~easyfea.simulations.time_schemes.hyperbolic.Newmark`), `alpha` outside ]0, 1] (parabolic) or [0, 1/3] ({py:class}`~easyfea.simulations.time_schemes.hyperbolic.HHT`). A `scheme` that is not a {py:mod}`~easyfea.simulations.time_schemes.hyperbolic` class raises `TypeError`.
- **`rho` defaults to 1.** Set it in the units of `E` and `dt`; the mass term and the heat capacity both scale with it.
```

______________________________________________________________________

Next: {ref}`howto-choose-a-solver` for the linear solver, {ref}`howto-choose-a-nonlinear-strategy` when the
problem is nonlinear, and {ref}`howto-create-heat-model` for a scalar problem.
