(simulations-inelastic)=

# Inelastic simulations

How {py:class}`~easyfea.simulations.mechanics.Inelastic` solves a material with history.

{py:class}`~easyfea.simulations.mechanics.Inelastic` covers materials whose stress
depends on the *history* of strain — plasticity, viscoplasticity, viscoelasticity — so
it carries internal variables `z` from one converged step to the next. It solves **two
nested problems**.

*Globally*, a Newton-Raphson on the displacement, exactly as any nonlinear simulation:
assemble $\Krm_T = \int \Brm^T \Crm_{alg} \Brm$ and the residual $-\int \Brm^T \Sig$,
solve, repeat.

*Locally*, at every quadrature point, the material is a
{py:class}`~easyfea.models.mechanics.inelastic._Behavior`: one `Update(eps, z, dt)`
written at one 3D point in `jax.numpy`, returning the stress and the new internal state.
EasyFEA lifts it to every quadrature point (`vmap`), derives $\Crm_{alg}$ by `jacfwd`
through `Update`, pads plane strain, and under plane stress solves $\varepsilon_{zz}$ at
each point so that $\sigma_{zz} = 0$, the tangent going through that solve too.

A return mapping is a {py:func}`~easyfea.models.mechanics.inelastic.newton` on the
internal state increments, differentiable through its root, so the consistent tangent
needs no hand-written Jacobian.
{py:class}`~easyfea.models.mechanics.inelastic.Plasticity` writes

$$
\begin{aligned}
r_p &= \Delta\Eps^p - \Delta p\, \Nrm, \qquad \Nrm = \dpartial{f}{\Sig} \\
r_f &= f(\Sig, R(p_n + \Delta p)) / \sigma_y
\end{aligned}
$$

with $\Nrm$ from `jax.grad` of the surface;
{py:class}`~easyfea.models.mechanics.inelastic.Norton` subtracts the overstress its
creep rate sustains from $r_f$, and
{py:class}`~easyfea.models.mechanics.inelastic.Chaboche` reads the surface at
$\Sig - \Xrm$ and adds one row per back-stress. A point on the surface flows, so that it
gets the loading tangent whatever the roundoff in $f$.

A converged {py:func}`~easyfea.simulations._Simu.solve` is a step: it commits the
internal variables, which the next step integrates from and results read, the stress
being `stress` at the committed ones. {py:func}`~easyfea.simulations._Simu.save_iter`
only records them, so it can be skipped on some steps;
{py:func}`~easyfea.simulations._Simu.set_iter` restarts from a saved one. The kernel is
compiled on the first step, which costs about a second.

External variables a behavior declares, such as a temperature, are given by
{py:func}`~easyfea.simulations._Simu.set_external` as scalars or nodal fields, e.g.
`simu.set_external(T=heat.heat)`, and kept until changed; a converged `Solve` commits
them with the internal variables, so results read those of the last step.

The displacement can use another order than the mesh (see {ref}`howto-use-function-spaces`):
the internal variables then live at the quadrature points of the displacement's
elements.

```{seealso}
- {ref}`easyfea-examples-inelasticity`
- {py:mod}`Inelastic models <easyfea.models.mechanics.inelastic>` — the shipped behaviors
- {ref}`howto-create-my-inelastic-behavior`
```
