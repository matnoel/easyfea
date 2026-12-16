.. _easyfea-examples-inelasticity:

Inelastic simulations
=====================

Small-strain materials whose stress depends on the history of strain: plasticity, viscoplasticity and
viscoelasticity, driven by :py:class:`~easyfea.simulations.mechanics.Inelastic`.
:py:class:`~easyfea.models.mechanics.inelastic.MaterialPoint` runs a behavior at one point, with no mesh.

.. note::
    Behaviors rely on `JAX <https://docs.jax.dev>`_, an optional dependency: ``pip install easyfea[jax]``.

:ref:`sphx_glr_examples_mechanics_inelastic_thermo_elasticity.py` writes its own behavior.
