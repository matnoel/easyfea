.. _easyfea-examples-beam:

Euler-Bernoulli and Timoshenko beam simulations
===============================================

Contains examples for ``static`` and ``dynamic`` simulations.

Both Euler-Bernoulli (default, cubic Hermitian) and Timoshenko (pure Lagrange + assumed shear strain, as selective reduced integration) elements are supported. Chosen per beam via ``models.mechanics.structural.beam.Isotropic(..., formulation=models.mechanics.structural.beam.formulations.Timoshenko)`` — see ``Beam2`` for a worked example.
