.. _easyfea-examples-cardiacelastodynamics:

Cardiac elasto-dynamics
=======================

Contains passive + active hyperelastic simulations of an ellipsoidal left-ventricle model and of a bi-ventricular model.

Combines a ``Holzapfel-Ogden`` constitutive law (orthotropic, fiber + sheet directions), an ``active stress`` along the fiber direction, and a ``following pressure`` on the endocardial surface. Time integration uses the midpoint hyperbolic scheme.

The shared code is split by role: ``mesh`` builds the meshes and the fiber/sheet fields, ``load`` the active-stress and pressure time histories, and ``simu`` the material and the ventricle simulations, made from the packaged :py:class:`~easyfea.simulations.mechanics.Hyperelastic` simulation as in :ref:`howto-extend-a-simulation`.
