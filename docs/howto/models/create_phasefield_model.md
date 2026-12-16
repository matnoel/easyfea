(howto-create-phasefield-model)=

# Create a phase-field model

Set the fracture parameters of a phase-field simulation.

{py:class}`~easyfea.models.mechanics.fracture.phasefield.PhaseField` holds the fracture
parameters. The elastic model stays separate and goes to the simulation with it:

```python
from easyfea import models
from easyfea.models.mechanics.fracture import phasefield as pf

mat_elas = models.mechanics.elastic.Isotropic(E=210000, v=0.3)

pfm = pf.PhaseField(
    Gc=0.07,   # critical energy release rate [J/m²]
    l0=0.01,   # half crack width [m]
    split=pf.split.Bourdin(),   # energy split
    regularization=pf.regularization.AT2(),
)
```
