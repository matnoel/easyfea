(howto-create-hyperelastic-model)=

# Create a hyperelastic model

Pick a hyperelastic law and set its parameters.

## {py:class}`~easyfea.models.mechanics.hyperelastic.NeoHookean`

```python
from easyfea import models

mat = models.mechanics.hyperelastic.NeoHookean(K=100000)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.MooneyRivlin`

```python
from easyfea import models

mat = models.mechanics.hyperelastic.MooneyRivlin(K1=80000, K2=20000, K=0.0)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.SaintVenantKirchhoff`

```python
from easyfea import models

E, nu = 210000.0, 0.3
lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu    = E / (2 * (1 + nu))

mat = models.mechanics.hyperelastic.SaintVenantKirchhoff(lmbda=lmbda, mu=mu)
```

## {py:class}`~easyfea.models.mechanics.hyperelastic.HolzapfelOgden`

For fiber-reinforced soft tissues with two fiber families:

```python
import numpy as np
from easyfea import models

mat = models.mechanics.hyperelastic.HolzapfelOgden(
    C0=0.059, C1=8.0, C2=0.0,
    C3=18.6, C4=16.5, C5=0.0,
    C6=0.0, C7=0.0,
    K=100.0,
    Mu1=0.059, Mu2=0.059,
    T1=np.array([1, 0, 0]),   # fiber direction 1
    T2=np.array([0, 1, 0]),   # fiber direction 2
)
```
