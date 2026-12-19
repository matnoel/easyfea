(howto-create-heat-model)=

# Create a heat model

A {py:class}`~easyfea.models.scalar.Heat` model stores the conductivity and heat
capacity of a thermal problem, in {py:mod}`easyfea.models.scalar`.

```{seealso}
- {ref}`howto-choose-a-model`
```

A {py:class}`~easyfea.models.scalar.Heat` model is defined by conductivity `k` and, for
transient problems, heat capacity `c`:

```python
from easyfea import models

# static (k only)
mat = models.scalar.Heat(k=1.0)

# transient (k + c)
mat_transient = models.scalar.Heat(k=1.0, c=500.0)
```
