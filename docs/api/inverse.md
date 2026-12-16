(inverse)=

# inverse

The {py:mod}`easyfea.inverse` module identifies a field from measured data. It contains
{py:mod}`easyfea.inverse.dic`, for digital image correlation (DIC): the measurement of a
displacement field from images.

DIC is not a simulation: {py:class}`~easyfea.inverse.dic.DIC` is not a
{py:class}`~easyfea.simulations._Simu`. It is built from a 2D
{py:class}`~easyfea.fem.Mesh` whose coordinates are in pixels and from a reference
image, and {py:func}`~easyfea.inverse.dic.DIC.solve` returns the displacement of a
deformed image.

```python
from easyfea.inverse import dic
```

With this module, you can:

- Correlate images with {py:class}`~easyfea.inverse.dic.DIC`.
- Reload a saved analysis with {py:func}`~easyfea.inverse.dic.load_dic`.

```{seealso}
- {ref}`easyfea-examples-dic`
```

## inverse API

```{eval-rst}
.. automodule:: easyfea.inverse
    :imported-members:
.. automodule:: easyfea.inverse.dic
    :imported-members:
```
