(howto-animate-results)=

# Animate results

Create animations from a result field or from a custom frame function.

## Create an animation (matplotlib)

{py:func}`~easyfea.viz.matplotlib.create_movie_simu` generates an animation directly
from a named result field:

```python
viz.matplotlib.create_movie_simu(simu, "uy", folder=folder_save, filename="animation.gif")
```

For custom frame content, use {py:func}`~easyfea.viz.matplotlib.create_movie_func` with
a user-defined function. The function receives the matplotlib figure and the frame index
`i`:

```python
import numpy as np

iterations = np.arange(0, simu.num_iterations, max(1, simu.num_iterations // 20))

def func(fig, i):
    fig.clear()
    ax = fig.add_subplot(111)
    simu.set_iter(iterations[i])
    viz.matplotlib.plot(simu, "uy", ax=ax)

viz.matplotlib.create_movie_func(func, iterations.size, folder_save, "animation.gif")
```

## Create an animation (PyVista)

{py:func}`~easyfea.viz.pyvista.create_movie_simu` generates an animation directly from a
named result field:

```python
viz.pyvista.create_movie_simu(simu, "uy", folder=folder_save, filename="animation.gif")
```

For custom frame content, use {py:func}`~easyfea.viz.pyvista.create_movie_func` with a
user-defined function. The function receives the PyVista plotter and the frame index
`i`:

```python
import numpy as np

iterations = np.arange(0, simu.num_iterations, max(1, simu.num_iterations // 20))

def func(plotter, i):
    simu.set_iter(iterations[i])
    viz.pyvista.plot(simu, "damage", plotter=plotter, clim=(0, 1))

viz.pyvista.create_movie_func(func, iterations.size, folder_save, "damage.gif")
```
