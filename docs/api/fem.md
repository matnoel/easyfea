(fem)=

# fem

The {py:mod}`easyfea.fem` module creates and manages finite element meshes: geometry
objects from {py:mod}`~easyfea.geoms` go to the {py:class}`~easyfea.fem.Mesher`, which
produces the {py:class}`~easyfea.fem.Mesh`. It also holds the element types, quadratures,
operators and fields used to integrate forms.

```{seealso}
- {ref}`concepts-mesh`: what a mesh holds and how to get one
- {ref}`fem-operators` and {ref}`fem-fields`: the operators, fields and forms
- {ref}`howto-create-mesh` and {ref}`howto-import-mesh`
- {ref}`easyfea-examples-meshes` examples
```
