# Gmsh import

`pypolifemo.io.read_gmsh()` reads a native Gmsh `.msh` model through Gmsh's
Python API. Install the optional reader dependency first:

```powershell
python -m pip install gmsh
```

Gmsh is a mesher, not a structural pre-processor: it stores named *physical
groups*, but does not create SPC, RBE2, or RBE3 entities. This reader preserves
all named physical groups and interprets only the rules explicitly supplied by
the user.

## Supported elements

| Gmsh element | pypoliFEMo family |
| --- | --- |
| Hexahedron 8 | `HEXA8` |
| Prism 6 | `CPENTA6` |
| Hexahedron 20 (serendipity) | `HEXA20` |
| Prism 15 (serendipity) | `CPENTA15` |

Tetrahedra, pyramids, complete quadratic Hexahedron 27 and Prism 18 elements,
and a mixture of first- and second-order solids are intentionally rejected.

The importer converts Gmsh's Hexahedron 20 midside ordering to the internal
pypoliFEMo convention. No manual connectivity renumbering is required.

For the 20- and 15-node forms, generate serendipity elements, e.g.
`Mesh.SecondOrderIncomplete = 1; Mesh.ElementOrder = 2;` in a `.geo` file.

## Physical-group convention

- A named **physical volume** selects a material.
- A named physical surface, curve, or point can select nodes for an SPC.
- A slave physical group plus a one-node master physical point can create an
  `RBE2`.

Use physical names rather than numeric tags: names make mesh revisions robust.

```python
from pypolifemo import assemble
from pypolifemo.io import GmshMaterial, RBE2Group, read_gmsh

deck = read_gmsh(
    "hexa8_brick.msh",
    materials={"MAT_STEEL": GmshMaterial(210e9, 0.30, 7850.0)},
    boundary_conditions={"BC_FIXED": (1, 2, 3)},
)

# Assemble ordinary solid matrices (three translational DOFs per node).
result = assemble(
    deck.nodes, deck.elements, deck.E, deck.nu, deck.rho,
    order=deck.order, elem_material=deck.elem_material,
)
```

`deck.physical_groups["BC_FIXED"].node_ids` exposes the selected nodes even if
you do not want an automatic `ModelConnections` object.

The current `connections=` assembly path uses a six-DOF layout for its shell
and connection support. Solid SPCs should therefore normally be applied in the
analysis/solver layer from the exported node set. Do not pass a solid-only
`deck.connections` to `assemble()` unless your six-DOF solve handles the
unconnected rotational DOFs.

## Generate the included examples

From `pythonport`:

```powershell
gmsh examples/gmsh/hexa8_brick.geo -3 -o hexa8_brick.msh
gmsh examples/gmsh/penta6_block.geo -3 -o penta6_block.msh
```

`hexa8_brick.geo` creates one structured Hexa8. `penta6_block.geo` extrudes a
triangle into a Prism6. Add the second-order options above before `Mesh 3;` to
exercise Hexa20/Penta15 import.

For the official Gmsh tutorial meshes, download the Gmsh distribution and use
`tutorials/t6.geo` for transfinite hex meshes or `tutorials/t3.geo` for
extruded/recombined meshes.
