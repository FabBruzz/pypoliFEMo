from cube_model import export_vtk, model_and_load, show_deformed
from pypolifemo import BucklingSpec, StaticSpec, run_analysis

model, fixed, load = model_and_load()
preload = run_analysis(model, StaticSpec("preload", load, fixed))
result = run_analysis(
    model, BucklingSpec("buckling", "preload", 3, fixed), results={"preload": preload}
)
print(result.load_factors)
export_vtk(result, directory="results", screenshot="results/buckling.png")
show_deformed(
    preload.assembly,
    result.modes[:, 0],
    scalar_name="buckling mode 1 displacement",
    title=f"Buckling mode 1: load factor {result.load_factors[0]:.3g}",
)
