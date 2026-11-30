from cube_model import export_vtk, model_and_load, show_deformed
from pypolifemo import StaticSpec, export_result, run_analysis, von_mises

model, fixed, load = model_and_load()
result = run_analysis(model, StaticSpec("static", load, fixed))
print(result.displacement)
export_result(result, "results")
export_vtk(
    result,
    directory="results",
    screenshot="results/static.png",
    html="results/static.html",
)
recovery = result.recovery()
show_deformed(
    result.assembly,
    result.displacement,
    scalar=von_mises(recovery.nodal_stresses),
    scalar_name="von Mises stress [Pa]",
    title="Static deformation and von Mises stress",
)
