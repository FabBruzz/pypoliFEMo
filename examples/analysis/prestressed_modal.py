from cube_model import export_vtk, model_and_load, show_deformed
from pypolifemo import ModalSpec, StaticSpec, run_analysis

model, fixed, load = model_and_load()
preload = run_analysis(model, StaticSpec("preload", load, fixed))
result = run_analysis(
    model, ModalSpec("prestressed", 6, fixed, "preload"), results={"preload": preload}
)
print(result.frequencies)
export_vtk(result, directory="results", screenshot="results/prestressed_modal.png")
show_deformed(
    result.assembly,
    result.modes[:, 0],
    scalar_name="prestressed mode 1 displacement",
    title=f"Prestressed mode 1: {result.frequencies[0]:.2f} Hz",
)
