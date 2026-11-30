from cube_model import export_vtk, model_and_load, show_deformed
from pypolifemo import ModalSpec, run_analysis

model, fixed, _ = model_and_load()
result = run_analysis(model, ModalSpec("modal", 6, fixed))
print(result.frequencies)
export_vtk(result, directory="results", screenshot="results/modal.png")
show_deformed(
    result.assembly,
    result.modes[:, 0],
    scalar_name="mode 1 displacement",
    title=f"Mode 1: {result.frequencies[0]:.2f} Hz",
)
