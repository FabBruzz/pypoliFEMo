import numpy as np
from cube_model import export_vtk, model_and_load, show_deformed
from pypolifemo import CampbellSpec, run_analysis

model, fixed, _ = model_and_load()
result = run_analysis(
    model,
    CampbellSpec("campbell", np.linspace(0, 500, 6), 4, "stationary", False, fixed),
)
print(result.frequencies)
export_vtk(
    result, directory="results", mode_indices=[0], screenshot="results/campbell.png"
)
show_deformed(
    model.assemble(),
    result.modes[-1][:, 0],
    scalar_name="Campbell branch 1 displacement",
    title=f"Campbell branch 1 at {result.speeds[-1]:.0f} rad/s",
)
