"""Generate headless VTK, PNG, HTML, and Matplotlib outputs for the cube demos."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cube_model import model_and_load
from pypolifemo import CampbellSpec, ModalSpec, StaticSpec, run_analysis, write_vtk_result
from pypolifemo.visualization import plot_campbell, plot_modes


output = Path(__file__).with_name("generated_visuals")
output.mkdir(exist_ok=True)
model, fixed, load = model_and_load()

static = run_analysis(model, StaticSpec("static", load, fixed))
write_vtk_result(
    static,
    output,
    screenshot=output / "static_stress.png",
    html=output / "static_stress.html",
    deformation_scale=2.0e6,
)

modal = run_analysis(model, ModalSpec("modal", 6, fixed))
write_vtk_result(
    modal,
    output,
    mode_indices=[0, 1],
    screenshot=output / "mode_1.png",
    deformation_scale=0.1,
)
plot_modes(modal.frequencies)
plt.savefig(output / "modal_spectrum.png", dpi=160, bbox_inches="tight")
plt.close()

campbell = run_analysis(
    model,
    CampbellSpec("campbell", np.linspace(0.0, 500.0, 6), 4, "stationary", False, fixed),
)
write_vtk_result(
    campbell,
    output,
    mode_indices=[0],
    screenshot=output / "campbell_mode_1.png",
    deformation_scale=0.1,
)
plot_campbell(campbell)
plt.savefig(output / "campbell_diagram.png", dpi=160, bbox_inches="tight")
plt.close()

print(f"Wrote visual outputs to {output}")
