import numpy as np
from cube_model import export_vtk, model_and_load, show_deformed
from pypolifemo import HarmonicSpec, run_analysis

model, fixed, load = model_and_load()
result = run_analysis(
    model, HarmonicSpec("frf", np.linspace(1, 100, 50), load, fixed, 1e-4)
)
print(abs(result.displacement[18]).max())
export_vtk(result, directory="results", screenshot="results/harmonic.png")
peak = np.argmax(np.abs(result.displacement[18]))
show_deformed(
    model.assemble(),
    result.displacement[:, peak],
    scalar_name="harmonic displacement",
    title=f"Harmonic response at {result.frequencies[peak]:.2f} Hz",
)
