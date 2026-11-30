# Linear analysis examples

Run these scripts from this directory after installing the package in editable
mode. `static_cantilever.py`, `modal_cantilever.py`, and `prestressed_modal.py`
form the basic static/mode/preload sequence. `campbell.py` demonstrates a
stationary-frame speed sweep; switch `frame` to `rotating` and `prestress` to
`True` to exercise the other Campbell variants. `harmonic.py` and `buckling.py`
demonstrate the additional frequency-response and linearized buckling paths.

Every 3D example opens a PyVista window after solving: static plots a deformed
von Mises-stress field, modal/prestressed-modal/buckling plot their first mode,
harmonic plots the peak response, and Campbell plots the first tracked branch
at the final speed. Install the optional visualization dependencies first:

```powershell
python -m pip install -e ".[viz]"
```

The scripts also write VTK XML output beneath `results/`: one `.vtu` per
result state and a `.pvd` collection for ParaView. The static example adds a
PNG screenshot and self-contained HTML view; the other examples add a PNG for
their first exported state. Without PyVista, the numerical solve still runs and
the examples report that visualization/export was skipped.

To generate a non-interactive gallery of VTK, PNG, HTML, modal-spectrum, and
Campbell outputs without opening a window, run:

```powershell
$env:PYVISTA_OFF_SCREEN = "true"
$env:MPLCONFIGDIR = "$PWD\.matplotlib-cache"
python examples/analysis/generate_visuals.py
```

The deliberately small Hexa8 model makes each script fast enough to inspect
and adapt. For a second example per sequence, replace `cube_model` with a BDF,
APDL, or Gmsh-derived `AnalysisModel`; `docs/analysis.md` shows the BDF path.
