# Rotordynamic reproducibility tutorials

These tutorials exercise experimental validation/demo workflows. They do not
extend the validated Hexa8 structural matrix claim. Fixture redistribution
status is tracked in [fixture provenance](fixture-provenance.md).

## Jeffcott stationary-frame Campbell sweep

From `pythonport`, install the package and run:

```powershell
python -m pip install -e ".[dev]"
python examples\ansys\Jeffcott_Campbell.py
python examples\ansys\compare_campbell.py
```

The Python run imports `examples/ansys/Jeffcott.cdb`, applies the named end
constraints, solves 20 modes from 0 to 6000 RPM in 200 RPM increments, and
writes `examples/ansys/results/Jeffcott_pypolifemo/` CSV/JSON/NPZ outputs.
`compare_campbell.py` overlays them with the ANSYS CSV when cleared reference
data is available. The workflow includes stationary-frame `omega * G`, excludes
Coriolis and prestress, and uses mass normalization.

To regenerate the commercial reference, use the command documented in
`Jeffcott_Campbell.inp` with an appropriately licensed ANSYS installation.

## Updated-geometry thin-ring Campbell sweep

```powershell
python -m pip install -e ".[dev,viz]"
python examples\ansys\Thinring_NL_Campbell.py
```

This runs 40 modes over 0--6000 RPM in 200 RPM increments (the nominal-zero
point uses 0.1 rad/s to avoid branch-sort ambiguity). It creates a centrifugal
preload, recovers stress, updates geometry, rebuilds rotating matrices, and
solves with Coriolis included. Outputs are CSV, JSON, NPZ, matrix-diagonal
summaries, and optional images under `examples/ansys/results/Thinring_pypolifemo/`.

Reference APDL commands, sign conventions, and output names are documented in
`Thinring_Prestress_Coriolis_1000rpm.inp` and `Thinring_NL_Campbell_CSV.inp`.
Do not publish generated commercial-reference comparisons until their source
fixtures have cleared the provenance register.
