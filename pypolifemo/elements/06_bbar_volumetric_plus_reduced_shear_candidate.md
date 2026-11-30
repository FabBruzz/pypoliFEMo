# Candidate 06 - B-bar volumetric projection plus reduced shear substitution

## Intent

This candidate tests whether the "bubble" part of the MSC-style description is effectively a volumetric assumed-strain/B-bar correction rather than the direct normal EAS used in the HEXA8 implementation. It is a lower-priority candidate for the attached isotropic `nu=0.3` single element, but it is important for Poisson-ratio locking and nearly incompressible tests.

## Integration rule

Use the standard 3 triangle x 2 axial Gauss rule.

## Step 1 - reduced shear substitution

Use one of the shear substitutions from the other candidates:

```text
06A: Candidate 01 rectangular-face projected global axial shear
06B: Candidate 02 rectangular-face projected layerwise axial shear
06C: Candidate 03 triangular-section layerwise shear averaging
```

Let the resulting strain-displacement matrix at Gauss point `g` be `B_sri(g)`.

## Step 2 - volumetric row projection

Define the volumetric row:

```text
bvol(g) = B_eps11(g) + B_eps22(g) + B_eps33(g)
```

Use a single element-average volumetric row:

```text
bvol_bar = [sum_g w_g J_g bvol(g)] / [sum_g w_g J_g]
```

Replace only the direct strain rows by the B-bar split:

```text
Bbar_eps11(g) = B_eps11(g) + (bvol_bar - bvol(g))/3
Bbar_eps22(g) = B_eps22(g) + (bvol_bar - bvol(g))/3
Bbar_eps33(g) = B_eps33(g) + (bvol_bar - bvol(g))/3
```

Keep the already modified shear rows from Step 1.

## Alternative volumetric groups

To test possible triangular-face treatment, also try a layerwise B-bar:

```text
bvol_bar(zeta_k) = [sum_{g in triangular section k} w_g J_g bvol(g)] /
                   [sum_{g in triangular section k} w_g J_g]
```

Use this only for points in the corresponding axial layer. The global version is more standard for incompressibility; the layerwise version may preserve axial bending content.

## Assemble stiffness

Use the final assumed matrix `Bhat(g)`:

```text
K = sum_g w_g J_g * Bhat(g)^T D Bhat(g)
```

No internal variables are needed unless this is combined with EAS or bubble displacement modes.

## Why this may or may not match MSC

B-bar directly targets volumetric/Poisson locking and is common in assumed-strain solids. However, the attached HEXA8 implementation uses explicit direct normal enhanced modes with static condensation, not only B-bar projection. Therefore this candidate should be tested mainly as a control case and for nearly incompressible behavior.

## Acceptance checks

1. Compare `nu = 0.3` against the provided punched stiffness.
2. Repeat with `nu = 0.49` and `nu = 0.499` to see whether this candidate captures the MSC Poisson-locking relief.
3. Check pressure/volumetric strain smoothness in a multi-element incompressible block.
4. Verify the constant-strain patch test on distorted PENTA meshes.
