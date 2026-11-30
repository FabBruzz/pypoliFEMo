# Element library

Implementation reference. Scope and maturity: [publication scope](publication-scope.md).
Publication references: [`Articles/bibliography.bib`](../../Articles/bibliography.bib),
especially MacNeal \cite{MacNeal1994,MacNeal1992}, Hughes \cite{Hughes2000},
and Bathe \cite{Bathe1996}. This page describes implemented behaviour; it does
not promote experimental paths to validated status.

## Conventions shared by solid elements

Ordinary solid assembly uses three node-major translational DOFs,
`[ux, uy, uz]`; an element with `n` nodes has `3n` local DOFs. Strain and
stress use engineering-Voigt order `[xx, yy, zz, xy, yz, zx]`. For natural
coordinates `q`, physical derivatives come from

$$
\mathbf{J}=\frac{\partial\mathbf{x}}{\partial\boldsymbol{q}},\qquad
\begin{bmatrix}N_{,x}\\N_{,y}\\N_{,z}\end{bmatrix}
=\mathbf{J}^{-1}\begin{bmatrix}N_{,q_1}\\N_{,q_2}\\N_{,q_3}\end{bmatrix},
\qquad
\mathbf{K}_e=\int\mathbf{B}^{\mathsf T}\mathbf{D}\mathbf{B}\,dV,
\qquad
\mathbf{M}_e=\int\rho\,\mathbf{N}^{\mathsf T}\mathbf{N}\,dV.
$$

`D` is isotropic, small-strain linear elasticity with `E > 0` and
`-1 < nu < 0.5`. `M_lumped` is not element-specific: global assembly takes
the row sums of the consistent global `M`. It preserves total mass but is not
an inertia-preserving or necessarily positive nodal-mass model.

For distorted solid elements, a local Cartesian frame is built from
interpolated corner geometry. Coordinates, displacement blocks, and Voigt
strains are transformed for formulation work, then element matrices are
rotated back to global DOFs. `det(J)` is evaluated at the integration points;
the reported distortion indicator is a scaled minimum determinant, not a
standalone element-quality certificate. Negative or vanishing determinants are
invalid geometry.

## Capability matrix

| Family | Nodes / local DOFs | Structural status | Stiffness / mass integration | Rotation and geometric terms |
| --- | ---: | --- | --- | --- |
| Hexa8 | 8 / 24 | **validated** for `K`, `M`, `M_lumped` | 8-point Gauss; MacNeal-style internal strain condensation and face-projected shear | `G`, `C`, `Fcen`, `Kspin`, `Ksigma`, `Krot`: experimental |
| Penta6 | 6 / 18 | experimental | Native 6-point wedge stiffness; legacy degenerate-Hexa8 mass/recovery | all exposed terms experimental |
| Hexa20 | 20 / 60 | experimental | 27-point mass; selectable 27-point full/projected-reduced-shear or legacy 8-point stiffness | all exposed terms experimental |
| Penta15 | 15 / 45 | experimental | 21-point (7 triangle x 3 axial) stiffness and mass | all exposed terms experimental |
| CTRIA3 | 3 / 18 | unsupported for publication claim | CST membrane + MacNeal shear shell path | non-spinning; no `G`, `C`, centrifugal, or stress-stiffening terms |
| CQUAD4 | 4 / 24 | unsupported for publication claim | QM6 membrane + MITC4 plate/shear shell path | non-spinning; no `G`, `C`, centrifugal, or stress-stiffening terms |

## Hexa8: eight-node trilinear brick

**Connectivity.** Corner order is bottom face `1..4`, then top face `5..8`:
`(-,-,-), (+,-,-), (+,+,-), (-,+,-), (-,-,+), (+,-,+), (+,+,+), (-,+,+)`.
Natural coordinates `(s,t,u)` lie in `[-1,1]^3`.

**Shape functions.** With signs `(s_i,t_i,u_i)` from the corner table,

$$
N_i(s,t,u)=\frac18(1+s_i s)(1+t_i t)(1+u_i u).
$$

`shape_functions8()` evaluates `N_i` and natural derivatives at the tensor
product points `(+-1/sqrt(3), +-1/sqrt(3), +-1/sqrt(3))`.

**MacNeal-style stiffness path.** `hexa8_element()` maps the element into a
distortion-aware local frame. At each of the eight points it augments the
physical strain-displacement matrix with six internal normal-strain modes:

$$
\mathbf{B}_0=\frac{1}{\det\mathbf{J}}
\begin{bmatrix}s&0&0&st&0&su\\0&t&0&st&tu&0\\0&0&u&0&tu&su\end{bmatrix}.
$$

For an opposite integration face $\mathcal F$, each compatible shear row is
replaced by $\bar{\mathbf b}_{\mathcal F}=\left(\sum_{g\in\mathcal F}\det\mathbf J_g\mathbf b_g\right)/\left(\sum_{g\in\mathcal F}\det\mathbf J_g\right)$. The resulting augmented matrix is partitioned as
$\mathbf K^+=\begin{bmatrix}\mathbf K_{uu}&\mathbf K_{u\alpha}\\\mathbf K_{\alpha u}&\mathbf K_{\alpha\alpha}\end{bmatrix}$, with blocks $24\times24$, $24\times6$, $6\times24$, and $6\times6$; its exact condensed stiffness is
$\mathbf K=\mathbf K_{uu}-\mathbf K_{u\alpha}\mathbf K_{\alpha\alpha}^{-1}\mathbf K_{\alpha u}$. `T` records $\boldsymbol\alpha=-\mathbf K_{\alpha\alpha}^{-1}\mathbf K_{\alpha u}\mathbf d$; `Bn` is the corrected physical recovery operator. This is the
MacNeal-derived design choice in the active Hexa8 path, not generic full
integration. Consistent mass uses the ordinary 8-point `N^T N` integral.

**Outputs.** `Hexa8Result` contains `K`, `M`, volume, distortion, `B`,
`btotal`, `det_j`, `D`, `T`, and `Bn`. `B` is the volume-normalised integrated
operator used by recovery; `btotal` retains all point operators.

## Penta6: six-node linear wedge

**Coordinates and shape functions.** Let `L1=1-xi-eta`, `L2=xi`, `L3=eta`,
with `xi >= 0`, `eta >= 0`, `xi+eta <= 1`, `zeta in [-1,1]`. Bottom nodes are
`1..3`, top nodes `4..6`:

$$
\begin{aligned}
N_{1:3}&=\tfrac12(1-\zeta)[L_1,L_2,L_3],\\
N_{4:6}&=\tfrac12(1+\zeta)[L_1,L_2,L_3].
\end{aligned}
$$

**Frame and stiffness.** A frame from the first triangular face is used for
local formulation. Native stiffness uses three triangular points
`(1/6,1/6), (2/3,1/6), (1/6,2/3)` times two axial points
`zeta=+-1/sqrt(3)`; each weight is `1/6`. The active exported path is
`penta6_min_energy_residual.py`: rectangular-side-face axial/transverse shear
projection plus condensed direct-normal EAS modes, followed by rank completion
for the omitted side-face shear residual. The added term is a minimum-energy,
`D`-orthogonal lifting in a local physical-linear transverse-shear space; it
does not use a fitted penalty coefficient. This is a native reduced-shear/EAS
candidate, not proof of equivalence to any commercial PENTA formulation.

`penta6_plain.py` contains an older tangent-edge shear reconstruction path.
It is supporting formulation work, not the implementation reached through
`pypolifemo.elements.penta6_element()`.

**Important mixed implementation boundary.** `K` is native wedge stiffness.
Current `M`, volume, distortion, `B`, and `T` use a collapsed/degenerate Hexa8
legacy path and duplicate nodes 3 and 6 before condensation. Consequently,
Penta6 mass is experimental and fails documented distorted/mixed references;
do not infer a fully native wedge mass formulation from the stiffness path.

## Hexa20: twenty-node serendipity brick

**Connectivity.** Eight corners use Hexa8 order. Midsides are four bottom
edges, four top edges, then four vertical edges. `shape20_values_derivatives()`
implements the 20-node serendipity functions and natural derivatives; the
mapping is isoparametric.

**Integration choices.** Mass always uses tensor-product 3x3x3 Gauss
quadrature, with points `0, +-sqrt(3/5)` and weights `8/9, 5/9, 5/9` in each
direction. Stiffness rule is explicit:

- `reduced_shear` / `nastran` / `default`: 3x3x3 integration with projection
  of the three shear rows onto lower-degree strain spaces. Active default.
- `full`: unmodified 3x3x3 `B^T D B` integration.
- `matlab_reduced` / `reduced`: legacy 2x2x2 integration; retained for
  compatibility, not default.

The local distorted Cartesian transformation uses the eight corner nodes to
construct the frame and applies the displacement/strain transforms to all 20
nodes. Result fields match the structural contract: `K`, `M`, volume,
distortion, pointwise `btotal`, integrated `B`, `D`, and `det_j`.

## Penta15: fifteen-node quadratic wedge

**Coordinates and node layout.** Natural triangle variables are `xi`, `eta`,
`a=1-xi-eta`; axial coordinate is `zeta in [-1,1]`. Nodes: three bottom
corners, three top corners, three bottom-face midsides, three top-face
midsides, then three vertical midsides. `shape15_values_derivatives()` is the
authoritative quadratic wedge interpolation; use it rather than reproducing
the 15 polynomial expressions in downstream code.

**Quadrature and frame.** Both stiffness and consistent mass use the 21-point
rule: a seven-point triangle rule crossed with 3-point Gauss axial rule
`zeta = 0, +-sqrt(3/5)`. `local_system15()` constructs the distorted frame from
interpolated element geometry, transforms derivatives/Voigt strain, and
returns global matrices. No selective integration or internal-mode
condensation is applied in this path.

## Rotordynamic matrices for solids

With `gyro=True`, element routines produce coefficient matrices assembled as
global sparse `G` and `C`; rotation about global `Z` is the supported
convention. At an integration point, `Nmat` is node-major interpolation and
the Coriolis operator is

$$
\boldsymbol{\Omega}_C=2\begin{bmatrix}0&1&0\\-1&0&0\\0&0&0\end{bmatrix},
\qquad
\mathbf{C}_e=\int\rho\,\mathbf{N}^{\mathsf T}\boldsymbol{\Omega}_C\mathbf{N}\,dV.
$$

The stationary-frame gyroscopic coefficient is built from `dN/dz`, interpolated
radius `(x_gp,y_gp)`, and is explicitly skew-symmetrised as `G = Graw-Graw^T`.
These routines use Hexa8 8-point, Hexa20 27-point, Penta6 native six-point,
and Penta15 21-point tables. Penta6 `G`/`C` currently follow the degenerate
Hexa8 route, unlike its native stiffness. All gyro/Coriolis paths are
experimental; sign, frame, speed multiplier, and equation ordering must be
reported with comparisons.

## Centrifugal, spin-softening, stress stiffness

For `rotating_body=True` and spin `omega`, the element centrifugal routine
uses `P = diag(omega^2, omega^2, 0)`:

$$
\mathbf{f}_{\mathrm{cen},e}=\int\rho\mathbf{N}^{\mathsf T}\mathbf{P}\mathbf{x}\,dV,
\qquad
\mathbf{K}_{\mathrm{spin},e}=\int\rho\mathbf{N}^{\mathsf T}\mathbf{P}\mathbf{N}\,dV.
$$

Assembly also constructs a symmetric global `Kspin` from `M`. With centrifugal
preload and `stress_stiffening=True`, it recovers Gauss-point stress
`sigma = D B u0` and integrates the Nastran-style differential/geometric
stiffness. Reported rotating addition is `Krot = Ksigma - Kspin`; without
preload it is `-Kspin`. `Kspin`, `Ksigma`, and `Krot` are experimental for all
solid families. They are unavailable for shell elements and must not be
described as validated merely because matrices are returned.

## Shell elements: separate six-DOF path

Typed mixed models allocate `[ux, uy, uz, rx, ry, rz]` at every node. Shell
formulations use a local surface frame and return global `K`, `M`, centroid,
top, and bottom stress operators.

- **CTRIA3.** Constant-strain triangle membrane, linear bending, MacNeal
  shear construction, weak drilling penalty, consistent translational and
  rotary-inertia mass. Source: `WheelLife/Elem_Sh3/Elem_Sh3_2026_05.m`.
- **CQUAD4.** Bilinear quadrilateral shape functions, QM6 incompatible
  membrane, MITC4 bending/shear interpolation, area-weighted drilling
  stabilisation, consistent mass. Source: `WheelLife/Elem_Sh4/Elem_Sh4_2026_05.m`.

Neither shell path has centrifugal, gyroscopic, Coriolis, spin-softening, or
stress-stiffening implementation. They remain outside publication claims.

## Verification discipline

Use the matrix, not a downstream eigenvalue alone, as the primary object of
comparison. Preserve node IDs, element connectivity, physical DOFs, reference
equation labels, material assignment, quadrature option, frame, speed, and
sign convention. Compare dimensions, sparsity, symmetry/skew-symmetry where
applicable, and a stated numerical norm. Consult `PUBLICATION_BASIS.md` and
`validation_criteria.md` before changing any formulation or claim.

## Detailed formulation record

### Shared kinematics and ordering

For an element with $n$ nodes, public displacement ordering is node-major:

$$
\mathbf{d}_e=\begin{bmatrix}\mathbf{u}_1^{\mathsf T}&\mathbf{u}_2^{\mathsf T}&\cdots&\mathbf{u}_n^{\mathsf T}\end{bmatrix}^{\mathsf T},
\qquad \mathbf{u}_a=\begin{bmatrix}u_{xa}&u_{ya}&u_{za}\end{bmatrix}^{\mathsf T}.
$$

Engineering strain ordering is $[xx,yy,zz,xy,yz,zx]$. Given physical shape-function derivatives, the compatible node block is

$$
\mathbf{B}_a=\begin{bmatrix}
N_{a,x}&0&0\\0&N_{a,y}&0\\0&0&N_{a,z}\\
N_{a,y}&N_{a,x}&0\\0&N_{a,z}&N_{a,y}\\N_{a,z}&0&N_{a,x}
\end{bmatrix},
\qquad \mathbf{B}=\begin{bmatrix}\mathbf{B}_1&\cdots&\mathbf{B}_n\end{bmatrix}.
$$

For every natural coordinate system used here, the code stores $\mathbf{J}$ with natural-direction rows. Therefore it solves, never explicitly inverts,

$$
\mathbf{J}\begin{bmatrix}\mathbf{N}_{,x}\\\mathbf{N}_{,y}\\\mathbf{N}_{,z}\end{bmatrix}
=\begin{bmatrix}\mathbf{N}_{,q_1}\\\mathbf{N}_{,q_2}\\\mathbf{N}_{,q_3}\end{bmatrix}.
$$

This detail fixes the transpose convention. A negative determinant is rejected by native Penta6; Hexa8 quality must likewise be checked at all integration points.

### Hexa8: global $\rightarrow$ frame $\rightarrow$ distorted coordinates

`local_system()` applies two maps. First it interpolates the element at $(0,0,0)$, $(1,0,0)$, $(0,1,0)$, and $(0,0,1)$; call those physical points $\mathbf{p}_0,\ldots,\mathbf{p}_3$. It builds

$$
\mathbf{v}_1=\mathbf{p}_1-\mathbf{p}_0,\quad
\mathbf{v}_3=\mathbf{v}_1\times(\mathbf{p}_2-\mathbf{p}_0),\quad
\mathbf{v}_2=\mathbf{v}_3\times\mathbf{v}_1,
$$

$$
\mathbf{r}_i=\frac{\mathbf{v}_i}{\|\mathbf{v}_i\|},\qquad
\mathbf{R}_c=\begin{bmatrix}\mathbf{r}_1^{\mathsf T}\\\mathbf{r}_2^{\mathsf T}\\\mathbf{r}_3^{\mathsf T}\end{bmatrix}.
$$

This orthonormal global-to-Cartesian map and its inverse are

$$
\mathbf{x}^{(c)}=\mathbf{R}_c(\mathbf{X}-\mathbf{p}_0),
\qquad \mathbf{X}=\mathbf{p}_0+\mathbf{R}_c^{\mathsf T}\mathbf{x}^{(c)}.
$$

After rotating, it repeats interpolation, with origin $\mathbf{o}$, and forms unit directions $\mathbf{c}_2$ toward the $(0,1,0)$ point and $\mathbf{c}_3$ toward $(0,0,1)$. Define

$$
a=\arcsin(c_{2x}),\qquad d=\arccos(c_{3z}),\qquad t=\operatorname{atan2}(c_{3y},c_{3x}).
$$

Writing $c_a=\cos a$, $s_a=\sin a$, and analogously for $d,t$, the skew-removal map is

$$
\mathbf{x}=\mathbf{A}(\mathbf{x}^{(c)}-\mathbf{o}),\qquad
\mathbf{A}=\begin{bmatrix}
1&-s_a/c_a&s_d(s_as_t-c_ac_t)/(c_ac_d)\\
0&1/c_a&-s_ds_t/(c_ac_d)\\
0&0&1/c_d
\end{bmatrix}.
$$

Its complete inverse back to global coordinates is

$$
\mathbf{X}=\mathbf{p}_0+\mathbf{R}_c^{\mathsf T}\left(\mathbf{o}+\mathbf{A}^{-1}\mathbf{x}\right).
$$

The code passes $d_{\mathrm{tr}}=c_ac_d=1/\det\mathbf{A}$ to stiffness integration. Thus the local-coordinate quadrature result is rescaled by exactly the inverse coordinate-map volume change. Values with $c_a\approx0$ or $c_d\approx0$ are singular-frame cases, not valid high distortion.

Displacement components use

$$
\mathbf{U}=\begin{bmatrix}1&0&0\\s_a&c_a&0\\c_ts_d&s_ts_d&c_d\end{bmatrix},
\qquad \mathbf{U}_8=\operatorname{diag}(\mathbf{U},\ldots,\mathbf{U}).
$$

The code builds an engineering-Voigt strain map $\mathbf{S}$ from the same direction cosines and applies $\boldsymbol{\varepsilon}^{(d)}=\mathbf{S}^{-1}\boldsymbol{\varepsilon}^{(c)}$. It then returns the physical stiffness by congruence:

$$
\mathbf{K}_{\mathrm{global}}=\mathbf{U}_8^{\mathsf T}\mathbf{K}_{\mathrm{local}}\mathbf{U}_8.
$$

`R` and `R_strain` are separate block displacement and Voigt transforms for the orthonormal Cartesian frame; they are used to express recovered corrected $\mathbf{B}$ matrices in the public frame.

### Hexa8: projected shear, EAS, condensation, recovery

At every Gauss sign triple $(s,t,u)$, direct normal strain gets six hidden columns:

$$
\mathbf{B}_0=\frac{1}{\det\mathbf{J}}
\begin{bmatrix}s&0&0&st&0&su\\0&t&0&st&tu&0\\0&0&u&0&tu&su\end{bmatrix}.
$$

Raw compatible shear rows are not retained pointwise. For every pair of opposite integration faces $\mathcal F$, a row is determinant-weighted and then assigned to all four points on that face:

$$
\bar{\mathbf{b}}_{\mathcal F}=
\frac{\sum_{g\in\mathcal F}\det\mathbf{J}_g\mathbf{b}^{\mathrm{raw}}_g}
{\sum_{g\in\mathcal F}\det\mathbf{J}_g}.
$$

In source order, faces are $[0,1,2,3]$, $[4,5,6,7]$ for $xy$; $[1,2,6,5]$, $[0,3,7,4]$ for $yz$; and $[0,1,5,4]$, $[3,2,6,7]$ for $zx$. This produces assumed shear compatible with physical-volume weighting under distortion.

Let the transformed augmented matrix be $\widetilde{\mathbf{B}}_g=[\widetilde{\mathbf{B}}_{u,g}\ \widetilde{\mathbf{B}}_{\alpha,g}]$, dimensions $6\times(24+6)$. The code forms

$$
\mathbf{K}^+=d_{\mathrm{tr}}\sum_{g=1}^{8}\widetilde{\mathbf{B}}_g^{\mathsf T}\mathbf{D}\widetilde{\mathbf{B}}_g\det\mathbf{J}_g
=\begin{bmatrix}\mathbf{K}_{uu}&\mathbf{K}_{u\alpha}\\\mathbf{K}_{\alpha u}&\mathbf{K}_{\alpha\alpha}\end{bmatrix}.
$$

Static condensation eliminates internal strain parameters, not structural DOFs:

$$
\mathbf{T}=-\mathbf{K}_{\alpha\alpha}^{-1}\mathbf{K}_{\alpha u},
\qquad
\mathbf{K}_{\mathrm{local}}=\mathbf{K}_{uu}-\mathbf{K}_{u\alpha}\mathbf{K}_{\alpha\alpha}^{-1}\mathbf{K}_{\alpha u}.
$$

Point recovery uses the same elimination:

$$
\mathbf{B}^{\mathrm{rec}}_g=\mathbf{R}_{\varepsilon}^{-1}
\left(\widetilde{\mathbf{B}}_{u,g}-\widetilde{\mathbf{B}}_{\alpha,g}\mathbf{K}_{\alpha\alpha}^{-1}\mathbf{K}_{\alpha u}\right)\mathbf{R}_8.
$$

This is `Bn`; `btotal` is the uncondensed $6\times30$ point table. `B` is a determinant-weighted integral divided by $V$, hence a volume-average operator, not necessarily the literal centroid operator. Native Hexa8 mass uses no such modification:

$$
\mathbf{M}_e=\sum_{g=1}^{8}\rho\mathbf{N}_g^{\mathsf T}\mathbf{N}_g\det\mathbf{J}_g.
$$

### Penta6: native frame, quadrature, and shear reconstruction

The active Python stiffness frame differs from Hexa8. Bottom and top triangular centroids are

$$
\mathbf{c}_b=(\mathbf{X}_1+\mathbf{X}_2+\mathbf{X}_3)/3,\qquad
\mathbf{c}_t=(\mathbf{X}_4+\mathbf{X}_5+\mathbf{X}_6)/3.
$$

It chooses $\mathbf{e}_3=(\mathbf{c}_t-\mathbf{c}_b)/\|\mathbf{c}_t-\mathbf{c}_b\|$, projects the first usable edge $(\mathbf{X}_2-\mathbf{X}_1)$ or $(\mathbf{X}_3-\mathbf{X}_1)$ normal to $\mathbf{e}_3$ for $\mathbf{e}_1$, then sets $\mathbf{e}_2=\mathbf{e}_3\times\mathbf{e}_1$. With rows of $\mathbf{A}_p$ equal to these axes,

$$
\mathbf{x}=\mathbf{A}_p(\mathbf{X}-\mathbf{c}_b),\qquad
\mathbf{X}=\mathbf{c}_b+\mathbf{A}_p^{\mathsf T}\mathbf{x},\qquad
\mathbf{K}_{\mathrm{global}}=\mathbf{A}_{p,6}^{\mathsf T}\mathbf{K}_{\mathrm{local}}\mathbf{A}_{p,6}.
$$

This frame is orthonormal: no Hexa-style skew correction occurs.

The native rule crosses triangle points $(1/6,1/6)$, $(2/3,1/6)$, $(1/6,2/3)$ with $\zeta=\pm1/\sqrt3$. Each point has $w_g=1/6$:

$$
V=\sum_{g=1}^{6}\frac16\det\mathbf{J}_g.
$$

At each rectangular side face $f$, the projected edge tangent is $\mathbf{q}_f=(q_{fx},q_{fy})^{\mathsf T}$. Its measured compatible transverse shear is

$$
\mathbf{p}_f=\frac12\sum_{\zeta=\pm1/\sqrt3}
\left(q_{fx}\mathbf{b}_{\gamma_{xz}}(\xi_f,\eta_f,\zeta)+q_{fy}\mathbf{b}_{\gamma_{yz}}(\xi_f,\eta_f,\zeta)\right).
$$

The code solves the exact $2\times2$ least-squares normal equation

$$
\left(\sum_f\mathbf{q}_f\mathbf{q}_f^{\mathsf T}\right)\bar{\mathbf G}
=\sum_f\mathbf{q}_f\mathbf{p}_f,
$$

then replaces every regular-point $\gamma_{xz}$ and $\gamma_{yz}$ row by rows $1$ and $2$ of $\bar{\mathbf G}$. Normal rows and $\gamma_{xy}$ remain compatible.

### Penta6: direct-normal EAS and residual derivation

At each native point, three internal normal strain modes are

$$
\mathbf{M}_g=\frac1{\det\mathbf{J}_g}
\begin{bmatrix}\xi_g-1/3&0&0\\0&\eta_g-1/3&0\\0&0&\zeta_g\\0&0&0\\0&0&0\\0&0&0\end{bmatrix}.
$$

With projected $\widehat{\mathbf B}_g$, assemble

$$
\mathbf{K}_{uu}=\sum_gw_g\det\mathbf{J}_g\widehat{\mathbf B}_g^{\mathsf T}\mathbf D\widehat{\mathbf B}_g,
\quad
\mathbf{K}_{u\alpha}=\sum_gw_g\det\mathbf{J}_g\widehat{\mathbf B}_g^{\mathsf T}\mathbf D\mathbf M_g,
\quad
\mathbf{K}_{\alpha\alpha}=\sum_gw_g\det\mathbf{J}_g\mathbf M_g^{\mathsf T}\mathbf D\mathbf M_g,
$$

$$
\mathbf K_{\mathrm{base}}=\mathbf K_{uu}-\mathbf K_{u\alpha}\mathbf K_{\alpha\alpha}^{-1}\mathbf K_{u\alpha}^{\mathsf T}.
$$

Residual rank completion begins with $\mathbf P\in\mathbb R^{3\times18}$ containing the three $\mathbf p_f^{\mathsf T}$, and $\mathbf Q\in\mathbb R^{3\times2}$ containing the three $\mathbf q_f^{\mathsf T}$. With $\mathbf W=\mathbf I_3/3$:

$$
\mathbf R=\mathbf I_3-\mathbf Q(\mathbf Q^{\mathsf T}\mathbf W\mathbf Q)^{-1}\mathbf Q^{\mathsf T}\mathbf W,
\qquad \mathbf r=\mathbf R\mathbf P\mathbf d.
$$

$\mathbf r$ is the sole face-measurement direction not represented by constant transverse shear. Default physical-linear shear lifting uses $\boldsymbol\gamma_s=[\gamma_{xz},\gamma_{yz}]^{\mathsf T}$ and

$$
\mathbf H_0=\begin{bmatrix}x-\bar{x}&y-\bar{y}&0&0\\0&0&x-\bar{x}&y-\bar{y}\end{bmatrix}.
$$

Let $\mathbf D_s$ be the $[xz,yz]$ shear submatrix of $\mathbf D$, and $\mathbf C=\mathbf I_2$. The code removes constant shear in the $\mathbf D_s$ quadrature inner product:

$$
\mathbf A_0=\left(\sum_gw_g\det\mathbf J_g\mathbf C^{\mathsf T}\mathbf D_s\mathbf C\right)^{-1}
\left(\sum_gw_g\det\mathbf J_g\mathbf C^{\mathsf T}\mathbf D_s\mathbf H_{0,g}\right),
\qquad \mathbf H_g=\mathbf H_{0,g}-\mathbf C\mathbf A_0.
$$

Then

$$
\mathbf M=\sum_gw_g\det\mathbf J_g\mathbf H_g^{\mathsf T}\mathbf D_s\mathbf H_g,
\qquad
\mathbf L_{f,:}=\frac12\sum_{\zeta=\pm1/\sqrt3}\mathbf q_f^{\mathsf T}\mathbf H(\xi_f,\eta_f,\zeta).
$$

For lifting coefficients $\mathbf a$, minimize $\mathbf a^{\mathsf T}\mathbf M\mathbf a$ subject to $\mathbf L\mathbf a=\mathbf r$. Using pseudoinverses, exact source behavior is

$$
\mathbf S=(\mathbf L\mathbf M^+\mathbf L^{\mathsf T})^+,
\qquad
\mathbf K_{\mathrm{add}}=(\mathbf R\mathbf P)^{\mathsf T}\mathbf S(\mathbf R\mathbf P),
\qquad
\mathbf K_{\mathrm{local}}=\operatorname{sym}(\mathbf K_{\mathrm{base}}+\mathbf K_{\mathrm{add}}).
$$

No fitted penalty appears. `min_energy_natural_linear` substitutes $(\xi-1/3,\eta-1/3)$ for physical coordinates; `simple_face` is diagnostic only.

### Penta6: intentionally mixed mass/recovery implementation

Only stiffness is native. For mass, distortion, volume, `B`, `T`, `btotal`, and determinant output, Python creates a collapsed Hexa8:

$$
[\mathbf X_1,\mathbf X_2,\mathbf X_3,\mathbf X_3,\mathbf X_4,\mathbf X_5,\mathbf X_6,\mathbf X_6],
$$

computes Hexa8 quantities, then condenses $24$ collapsed DOFs to $18$ wedge DOFs. This preserves legacy straight-prism mass behavior but is not a native Penta6 distorted-geometry mass or recovery formulation.

## Operation-by-operation algebra

This section is normative for the implemented Hexa8 and production Python Penta6 paths. It expands every operation abbreviated in the overview.

### Hexa8 shape derivatives, Jacobian, and volume

For node signs $(s_a,t_a,u_a)$, all three natural derivatives are

$$
N_{a,s}=\frac{s_a}{8}(1+t_at)(1+u_au),\qquad
N_{a,t}=\frac{t_a}{8}(1+s_as)(1+u_au),\qquad
N_{a,u}=\frac{u_a}{8}(1+s_as)(1+t_at).
$$

At point $g$, with nodal local distorted coordinates $(x_a,y_a,z_a)$, define the three derivative vectors $\mathbf N_s$, $\mathbf N_t$, and $\mathbf N_u$. The exact code convention is

$$
\mathbf J_g=
\begin{bmatrix}
\mathbf N_s\mathbf x&\mathbf N_s\mathbf y&\mathbf N_s\mathbf z\\
\mathbf N_t\mathbf x&\mathbf N_t\mathbf y&\mathbf N_t\mathbf z\\
\mathbf N_u\mathbf x&\mathbf N_u\mathbf y&\mathbf N_u\mathbf z
\end{bmatrix},
\qquad
\begin{bmatrix}\mathbf N_x\\\mathbf N_y\\\mathbf N_z\end{bmatrix}
=\mathbf J_g^{-1}\begin{bmatrix}\mathbf N_s\\\mathbf N_t\\\mathbf N_u\end{bmatrix}.
$$

The determinant used by the source is the cofactor expansion

$$
\det\mathbf J_g=x_s(y_tz_u-z_ty_u)+y_s(z_tx_u-x_tz_u)+z_s(x_ty_u-y_tx_u).
$$

With unit Gauss weights, native Hexa8 volume and its reported scalar indicator are

$$
V=\sum_{g=1}^{8}\det\mathbf J_g,
\qquad
d_{\mathrm{quality}}=\frac{8\min_g\det\mathbf J_g}{V}.
$$

### Hexa8 raw matrix assembly and exact row permutations

The source initially lays normal rows in component-major columns $[u_{x1},\ldots,u_{x8},u_{y1},\ldots,u_{y8},u_{z1},\ldots,u_{z8}]$. Define the permutation vector

$$
\boldsymbol\pi=[0,8,16,1,9,17,\ldots,7,15,23].
$$

For any component-major physical operator $\mathbf A$, public node-major ordering is $\mathbf A\mathbf P_\pi$, where $\mathbf P_\pi$ is the permutation matrix whose $j$th column is standard basis vector $\mathbf e_{\pi_j+1}$. Thus the raw normal and shear blocks become

$$
\mathbf B_{n,g}^{\mathrm{nm}}=\mathbf B_{n,g}^{\mathrm{cm}}\mathbf P_\pi,
\qquad
\mathbf B_{s,g}^{\mathrm{nm}}=\mathbf B_{s,g}^{\mathrm{cm}}\mathbf P_\pi.
$$

This establishes why the displayed $\mathbf B_a$ block has node-major form even though portions of the MATLAB-compatible calculation do not.

### Hexa8 determinant-weighted face projection, fully expanded

For each shear component $k\in\{xy,yz,zx\}$ and each of its two prescribed faces $\mathcal F_{k,r}$, $r\in\{1,2\}$, set

$$
w_{g\mid k,r}=\frac{\det\mathbf J_g}{\sum_{h\in\mathcal F_{k,r}}\det\mathbf J_h},
\qquad g\in\mathcal F_{k,r}.
$$

The replacement row is exactly the convex combination

$$
\widehat{\mathbf b}_{k,g}=\sum_{h\in\mathcal F_{k,r}}w_{h\mid k,r}\mathbf b^{\mathrm{raw}}_{k,h},
\qquad g\in\mathcal F_{k,r}.
$$

Consequently every point on a given face has identical assumed shear, while

$$
\sum_{g\in\mathcal F_{k,r}}\det\mathbf J_g\widehat{\mathbf b}_{k,g}
=\sum_{g\in\mathcal F_{k,r}}\det\mathbf J_g\mathbf b^{\mathrm{raw}}_{k,g}.
$$

The last equality is the conservation property of the operation: weighted integrated shear over the face is preserved exactly.

### Hexa8 local transformation, augmented strain, and block partition

Let $\mathbf B^{\mathrm{raw}}_g$ denote the $6\times30$ stack of three normal augmented rows and three projected shear rows, before skew-frame transformations. Its implementation is

$$
\widetilde{\mathbf B}_g=\mathbf S^{-1}\mathbf B^{\mathrm{raw}}_g\mathbf U_{30},
\qquad
\mathbf U_{30}=\operatorname{diag}(\underbrace{\mathbf U,\ldots,\mathbf U}_{8\ \mathrm{nodes}},\mathbf I_6).
$$

The final identity block leaves hidden strain parameters unchanged. Explicit column partition is

$$
\widetilde{\mathbf B}_g=
\left[
\underbrace{\widetilde{\mathbf B}_{u,g}}_{6\times24}\ \middle|\ 
\underbrace{\widetilde{\mathbf B}_{\alpha,g}}_{6\times6}
\right],
\qquad
\begin{bmatrix}\mathbf d\\\boldsymbol\alpha\end{bmatrix}\in\mathbb R^{30}.
$$

The augmented quadratic energy is

$$
\Pi(\mathbf d,\boldsymbol\alpha)=
\frac12\begin{bmatrix}\mathbf d\\\boldsymbol\alpha\end{bmatrix}^{\mathsf T}
\begin{bmatrix}\mathbf K_{uu}&\mathbf K_{u\alpha}\\\mathbf K_{\alpha u}&\mathbf K_{\alpha\alpha}\end{bmatrix}
\begin{bmatrix}\mathbf d\\\boldsymbol\alpha\end{bmatrix},
$$

where, explicitly,

$$
\mathbf K_{uu}=d_{\mathrm{tr}}\sum_g\det\mathbf J_g\widetilde{\mathbf B}_{u,g}^{\mathsf T}\mathbf D\widetilde{\mathbf B}_{u,g},
$$

$$
\mathbf K_{u\alpha}=d_{\mathrm{tr}}\sum_g\det\mathbf J_g\widetilde{\mathbf B}_{u,g}^{\mathsf T}\mathbf D\widetilde{\mathbf B}_{\alpha,g},
\qquad
\mathbf K_{\alpha\alpha}=d_{\mathrm{tr}}\sum_g\det\mathbf J_g\widetilde{\mathbf B}_{\alpha,g}^{\mathsf T}\mathbf D\widetilde{\mathbf B}_{\alpha,g}.
$$

Stationarity with respect to hidden variables is

$$
\frac{\partial\Pi}{\partial\boldsymbol\alpha}=
\mathbf K_{\alpha u}\mathbf d+\mathbf K_{\alpha\alpha}\boldsymbol\alpha=\mathbf0.
$$

Provided $\mathbf K_{\alpha\alpha}$ is nonsingular, this gives

$$
\boldsymbol\alpha(\mathbf d)=-\mathbf K_{\alpha\alpha}^{-1}\mathbf K_{\alpha u}\mathbf d
=\mathbf T\mathbf d.
$$

Substitution into $\Pi$ produces the Schur complement, not an approximation:

$$
\Pi(\mathbf d,\boldsymbol\alpha(\mathbf d))=
\frac12\mathbf d^{\mathsf T}
\left(\mathbf K_{uu}-\mathbf K_{u\alpha}\mathbf K_{\alpha\alpha}^{-1}\mathbf K_{\alpha u}\right)\mathbf d.
$$

At a recovery point, substituting the same stationary parameter into strain gives

$$
\boldsymbol\varepsilon_g=
\left(\widetilde{\mathbf B}_{u,g}+\widetilde{\mathbf B}_{\alpha,g}\mathbf T\right)\mathbf d.
$$

The source then applies Cartesian output transforms, yielding its `Bn` expression. The averaged public `B` is exactly

$$
\mathbf B_{\mathrm{avg}}=\frac{\sum_g\det\mathbf J_g\widetilde{\mathbf B}_g}{\sum_g\det\mathbf J_g}.
$$

### Penta6: derivatives and six quadrature matrices

Let $\mathbf l=[1-\xi-\eta,\xi,\eta]^{\mathsf T}$, $\mathbf l_{,\xi}=[-1,1,0]^{\mathsf T}$, and $\mathbf l_{,\eta}=[-1,0,1]^{\mathsf T}$. Then the source computes

$$
\mathbf N=\begin{bmatrix}\tfrac12(1-\zeta)\mathbf l\\\tfrac12(1+\zeta)\mathbf l\end{bmatrix},
\quad
\mathbf N_{,\xi}=\begin{bmatrix}\tfrac12(1-\zeta)\mathbf l_{,\xi}\\\tfrac12(1+\zeta)\mathbf l_{,\xi}\end{bmatrix},
\quad
\mathbf N_{,\eta}=\begin{bmatrix}\tfrac12(1-\zeta)\mathbf l_{,\eta}\\\tfrac12(1+\zeta)\mathbf l_{,\eta}\end{bmatrix},
$$

$$
\mathbf N_{,\zeta}=\begin{bmatrix}-\tfrac12\mathbf l\\\tfrac12\mathbf l\end{bmatrix}.
$$

With coordinate matrix $\mathbf X_e\in\mathbb R^{6\times3}$, the point Jacobian is

$$
\mathbf J_g=
\begin{bmatrix}\mathbf N_{,\xi}^{\mathsf T}\\\mathbf N_{,\eta}^{\mathsf T}\\\mathbf N_{,\zeta}^{\mathsf T}\end{bmatrix}\mathbf X_e.
$$

The derivative solve and compatible strain matrix are therefore

$$
\mathbf G_g=\mathbf J_g^{-1}
\begin{bmatrix}\mathbf N_{,\xi}^{\mathsf T}\\\mathbf N_{,\eta}^{\mathsf T}\\\mathbf N_{,\zeta}^{\mathsf T}\end{bmatrix}
=\begin{bmatrix}\mathbf N_x\\\mathbf N_y\\\mathbf N_z\end{bmatrix},
\qquad
\mathbf B_g=\mathcal B(\mathbf N_x,\mathbf N_y,\mathbf N_z),
$$

where $\mathcal B$ is the node-block assembly stated earlier. Every native integration contribution is

$$
\Delta\mathbf K_g=\frac16\mathbf B_g^{\mathsf T}\mathbf D\mathbf B_g\det\mathbf J_g.
$$

### Penta6 face reconstruction as a least-squares minimizer

The code's normal equations arise by minimizing, over $\mathbf G\in\mathbb R^{2\times18}$,

$$
\mathcal L(\mathbf G)=\frac12\sum_{f=1}^{3}\|\mathbf q_f^{\mathsf T}\mathbf G-\mathbf p_f\|_2^2.
$$

Its derivative is

$$
\frac{\partial\mathcal L}{\partial\mathbf G}=
\sum_f\mathbf q_f\left(\mathbf q_f^{\mathsf T}\mathbf G-\mathbf p_f\right),
$$

so stationarity is precisely

$$
\left(\sum_f\mathbf q_f\mathbf q_f^{\mathsf T}\right)\mathbf G=
\sum_f\mathbf q_f\mathbf p_f.
$$

At each of six regular points, rows $4$ and $5$ in zero-based source indexing are replaced as

$$
\widehat{\mathbf B}_g(\gamma_{yz},:)=\mathbf G_{2,:},
\qquad
\widehat{\mathbf B}_g(\gamma_{xz},:)=\mathbf G_{1,:}.
$$

### Penta6 EAS: energy, stationarity, and Schur complement

With $\boldsymbol\alpha\in\mathbb R^3$, the assumed strain is $\widehat{\mathbf B}_g\mathbf d+\mathbf M_g\boldsymbol\alpha$. Its discrete energy is

$$
\Pi(\mathbf d,\boldsymbol\alpha)=\frac12\sum_{g=1}^{6}\frac16\det\mathbf J_g
(\widehat{\mathbf B}_g\mathbf d+\mathbf M_g\boldsymbol\alpha)^{\mathsf T}\mathbf D
(\widehat{\mathbf B}_g\mathbf d+\mathbf M_g\boldsymbol\alpha).
$$

Expanding the quadratic produces the blocks already listed in the main formulation; their dimensions are $18\times18$, $18\times3$, and $3\times3$. EAS stationarity gives

$$
\boldsymbol\alpha_*=-\mathbf K_{\alpha\alpha}^{-1}\mathbf K_{\alpha u}\mathbf d,
$$

and, since the implementation has $\mathbf K_{\alpha u}=\mathbf K_{u\alpha}^{\mathsf T}$,

$$
\mathbf K_{\mathrm{base}}=\mathbf K_{uu}-\mathbf K_{u\alpha}\mathbf K_{\alpha\alpha}^{-1}\mathbf K_{u\alpha}^{\mathsf T}.
$$

### Penta6 residual completion: projector and constrained energy proof

The constant-shear measurement space is $\mathcal C=\operatorname{range}(\mathbf Q)\subset\mathbb R^3$. For any $\mathbf y\in\mathbb R^3$, $\mathbf R\mathbf y$ obeys

$$
\mathbf Q^{\mathsf T}\mathbf W\mathbf R\mathbf y=\mathbf0,
\qquad \mathbf R^2=\mathbf R,
\qquad \mathbf R\mathbf Q=\mathbf0.
$$

Thus it is exactly the $\mathbf W$-orthogonal residual, not an arbitrary subtraction. The physical-linear basis is made $\mathbf D_s$-orthogonal to constants because its coefficient $\mathbf A_0$ satisfies

$$
\sum_gw_g\det\mathbf J_g\mathbf C^{\mathsf T}\mathbf D_s(\mathbf H_{0,g}-\mathbf C\mathbf A_0)=\mathbf0.
$$

For solvable $\mathbf L\mathbf a=\mathbf r$, form the Lagrangian

$$
\mathscr L(\mathbf a,\boldsymbol\lambda)=\mathbf a^{\mathsf T}\mathbf M\mathbf a+
2\boldsymbol\lambda^{\mathsf T}(\mathbf L\mathbf a-\mathbf r).
$$

Stationarity gives $\mathbf M\mathbf a+\mathbf L^{\mathsf T}\boldsymbol\lambda=\mathbf0$. In nonsingular subspaces,

$$
\mathbf a_*=\mathbf M^{-1}\mathbf L^{\mathsf T}
(\mathbf L\mathbf M^{-1}\mathbf L^{\mathsf T})^{-1}\mathbf r,
$$

and substitution yields $\mathbf r^{\mathsf T}(\mathbf L\mathbf M^{-1}\mathbf L^{\mathsf T})^{-1}\mathbf r$. Replacing inverses with $({\cdot})^+$ on singular/redundant subspaces gives the exact source metric. Hence $\mathbf K_{\mathrm{add}}$ is positive semidefinite on represented residuals and vanishes for every displacement with $\mathbf R\mathbf P\mathbf d=\mathbf0$.

### Legacy Penta6 mass condensation map

Let $\mathbf d_h\in\mathbb R^{24}$ be collapsed-Hexa node-major DOFs and $\mathbf d_p\in\mathbb R^{18}$ Penta6 DOFs. Define $\mathbf C\in\mathbb R^{24\times18}$ by one $3\times3$ identity block for each unique node, and duplicate identity blocks for collapsed Hexa nodes $4\mapsto3$ and $8\mapsto6$:

$$
\mathbf d_h=\mathbf C\mathbf d_p,
\qquad
\mathbf C_{(1:3,1:3)}=\mathbf I_3,\ \ldots,\ 
\mathbf C_{(10:12,7:9)}=\mathbf I_3,\ \ldots,\ 
\mathbf C_{(22:24,16:18)}=\mathbf I_3.
$$

The reduced mass is the congruence transformation

$$
\mathbf M_p=\mathbf C^{\mathsf T}\mathbf M_h\mathbf C.
$$

It preserves kinetic energy under the coincidence constraint $\mathbf d_h=\mathbf C\mathbf d_p$, but cannot turn the collapsed-Hexa geometric/recovery data into a native wedge formulation.


### Penta6 residual lifting: solvability and spectral interpretation

The following qualifications matter for debugging distorted elements. Put

$$
\mathbf A=\mathbf L\mathbf M^+\mathbf L^{\mathsf T},\qquad
\mathbf S=\mathbf A^+,\qquad
\mathbf H_r=\mathbf R\mathbf P.
$$

The implemented correction is $\mathbf K_{\mathrm{add}}=\operatorname{sym}(\mathbf H_r^{\mathsf T}\mathbf S\mathbf H_r)$. The pseudoinverse uses relative cutoff $10^{-12}$; consequently numerical rank, and hence the correction, can change when a singular value crosses that threshold. Symmetrization removes roundoff asymmetry; it does not repair a negative material modulus or an invalid geometry.

Assume $\mathbf M$ is positive definite and $\mathbf r\in\operatorname{range}(\mathbf L)$. The constrained problem

$$
\min_{\mathbf a}\frac12\mathbf a^{\mathsf T}\mathbf M\mathbf a
\quad\text{subject to}\quad \mathbf L\mathbf a=\mathbf r
$$

has the unique solution and energy

$$
\mathbf a_*=\mathbf M^{-1}\mathbf L^{\mathsf T}\mathbf A^+\mathbf r,\qquad
\Pi_{\min}=\frac12\mathbf r^{\mathsf T}\mathbf A^+\mathbf r.
$$

Indeed $\mathbf L\mathbf a_*=\mathbf A\mathbf A^+\mathbf r=\mathbf r$, and the first variation vanishes along every feasible perturbation $\delta\mathbf a\in\ker\mathbf L$. For positive semidefinite singular $\mathbf M$, simply replacing $\mathbf M^{-1}$ by $\mathbf M^+$ requires additional conditions: in particular zero-energy directions in $\ker\mathbf M$ must not provide unaccounted measurements. If $\mathbf r\notin\operatorname{range}(\mathbf A)$, the code still evaluates the pseudoinverse quadratic, but it is not the energy of an exactly feasible lift. Thus positive definiteness and range inclusion should be checked before claiming that variational interpretation.

For $\operatorname{rank}\mathbf Q=2$, $\mathbf W=\mathbf I_3/3$ makes $\mathbf R$ an ordinary symmetric orthogonal projector of rank one. Choose a unit vector $\mathbf n\in\ker\mathbf Q^{\mathsf T}$. Then

$$
\mathbf R=\mathbf n\mathbf n^{\mathsf T},\qquad
\mathbf h=\mathbf P^{\mathsf T}\mathbf n,\qquad
\mathbf K_{\mathrm{add}}=(\mathbf n^{\mathsf T}\mathbf S\mathbf n)\mathbf h\mathbf h^{\mathsf T}.
$$

Therefore the correction has rank at most one. It adds positive energy only if both $\mathbf h\ne\mathbf0$ and $\mathbf n^{\mathsf T}\mathbf S\mathbf n>0$; rank completion is an element-specific property, not a consequence of the name alone. The correction vanishes for all displacements whose measured side-face shears belong to $\operatorname{range}(\mathbf Q)$, including representable constant transverse shear. Numerically inspect $\operatorname{rank}(\mathbf Q)$, eigenvalues of $\mathbf M$ and $\mathbf A$, $\|\mathbf A\mathbf A^+\mathbf r-\mathbf r\|$, and the eigenvalues of the full element stiffness before drawing conclusions about stability.


## Detailed derivation: gyroscopic and Coriolis operators

This section describes the Python implementation in `elements/rotordynamics.py`. The axis is the **global** $z$ axis through the origin. Let $\omega$ be its signed angular speed, $\mathbf x=(x,y,z)^{\mathsf T}$, and $\mathbf d=[\mathbf d_1^{\mathsf T},\ldots,\mathbf d_n^{\mathsf T}]^{\mathsf T}$, where $\mathbf d_a=(u_a,v_a,w_a)^{\mathsf T}$. Define

$$
\mathbf N=[N_1\mathbf I_3\;\cdots\;N_n\mathbf I_3],\qquad
\mathbf u=\mathbf N\mathbf d,\qquad
\mathbf x=\sum_aN_a\mathbf x_a.
$$

The two returned matrices are coefficients **per unit angular speed**. They describe different frame conventions and must not automatically be added together. Frame selection and equation-side sign determine which coefficient and sign are physically appropriate.

### Rotating-frame Coriolis coefficient

For the conventional cross-product matrix

$$
\mathbf Z=\begin{bmatrix}0&-1&0\\1&0&0\\0&0&0\end{bmatrix},\qquad
\boldsymbol\omega\times\dot{\mathbf u}=\omega\mathbf Z\dot{\mathbf u},
$$

the physical Coriolis acceleration is $2\omega\mathbf Z\dot{\mathbf u}$. The implementation instead stores $\mathbf C_0=-2\mathbf Z$; this sign reflects its selected equation convention. Inserting the interpolation into the corresponding virtual-work coefficient gives

$$
\delta w_c=\delta\mathbf d^{\mathsf T}\omega\mathbf C_e\dot{\mathbf d},\qquad
\mathbf C_e=\int_{V_e}\rho\mathbf N^{\mathsf T}\mathbf C_0\mathbf N\,dV.
$$

At each quadrature point $g$, set $v_g=\rho w_g\det\mathbf J_g$. The exact node block accumulated by the code is

$$
\mathbf C_{e,ab}=\sum_gv_gN_{a,g}N_{b,g}
\begin{bmatrix}0&2&0\\-2&0&0\\0&0&0\end{bmatrix}.
$$

Hence $\mathbf C_e^{\mathsf T}=-\mathbf C_e$ and $\dot{\mathbf d}^{\mathsf T}\mathbf C_e\dot{\mathbf d}=0$: the instantaneous quadratic power of this velocity operator vanishes. The sign of an exported damping-like matrix must be checked against the solver's equation convention; skew symmetry alone cannot establish that sign.

### Stationary-frame gyroscopic coefficient

The implemented small-slope kinetic-energy model uses the bilinear term

$$
t_g=\omega\int_{V_e}\rho\,w\left(y\frac{\partial\dot u}{\partial z}-x\frac{\partial\dot v}{\partial z}\right)dV.
$$

This is a modeling expression for the selected stationary-frame formulation, not an identity for every three-dimensional rotor kinematics. Substituting shape functions gives

$$
t_g=\omega\sum_{a,b}\int_{V_e}\rho N_bN_{a,z}
\left(yw_b\dot u_a-xw_b\dot v_a\right)dV
=\omega\mathbf d^{\mathsf T}\mathbf A\dot{\mathbf d}.
$$

The only nonzero entries of $\mathbf A$ are

$$
A_{(b,z),(a,x)}=\int_{V_e}\rho N_bN_{a,z}y\,dV,\qquad
A_{(b,z),(a,y)}=-\int_{V_e}\rho N_bN_{a,z}x\,dV.
$$

For constant $\omega$, the Euler?Lagrange contribution is

$$
\frac{d}{dt}\frac{\partial t_g}{\partial\dot{\mathbf d}}
-\frac{\partial t_g}{\partial\mathbf d}
=\omega(\mathbf A^{\mathsf T}-\mathbf A)\dot{\mathbf d}.
$$

The source stores $\mathbf H=\mathbf A^{\mathsf T}$, then returns $\mathbf G_e=\mathbf H-\mathbf H^{\mathsf T}$. Explicitly, with $x_g=\sum_cN_{c,g}x_c$ and $y_g=\sum_cN_{c,g}y_c$,

$$
H_{(a,x),(b,z)}=-\sum_gv_gN_{a,z,g}N_{b,g}y_g,\qquad
H_{(a,y),(b,z)}=\sum_gv_gN_{a,z,g}N_{b,g}x_g.
$$

All other entries of $\mathbf H$ are initially zero. The subtraction supplies their transposed counterparts with opposite sign. The derivative is obtained from

$$
\begin{bmatrix}\mathbf N_{,x}^{\mathsf T}\\\mathbf N_{,y}^{\mathsf T}\\\mathbf N_{,z}^{\mathsf T}\end{bmatrix}
=\mathbf J_g^{-1}
\begin{bmatrix}\mathbf N_{,\xi}^{\mathsf T}\\\mathbf N_{,\eta}^{\mathsf T}\\\mathbf N_{,\zeta}^{\mathsf T}\end{bmatrix},
\qquad \mathbf G_e^{\mathsf T}=-\mathbf G_e.
$$

Hexa8 uses eight points, Hexa20 27, and Penta15 21. Penta6 gyroscopic and Coriolis matrices use a collapsed Hexa8 and the congruence $\mathbf C^{\mathsf T}\mathbf G_8\mathbf C$, respectively $\mathbf C^{\mathsf T}\mathbf C_8\mathbf C$, with the duplicate-node map $\mathbf C$ defined above. Coordinates are global: translating the mesh relative to the prescribed axis changes $x_g,y_g$ and therefore the stationary-frame coefficient.

## Detailed derivation: recovered stress and differential stiffness

### Compatible stress recovery used by this path

For a known prestress displacement $\mathbf d_0$, the routine first evaluates the ordinary isoparametric displacement gradient. At point $g$, set $\mathbf b_{a,g}=(N_{a,x},N_{a,y},N_{a,z})^{\mathsf T}$ and assemble node blocks

$$
\mathbf B_a=\begin{bmatrix}
N_{a,x}&0&0\\0&N_{a,y}&0\\0&0&N_{a,z}\\
N_{a,y}&N_{a,x}&0\\0&N_{a,z}&N_{a,y}\\N_{a,z}&0&N_{a,x}
\end{bmatrix},\qquad \mathbf B=[\mathbf B_1\;\cdots\;\mathbf B_n].
$$

With engineering shear strain ordering, the point stress is

$$
\boldsymbol\varepsilon_g=\mathbf B_g\mathbf d_0,\qquad
\boldsymbol\sigma_g=\mathbf D\boldsymbol\varepsilon_g
=(\sigma_x,\sigma_y,\sigma_z,\tau_{xy},\tau_{yz},\tau_{xz})^{\mathsf T},
$$

$$
\boldsymbol\Sigma_g=\begin{bmatrix}
\sigma_x&\tau_{xy}&\tau_{xz}\\
\tau_{xy}&\sigma_y&\tau_{yz}\\
\tau_{xz}&\tau_{yz}&\sigma_z
\end{bmatrix}.
$$

This particular routine uses the **compatible** $\mathbf B_g$, not the condensed enhanced-strain or assumed-shear recovery operator of the element stiffness. The alternative `stress_stiffness_from_gauss_stresses` accepts an externally supplied $n_g\times6$ table and skips $\mathbf D\mathbf B_g\mathbf d_0$. Consequently the two routes agree only when supplied stresses equal those computed by this compatible recovery at the same points and in the same ordering.

### Implemented rotation-based differential stiffness

The source constructs the curl operator $\mathbf C_g=[\mathbf C_{1,g}\;\cdots\;\mathbf C_{n,g}]$ with

$$
\mathbf C_a=\begin{bmatrix}
0&-N_{a,z}&N_{a,y}\\N_{a,z}&0&-N_{a,x}\\-N_{a,y}&N_{a,x}&0
\end{bmatrix},\qquad
\mathbf C_g\mathbf d=\nabla\times\mathbf u,\qquad
\boldsymbol\theta=\tfrac12\mathbf C_g\mathbf d.
$$

Its stress-dependent coefficient is

$$
\mathbf S_g=\frac14\left(\operatorname{tr}(\boldsymbol\Sigma_g)\mathbf I_3-\boldsymbol\Sigma_g\right)
=\frac14\begin{bmatrix}
\sigma_y+\sigma_z&-\tau_{xy}&-\tau_{xz}\\
-\tau_{xy}&\sigma_x+\sigma_z&-\tau_{yz}\\
-\tau_{xz}&-\tau_{yz}&\sigma_x+\sigma_y
\end{bmatrix}.
$$

Thus the exact discrete bilinear form, point contribution, and assembled matrix are

$$
\delta\mathbf d^{\mathsf T}\mathbf K_{\sigma,e}\Delta\mathbf d
=\sum_g w_g\det\mathbf J_g\,
(\mathbf C_g\delta\mathbf d)^{\mathsf T}\mathbf S_g(\mathbf C_g\Delta\mathbf d),
$$

$$
\Delta\mathbf K_{\sigma,g}=w_g\det\mathbf J_g\mathbf C_g^{\mathsf T}\mathbf S_g\mathbf C_g,\qquad
\mathbf K_{\sigma,e}=\operatorname{sym}\!\left(\sum_g\Delta\mathbf K_{\sigma,g}\right).
$$

Equivalently, the associated quadratic form is $\tfrac12\int\boldsymbol\theta^{\mathsf T}(\operatorname{tr}(\boldsymbol\Sigma)\mathbf I_3-\boldsymbol\Sigma)\boldsymbol\theta\,dV$, with numerical integration replacing the integral. In node blocks,

$$
\mathbf K_{\sigma,ab}=\sum_gw_g\det\mathbf J_g\mathbf C_{a,g}^{\mathsf T}\mathbf S_g\mathbf C_{b,g}.
$$

This specifies the implemented Nastran-style differential operator; it must not be silently identified with the complete standard initial-stress tangent $\int(\nabla N_a)^{\mathsf T}\boldsymbol\Sigma(\nabla N_b)\,dV\,\mathbf I_3$. Those bilinear forms differ in general. Its sign and definiteness depend on the supplied stress: tensile and compressive prestress need not produce the same eigenvalue signs. Rigid translations satisfy $\mathbf C_g\mathbf d=\mathbf0$ by partition of unity; a displacement with zero curl also has zero contribution from this operator. These are useful implementation checks, not proof of agreement with a different solver's full tangent.

The native stress-stiffness rules use eight Hexa8, 27 Hexa20, six Penta6, and 21 Penta15 points. At every point the code recomputes the Jacobian, its determinant and Cartesian derivatives; it then recovers or reads stress, forms $\mathbf S_g$ and $\mathbf C_g$, accumulates the weighted product, and symmetrizes once at the end. The prestress state must already be available: this routine does not solve the centrifugal static equilibrium itself.
