# Static overset grids in SU2_CFD

This experimental finite-volume path couples spatially overlapping, topologically disconnected grids in a **single SU2 zone**. The unknowns, masks, receptor IDs and interpolation weights all refer to mesh points. Leave the options at their defaults for ordinary meshes.

## Try the cylinder

From the root of a built checkout, with the matching `SU2_CFD` and MPI launcher on PATH, use a fresh working directory.

```bash
case_dir="$PWD/TestCases/overset/cylinder"
work=$(mktemp -d)
cd "$work"
python3 "$case_dir/generate_mesh.py"
cp "$case_dir/euler.cfg" "$case_dir/rans.cfg" "$case_dir/sst.cfg" .
mpiexec -n 4 SU2_CFD euler.cfg
python3 "$case_dir/verify.py"
mpiexec -n 4 SU2_CFD rans.cfg
python3 "$case_dir/verify.py"
mpiexec -n 4 SU2_CFD sst.cfg
python3 "$case_dir/verify_sst.py"
```

The uncut Cartesian mesh extends through the solid cylinder. The annular grid carries the wall on its inner edge. On the example mesh the solver should find 15,186 active points, 837 holes, 194 Cartesian receptors and 256 annular receptors. The independent checker verifies that the interior of the cylinder is blanked on the background, that stencils come from active vertices on the opposite grid and that affine fields are reproduced. All three configurations run 20 iterations for integration testing. Forces at that point are transient.

## Automatic connectivity

Use steady, direct compressible Euler, Navier–Stokes or RANS with Spalart–Allmaras or SST. The examples use double precision, first-order Roe fluxes and an Euler time discretization. Give each component unique point IDs, even where two coordinates coincide. Preserve all volume elements. Assign physical boundary conditions normally and list only the **artificial** boundaries of the embedded components under `MARKER_OVERSET`.

```ini
MARKER_OVERSET= ( overset )
OVERSET_DCI_FILENAME= NONE
OVERSET_DCI_OUTPUT= assembled.dci
OVERSET_DCI_VERIFY= YES
MGLEVEL= 0
CONV_NUM_METHOD_FLOW= ROE
MUSCL_FLOW= NO
MUSCL_TURB= NO
```

- Use exactly one background component without an overset marker. It needs a physical exterior boundary to seed the flood fill. Symmetry end caps are excluded from the seeds.
- Embedded components must be separate from each other. Each needs ample overlap with the background, with two receptor layers and active donor elements on **both** sides. This algorithm has no priority rule for intersecting foreground components.
- Assembly labels connected components through volume edges. For artificial boundary points and their one-ring neighbors it finds containing background elements through SU2's alternating digital tree and protects the contributing background vertices. The reverse search uses embedded elements with active vertices. Flood fill from the background exterior separates covered interiors from the exterior. After reserving a two-layer margin, the code grows the final background receptor layers from the holes.
- The discrete front must close around a solid. Check the exported mask after changing overlap or resolution. A coarse background can miss narrow features. No watertight surface triangulation is constructed.
- Searches use element shape functions. Tests cover planar triangles and quadrilaterals, tetrahedra, prisms and hexahedra. Pyramids use SU2's existing search routine and have no dedicated regression here. The shared tetrahedron test now allows the same roundoff tolerance at the face opposite vertex zero as at the other three faces.

## Export and replay

Set `OVERSET_DCI_FILENAME= assembled.dci` and `OVERSET_DCI_OUTPUT= NONE` to replay an exported operator on the same grid. File input bypasses geometric search. Retain the overset marker for boundary tags. The file can be reused with a different MPI partition, provided the grid and global point ordering stay unchanged. Use a separate output path if you export the operator. There is no geometry checksum in the file.

Keep DCI and dedicated PLT destinations separate from each other, configuration,
mesh, DCI, MIXSUR, restart inputs, history and conventional SU2 outputs.
Before opening history, the driver checks normalized paths and existing file
identities, including hard links. A destination may be a regular file but
must not be a symbolic link. Assign a separate working directory to each run.

The file is whitespace-delimited. This example shows the layout with two receptors and a single hole. Actual constraints must also pass mesh adjacency checks.

```text
SU2_DCI 1
12 1 2
9
10 1 2 1.0
11 3 0 0.25 1 0.5 3 0.25
```

The three counts are global points, holes and receptors. The hole IDs come first. Each following row contains the receptor ID, the stencil length, then that many pairs of donor ID and weight. IDs are zero-based in the original mesh. All remaining points are active. Neither cell-centered IDs nor MPI-local renumberings are valid here.

- `SU2_DCI 1` is the default strict operator. Only active points can donate. Weights must be nonnegative.
- `SU2_DCI_LAGGED 1` explicitly opts into signed weights and receptor donors. Each projection reads all donors before committing any receiver. Cycles advance by one simultaneous update per projection. This preserves the supplied stencil without solving an algebraic fixed-point problem. Contraction and positivity are the responsibility of the operator designer. A saved receiver value is part of the restart state. For steady explicit Euler, each step takes one snapshot and reloading a checkpoint takes none.
- Both formats reject invalid or repeated IDs, empty stencils, hole donors, nonfinite weights, sums differing from one by more than `1e-12`, unmasked artificial boundary points, and holes on solid walls. Active points cannot touch holes across an edge. Viscous, MUSCL and first-order MSW runs also reject a receptor touching both a hole and an active node. The MSW pressure sensor samples the direct neighbors of both flux endpoints. First-order inviscid Roe still permits one layer. The reader cannot establish that a supplied donor cell geometrically contains a receptor.
- Solid walls normally require active nodes. A viscous `SU2_DCI_LAGGED 1` case can put a receptor at the intersection of an overset boundary and a stationary zero-heat-flux wall, or on an overlapping wall patch. Every donor of that receptor must be an active zero-heat-flux wall node with nonnegative weight. This preserves the wall state under interpolation. Exclude covered wall patches from force integration and check the surface coverage independently.

## Second-order flow reconstruction

To enable SU2's MUSCL reconstruction on either cylinder case, replace the
matching options in the configuration and add any missing lines.

```ini
CONV_NUM_METHOD_FLOW= ROE
ROE_LOW_DISSIPATION= NONE
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
MUSCL_FLOW= YES
MUSCL_TURB= NO
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
VENKAT_LIMITER_COEFF= 0.05
```

After each solution update, SU2 applies the overset operator before exchanging
partition halos. It then computes primitive gradients and local limiters on
the receiving grid, including the receptors. Their owner ranks exchange these
quantities through SU2's normal gradient and limiter communications. Applying
the DCI again during preprocessing would incorrectly advance lagged donors.

Each active edge uses one-ring reconstructions at both endpoints. Even for
Euler, the shortest edge path from an active point to a hole must therefore
be at least three edges. At startup each rank checks the neighbors of its
owned receptors, including partition halos. The check covers both automatic
and file-based connectivity. An isolated first-order Euler mesh with only
one receptor layer requires a new operator to use MUSCL.

The global-extrema `VENKATAKRISHNAN_WANG` limiter would include frozen
hole values in the reconstruction scale. It is rejected for overset MUSCL,
as are MSW and low-dissipation Roe sensors. The optional temperature outlier
detector computes its mean and standard deviation over active points only.
Turbulence transport stays first order. MUSCL changes the flow reconstruction on
each grid. The interpolation accuracy still depends on the supplied operator.
For example, a single nearest donor generally does not reproduce affine fields.
When comparing a steady restart with a continuous run, keep the ramp off
and the limiter active throughout to avoid iteration-dependent changes.

## SST k–omega

Set `KIND_TURB_MODEL= SST` and `MUSCL_TURB= NO`. The cylinder example uses
`SST_OPTIONS= V2003m`. Use smooth, resolved walls. Wall functions, rough walls
and `DIMENSIONLESS_LIMIT` are rejected for overset SST. Start from freestream
or a matching SST restart. An SA restart has a different field layout.

Flow and turbulence share the interpolation schedule. The SST projection
operates on k and omega themselves. It clamps finite non-wall receiver values
to the native SST bounds (k from 1e-10 to 1e10, omega from 1e-4 to 1e15)
after the signed weighted sum. Nonfinite sums trigger an error. Clipping
changes the effective interpolation operator where a bound is active.

On a `SU2_DCI_LAGGED 1` adiabatic wall receiver, the local SST boundary
condition supplies k and omega. The flow still uses the prescribed wall
donors. To avoid using a nearby overlapping patch for the wall omega length
scale, lagged SST uses the shortest positive edge length from the wall
node to a directly adjacent non-viscous-wall node. This avoids projecting
onto ambiguous normals at a fold. At initialization, ranks combine two
flags per global point in the existing wall reduction. One identifies all
viscous walls, including halo neighbors whose faces are on another rank.
The other restricts wall donors to adiabatic walls. Each rank caches the
spacing for its owned viscous wall vertices. With no valid edge it retains
SU2's standard distance. Volume wall distances for blending and source
terms remain unchanged. This wall-spacing treatment is intended for
body-fitted layers and should be checked on skewed grids.

For a smooth adiabatic wall receiver, use the near-wall limit F1 = 1 on the
owner and its halo copies. This avoids forcing F1 to zero when the prescribed
k is exactly zero. The mask is available during restart postprocessing.
Reading the saved snapshot refreshes partition halos without advancing any
lagged interpolation chain. For both SA and SST, `TURB_FIXED_VALUES= YES`
sets only active nodes to freestream turbulence values.

From the repository root, run the following regression with an MPI build.
It alternates wall and symmetry edges, shifts the marker pattern by one
edge and skews the first layer to check the inverse-square dependence of
omega on the local edge length. The restart test checks a fixed-value region,
a lagged donor chain and wall k initialized at zero or the SST floor. The
second script checks output collisions and the MSW and Roe layer requirements.
Use `--np 1` for a serial build.

```bash
python3 -B TestCases/overset/cylinder/verify_sst_wall.py "$(command -v SU2_CFD)" --np 4 --mpiexec mpiexec --out /tmp
python3 -B TestCases/overset/cylinder/verify_guards.py "$(command -v SU2_CFD)" --np 4 --mpiexec mpiexec --out /tmp
```

## Residuals per control volume

Append `RMS_RES_PER_VOLUME` to `HISTORY_OUTPUT` for the flow and SA or SST equations.
Select `RMS_DENSITY_PER_VOLUME` in `SCREEN_OUTPUT` to display `relVol[Rho]`.
Each equation reports the log10 change in RMS of the nodal residual divided by
its control volume. Only owned SOLVE nodes contribute. The first iteration of
each run, including a restart, sets the reference. The monitor is optional and
does not change the default stopping condition. See the [definition and tests](ResidualPerVolume.md).

## Integrated wall loads and Tecplot output

See [Overset coverage and input format](Overset_Coverage.md) for the full support matrix.
Set `OVERSET_MIXSUR_FILENAME= wall.mixsur` to integrate the active panels,
zipper triangles and closure faces during each force evaluation. All solid
markers must be monitored. The file contains static geometry on global SU2
point IDs. It can be reused after repartitioning the same mesh. No flow
solution or quadrature weights are read from this file. In 3D each open edge
must be a symmetry edge or a stitch lying in a common incident symmetry plane.
Check complete surface coverage independently.

Set `OVERSET_TECPLOT= YES` and `OVERSET_TECPLOT_DIR= final` for binary
`volume.plt` and `wall.plt` at the last steady iteration. Build SU2_CFD with
`-Denable-tecio=false -Doverset-tecio-root=/absolute/path/to/tecplot`.
The first option disables the bundled implementation. The second selects
the official SDK with `include/TECIO.h` and `libtecio.so` in `bin`, `lib`
or `lib64`. Every MPI process must be able to load the shared library.
Only rank zero writes the files through the TecIO 142 API. Builds without
this SDK can still use MIXSUR integration with `OVERSET_TECPLOT= NO`.
For disjoint solid surfaces the writer can
export the original boundary without a MIXSUR file. Overlapping wall
receivers require the file. With explicit block ranges and PLT enabled, every
block must contain cells and belong to one face-connected zone. This check
runs before the first iteration. Several blocks may share a zone.
These options default to off.

## Solver behavior and limitations

The plan is built after partitioning. Each owner deduplicates its remote donor requests. At every solution exchange only requested field values cross ranks. Receivers are interpolated before SU2 refreshes partition halos. The flow conservative state and the turbulence variables share the same plan. `OVERSET_DCI_VERIFY= YES` tests two constant and nonuniform probe fields against the original global rows using the real exchange routine.

The solver keeps holes frozen, omits constrained points from updates and residual norms, and imposes zero increments at constrained rows of the implicit system. The edge loops and output topology still contain these points. Mask holes in visualization and integration. Implicit coupling is lagged, without off-grid Jacobian blocks. Point interpolation does not enforce global flux conservation. Without the separate MIXSUR geometry the default marker integral can count overlapping wall area more than once.

The implementation is limited to a fixed grid, a single grid level and a single zone. Moving and deforming meshes, adjoints, Newton–Krylov, transition, additional transport equations, periodic boundaries, central schemes and turbulence MUSCL reconstruction are outside this path. The automatic assembler temporarily replicates global geometry and connectivity on each MPI process. File mode still reads the full operator and builds global ownership tables on each process. Budget memory accordingly before scaling beyond the tested meshes.
