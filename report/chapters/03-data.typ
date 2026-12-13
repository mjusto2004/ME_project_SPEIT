#import "../common.typ": *

= Physics and datasets <sec-data>

== Physical model

All simulations solve the transient heat equation in aluminium
($rho = 2700 "kg/m"^3$, $c = 896 "J/(kg K)"$, $k = 237 "W/(m K)"$) over $t_"max" = 10 space 000 "s"$:

$ rho c (partial T) / (partial t) = k Delta T, quad
  -k (partial T) / (partial n) = h (T - T_"ext") "on cooled faces", quad
  -k (partial T) / (partial n) = -Phi_0 "on the heated surface". $

The initial temperature $T_0$ is uniform and the ambient temperature is $T_"ext" = 20 °"C"$. Time
integration uses the Crank–Nicolson scheme. The convection term is treated
_explicitly_, i.e. evaluated with the temperature of the previous time step, because EasyFEA does
not provide a Robin boundary condition. The output is the nodal temperature at
$t = 10 space 000 "s"$, in °C.

The parameters are sampled uniformly in the same ranges for both problems:
$T_0 in [273, 303] "K"$, $Phi_0 in [15 space 000, 30 space 000] "W/m"^2$ and
$h in [50, 200] "W/(m"^2"K)"$.

#idea(title: "Time scale")[An order-of-magnitude estimate indicates the expected behaviour of the
data. The thermal time constant of the cube is $tau approx rho c V \/ (h A) approx 2700 dot 896 \/ (6 h)$,
i.e. about 1.1 h for $h = 100$ and 2.2 h for $h = 50$. At $t = 10 space 000 "s" approx 2.8 "h"$,
strongly cooled parts are close to steady state, where the temperature is set by $Phi_0 \/ h$,
whereas weakly cooled parts are still heating up, and their temperature also depends on $T_0$ and
on time. Cases with low $h$ are therefore expected to be the most difficult to learn; this is indeed
confirmed by every model in the following chapters.]

== Dataset 1: fixed cube (`field` and `pointwise` kinds) <sec-cube-data>

A unit cube (1 m) contains a cylindrical channel of diameter 1/3 m along $z$. The heat flux
enters through the wall of the channel, and the six outer faces are cooled by convection. The mesh
is identical for all simulations: 560 nodes and 2160 tetrahedra (@fig-cube-mesh). One simulation
takes about one second on one CPU core.

#figure(grid(columns: (1fr, 1.25fr), gutter: 10pt, align: horizon,
    img("cube_mesh.png"),
    [#set text(9pt)
     #table(columns: 2, align: (left, left),
      [Property], [Value],
      [geometry], [1 m cube, channel $diameter$ 1/3 m],
      [mesh], [560 nodes, 2160 tetrahedra],
      [inputs], [$T_0$, $Phi_0$, $h$],
      [output], [560 temperatures (°C)],
      [training data], [720 simulations (seed 1): \ 504 training, 108 validation, 108 held out],
      [test set], [100 independent simulations (seed 2)],
      [generation time], [≈ 2 min for 720 on 6 cores])
    ]),
  caption: [Cube mesh, cut at $y = 0.5$. Red: wall of the heated channel.],
) <fig-cube-mesh>

@fig-cube-fields shows three simulations of the independent test set. The spatial pattern is
always similar, with high temperatures around the channel and lower temperatures at the corners;
the simulations differ mainly in temperature level and contrast. @fig-cube-stats shows that the
mean temperature is governed mainly by the ratio $Phi_0 \/ h$ (heating against cooling), with a
residual spread caused by $T_0$ and by the transient effect described above.

#figure(
  grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
    img("cube_field_0.png"), img("cube_field_1.png"), img("cube_field_2.png"),
    [#set text(8.5pt); #align(center)[$Phi_0 = 26 space 560$, $h = 60$ \ 74 – 101 °C]],
    [#set text(8.5pt); #align(center)[$Phi_0 = 15 space 892$, $h = 81$ \ 47 – 64 °C]],
    [#set text(8.5pt); #align(center)[$Phi_0 = 15 space 660$, $h = 182$ \ 31 – 48 °C]],
  ) + img("cube_field_colorbar.png", w: 55%),
  caption: [Three cube simulations (half cube, common colour scale): a hot case (weak cooling,
  strong flux), a median case and a cold case.],
) <fig-cube-fields>

#figure(img("cube_stats.png"),
  caption: [The 720 training simulations. Left: uniform sampling of $(h, Phi_0)$, coloured by mean
  temperature. Middle: distribution of the mean temperature (37 to 98 °C). Right: the mean
  temperature is nearly a function of $Phi_0 \/ h$; the spread at high $Phi_0\/h$ (low $h$) is due to
  $T_0$ and to parts that have not reached steady state.],
) <fig-cube-stats>

The same simulations are stored in two formats, used by different models:

- `field`: one row per simulation, `[T0, Phi0, h, T_1 ... T_560]`. The model predicts the 560 values
  simultaneously.
- `pointwise`: one row per pair (simulation, node), `[T0, Phi0, h, x, y, z, T]`. The model predicts
  the temperature at one point. 360 simulations give 201 600 rows.

#idea(title: "Evolution of the cube dataset")[The first dataset (90 simulations,
$h in [150, 300]$, $T_0 in [146, 293] "K"$) was easy to learn: with 360 simulations, an MLP reached
an error of 0.008 °C. The ranges were then changed to more realistic values (lower $h$, $T_0$ close
to room temperature). A lower $h$ produces hotter parts that are further from steady state, and the
error of the same MLP increased to 0.18 °C. All results below use the current ranges.

A structured sampling was also tested. For a fixed $h$, the solution is linear in $T_0$ and
$Phi_0$, so 40 values of $h$ with 3 simulations each (120 simulations) should in principle be
sufficient. The linearity was verified to $10^(-12)$ °C, but the MLP trained on this design was
_less_ accurate (0.079 °C against 0.039 °C with 90 random simulations): the network does not
exploit this linearity and requires the $(T_0, Phi_0)$ plane to be covered. Uniform random
sampling was therefore retained.]

== Dataset 2: random sponges (`graph` kind) <sec-sponge-data>

Now to approach the variability of real parts, the geometry was randomised. Each sample is the unit
cube from which 1 to 20 spherical cavities of the same radius $r in [0.05, 0.3] "m"$ are removed,
with random centres; a sample in which the cavities split the cube into several pieces is rejected
and drawn again. Heat enters through one of the six outer faces, chosen at random, and convection
acts on all other boundaries, *including the cavity walls*. Each sponge is meshed by gmsh with an
element size of $1 \/ "res"$, where `res` is drawn between 5 and 10.

#figure(
  grid(columns: (1fr, 1fr, 1fr), gutter: 4pt,
    img("sponge_example_0.png"), img("sponge_example_2.png"), img("sponge_example_7.png"),
    [#set text(8.5pt); #align(center)[19 holes, $r = 0.17$, $h = 156$ \ heated face $x = 1$]],
    [#set text(8.5pt); #align(center)[19 holes, $r = 0.22$, $h = 69$ \ heated face $x = 0$]],
    [#set text(8.5pt); #align(center)[1 hole, $r = 0.12$, $h = 87$ \ heated face $z = 1$]],
  ),
  caption: [Three sponges of the training set, cut at $y = 0.5$ (individual colour scales). Green
  dots: nodes of the heated face. Large cavities combined with weak cooling produce hot, poorly
  connected regions (middle).],
) <fig-sponges>

Each sample is represented as a *graph*. The nodes carry the inputs
$(T_0, Phi_0, h, x, y, z, "heated")$, where `heated` is 1 on the nodes of the heated face and 0
elsewhere, and two nodes are connected by an edge when they belong to a common tetrahedron. The
radius $r$ and the resolution `res` are parameters of the mesh generation, not physical inputs. A dataset consists
of three files: the node table (CSV), the edge list (`_edges.npz`) and the spec (JSON).

#figure(
  table(columns: 4, align: (left, right, left, right),
    [Set], [Sponges], [mesh `res`], [nodes per sponge],
    [training (seed 10)], [1000], [5 – 10], [271 – 2977 (median 1047)],
    [test, same resolution (seed 11)], [50], [7], [≈ 940 (mean)],
    [test, finer (seeds 12, 13)], [20 + 20], [12, 18], [≈ 2 350, ≈ 5 830],
    [test, much finer (seed 14)], [12], [25], [≈ 14 000],
  ),
  caption: [Sponge datasets. The training set contains 1 098 804 nodal values and 12 071 168
  directed edges (81 MB of CSV); its generation took 7 minutes on 6 cores.],
) <tab-sponge-sets>

#figure(img("sponge_stats.png"),
  caption: [The 1000 training sponges. Left: mesh sizes. Middle: maximum nodal temperature of each
  sponge (logarithmic scale); a few sponges exceed 200 °C. Right: large cavities (large $r$) and weak
  cooling (small $h$) produce the hottest parts.],
) <fig-sponge-stats>

== Data quality <sec-data-quality>

Two checks of the sponge data affect the interpretation of all subsequent results.

*1. Rare numerical artefacts.* Since heat only enters the part, no node can be colder than both
$T_0$ and the ambient air. Nevertheless, one training sponge out of 1000 contains 4 nodes up to
76 °C _below_ this bound. In an earlier sponge dataset, one sample contained 7 nodes at up to
1691 °C, while 99 % of its nodes remained below 87 °C. Both artefacts originate from the explicit
convection term on the very small elements that gmsh generates where two cavities almost touch.
They are rare, but a single such node dominates the RMSE; the MAE per simulation is therefore used
as the main metric.

*2. Mesh dependence of the reference solution.* The same sponge was meshed at three resolutions:
#align(center, table(columns: 4, align: center,
  [`res`], [nodes], [mean T (°C)], [max T (°C)],
  [6], [556], [56.4], [105.2],
  [12], [2184], [55.7], [94.4],
  [25], [13 434], [55.3], [87.5]))
The mean temperature changes by about 1 °C, but the maximum temperature changes by 18 °C between
`res` 6 and 25. The training data (`res` 5–10) is therefore _not mesh-converged_: its hot-spot
temperatures differ by several degrees from those of a fine mesh. A model cannot be more accurate
than its training data, and any comparison with a coarse-mesh reference has an error floor of this
order.

#figure(grid(columns: 3, gutter: 4pt, img("sponge_res_6.png"), img("sponge_res_12.png"), img("sponge_res_25.png")),
  caption: [The same sponge meshed with `res` = 6, 12 and 25 (556, 2184 and 13 434 nodes).],
) <fig-sponge-res>
