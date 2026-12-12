#import "../common.typ": *

= Models for random sponges <sec-sponge>

#idea(title: "Motivation")[None of the cube models applies to sponges. The MLP and POD require a
fixed set of nodes. The coordinate MLP can predict at any point, but its only geometric input is
$(x, y, z)$: it cannot account for a cavity that lies between the point and the heated face and
blocks the heat flow. A model for sponges must use the _neighbourhood_ of each node and propagate
information through the part, as conduction does. Graph neural networks have exactly this
structure.]

== Baseline

Predicting the mean training temperature (#calc.round(sstats.T_mean, digits: 1) °C) at every node
gives an MAE of #sm("mean", "split") °C on the 150 test sponges. The sponges vary much more than the
cube: the maximum nodal temperature ranges from 53 to 270 °C (@fig-sponge-stats).

== Graph neural network (GNN)

#idea(title: "Motivation")[Conduction transfers heat between neighbouring nodes. A _message-passing_
network @gilmer2017mpnn @pfaff2021meshgraphnets follows the same principle: each node holds a
vector (its _state_); at each round, it receives a message from each neighbour and updates its
state. After $L$ rounds, a node has received information from all nodes up to $L$ edges away. The
same small networks are applied at every node, so a single model applies to any mesh.]

*Method* (`models/gnn.py`, implemented in PyTorch).
+ An MLP _encodes_ the 7 inputs of each node, $(T_0, Phi_0, h, x, y, z, "heated")$, into a state of
  dimension 64.
+ This is repeated $L$ times: for each edge $j -> i$, an MLP computes a message from the states of
  $i$ and $j$; node $i$ averages its incoming messages, and a second MLP updates its state
  ($h_i <- h_i + "update"(h_i, "mean message")$).
+ A linear layer maps the final state to the temperature.

Two versions had been trained, with $L = 4$ rounds (142 k parameters) and $L = 8$ rounds (274 k), using
batches of 4 sponges and Adam with a cosine schedule over 100 epochs (less than 10 minutes each on
the GPU).

*Results.* On the 150 test sponges (resolutions 5–10, as in training), the 4-round GNN reaches
*#sm("gnn", "split") °C* (CI #ci("gnn", "split")), i.e. #nm("gnn", "split") of the temperature
range of each sponge, 3.7 times lower than the baseline. With 8 rounds, the error decreases to
*#sm("gnn8", "split") °C* (CI #ci("gnn8", "split"), #nm("gnn8", "split")), the lowest of all sponge
models on meshes similar to the training meshes. We attribute the gain to the larger receptive field
(8 edges instead of 4), which can capture heat paths that wind around the cavities; this explanation
was not tested separately.

== Graph neural operator (GNO)

#idea(title: "Motivation")[The receptive field of a GNN is defined in _edges_, not in metres. With
`res` = 5 an edge is about 20 cm long; with `res` = 25 it is about 4 cm. Four rounds therefore
cover 80 cm on a coarse mesh but only 16 cm on a fine one, and the mean over the neighbours
changes meaning when a node has 40 neighbours instead of 10. The GNN was therefore expected to fail
on finer meshes, which are precisely the meshes a user would provide to obtain more detail. A
_neural operator_ is designed to be independent of the discretisation: it operates on physical
distances (@fig-receptive).]

#figure(
  grid(columns: 1, gutter: 6pt,
    img("receptive_field_not_dense.png", w: 82%), [(a) coarse mesh],
    img("receptive_field_dense.png", w: 82%), [(b) fine mesh],
  ),
  caption: [Neighbourhood of the centre node (cross) in one round, on a 2D schematic mesh. Left:
  standard message passing (GNN), whose neighbours are the nodes linked by an edge. Right: GNO,
  whose neighbours are the nodes within a fixed physical radius (green ball). On the coarse mesh
  (a) both neighbourhoods have a similar size. On the fine mesh (b) the GNN neighbourhood shrinks
  with the edge length, while the GNO ball keeps the same size and contains much more nodes.],
) <fig-receptive>

*Method* (`models/gno.py`, based on the graph kernel network of Li et al. @li2020gkn).
- Each node is encoded from the same 7 inputs as in the GNNs.
- The neighbours of a node are the nodes located within a ball of radius 0.15 m, whatever the mesh.
  Twelve rounds therefore cover 1.8 m at any resolution, more than the size of the part.
- A message depends on the states of both nodes, on their _relative position_
  $(Delta x, Delta y, Delta z) \/ 0.15$ and on their distance. The mean of the messages approximates
  an integral over the ball, which does not depend on the mesh provided that the nodes sample the
  ball uniformly in volume. Gmsh meshes do not fully satisfy this condition (@sec-gno-residual).
- On a fine mesh, a ball contains hundreds of nodes; at most 24 of them are drawn at random (a new
  draw at each training step, which also acts as a regulariser).
- At each round, the mean state over the whole sponge is supplied to every node, so that each node
  receives global information about the part (analogous to the global heat balance).

Each message, update and global network is a two-layer MLP followed by layer normalisation. The model has 7.26 M parameters (states of dimension 256, 12 rounds). A first
version with states of dimension 128 and 6 rounds (932 k parameters) required 6.8 GB of GPU memory
with batches of 4 sponges, because the activations of every message are stored for
backpropagation. Each round is therefore _gradient-checkpointed_: only the node
states are stored, and the messages are recomputed during the backward pass. The memory then
hardly depends on the number of rounds, which made the deeper model possible.

The training settings of the GNO differ from those of the GNNs, to reduce the training time of
this larger model: bfloat16 mixed precision and batches of 16 sponges (instead of fp32 and
batches of 4), with the same optimiser, cosine schedule and 100 epochs. The peak GPU memory is
2.8 GB and one epoch takes about 30 s. Scaling the learning rate with the batch size was tested:
over 15 epochs, rates of $10^(-3)$, $2 dot 10^(-3)$ and $4 dot 10^(-3)$ gave similar validation
errors, the lowest for $10^(-3)$, which was retained (the same rate as for the GNNs).

*Results.* On the test split, the GNO reaches *#sm("gno", "split") °C* (CI #ci("gno", "split")),
#nm("gno", "split") of the range. This lies between the two GNNs, and the confidence intervals
overlap. On meshes similar to the training meshes, the GNO therefore provides no clear
improvement.

#figure(img("sponge_training_curves.png", w: 82%),
  caption: [Training (solid) and validation (dashed) losses of the graph models. All three models
  overfit, the GNO the most: the training loss keeps decreasing faster than the validation loss.],
) <fig-sponge-train>

== Effect of the mesh resolution <sec-resolution>

This is the experiment for which the GNO was designed. All models were trained on `res` 5–10 only,
then evaluated on new sponges meshed at `res` 7 (within the training range), 12 (slightly finer),
18 and 25 (2.5 times finer than any training mesh, about 14 000 nodes per sponge).

#figure(
  grid(columns: (1.45fr, 1fr), gutter: 8pt, align: horizon,
    img("sponge_resolution.png"),
    {
      set text(9pt)
      table(columns: 5, align: (left, right, right, right, right),
        [`res`], [mean], [GNN-4], [GNN-8], [GNO],
        ..("7", "12", "18", "25").map(k => (k, sm("mean", k), sm("gnn", k), sm("gnn8", k), sm("gno", k))).flatten())
    }),
  caption: [MAE per simulation (°C) as a function of the mesh resolution of the test sponges. Grey
  band: resolutions present in training. Error bars: 95 % confidence intervals.],
) <fig-sponge-resolution>

@fig-sponge-resolution leads to the following observations.

- *All three models lose accuracy on much finer meshes.* From `res` 7 to `res` 25, the error rises
  from #sm("gnn", "7") to #sm("gnn", "25") °C for the 4-round GNN, from #sm("gnn8", "7") to
  #sm("gnn8", "25") °C for the 8-round GNN and from #sm("gno", "7") to #sm("gno", "25") °C for the
  GNO. All remain below the constant baseline (#sm("mean", "25") °C).
- *The GNO has no consistent advantage.* It is the most accurate model at `res` 12, but not at
  `res` 18 or 25, where the 4-round GNN has the lowest mean error. At `res` 25 the confidence
  intervals of the GNO and of the 4-round GNN overlap, and only 12 sponges are available.
- *All three underestimate the temperature at `res` 25*, by
  #fmt(calc.abs(S("gnn", "25").bias), d: 1) °C (4-round GNN),
  #fmt(calc.abs(S("gnn8", "25").bias), d: 1) °C (8-round GNN) and
  #fmt(calc.abs(S("gno", "25").bias), d: 1) °C (GNO) on average.

The expected failure of the GNNs on fine meshes was therefore not observed once $r$ and `res` were
removed from their inputs.

#idea(title: "Effect of the generation parameters")[In a previous version of the experiment, the
GNNs also received the cavity radius $r$ and the resolution `res`. At `res` 25, far outside the
training values (5 to 10), their errors were then 19.1 °C (4 rounds) and 63.9 °C (8 rounds), the
latter much worse than the constant baseline. Without these two inputs the errors are
#sm("gnn", "25") °C and #sm("gnn8", "25") °C. The failure was thus caused mainly by the inputs, and
not by message passing along mesh edges. The price is a higher error on training-like meshes: the
test error was 3.71 °C and 2.73 °C with $r$ and `res`.]

@fig-sponge-map25 shows one sponge at `res` 25. The three models make errors of similar structure:
they overestimate the temperature on the heated face and underestimate it in the region behind.

#figure(
  grid(columns: 4, gutter: 2pt,
    img("sponge_map_res25_true.png"), img("sponge_map_res25_err_gnn.png"), img("sponge_map_res25_err_gnn8.png"), img("sponge_map_res25_err_gno.png"),
    align(center, text(8.5pt)[reference T (°C)]), align(center, text(8.5pt)[GNN-4 error]),
    align(center, text(8.5pt)[GNN-8 error]), align(center, text(8.5pt)[GNO error])),
  caption: [One test sponge at `res` 25 (15 416 nodes), the median case of the GNO. Left: reference
  temperature, from 28 °C (black) to 80 °C (yellow). Errors: blue = underestimation, red =
  overestimation, colour scale ±29 °C. MAE: GNN-4 6.2 °C, GNN-8 9.4 °C, GNO 9.6 °C.],
) <fig-sponge-map25>

=== Sources of the error at res 25 <sec-gno-residual>

The causes have not been isolated. The reference
solution itself changes with the mesh (@sec-data-quality), and the models have learned the
coarse-mesh solution. For the GNO, a further possible cause is that its global state is an average
over _nodes_ rather than over _volume_: the fraction of nodes on the heated face decreases from
9.8 % (training) to 5.6 % (`res` 25). The GNNs have no such average and are also biased, so this
cannot be the only cause.

== Distribution of the errors

#figure(img("sponge_where_gno.png"),
  caption: [GNO errors on the 150 test sponges. Left: error as a function of the convection
  coefficient $h$ and the cavity radius $r$. Right: error as a function of the temperature range of
  the sponge.],
) <fig-sponge-where>

The pattern observed for the cube appears again (@fig-sponge-where): the most difficult sponges
combine *weak cooling and large cavities*. Over the 150 test sponges, the Pearson correlation of the GNO error with $r$ is +0.33 and with
$h$ −0.40. Large cavities produce thin walls and poorly connected regions that reach high
temperatures, and weak cooling keeps the part far from steady state. The error increases with the
temperature range of the sponge (correlation +0.58), so that the relative error remains about 6 %.
The models have difficulty with sharp, localised hot spots, which are also the regions where the
coarse-mesh data is least accurate.

#limit[
- *Accuracy*: about 4 °C, i.e. 6 to 7 % of the temperature range, against 0.3 % for the MLP on the
  cube. Variable geometry is a much harder problem, and the 700 training sponges (70 % of 1000) are
  few for it (all models overfit).
- *Data quality*: the training data comes from coarse, non-converged meshes and contains rare
  numerical artefacts. Since the reference fields themselves carry errors of several °C at hot spots
  (@sec-data-quality), test errors below this level cannot be measured reliably.
- *Mesh transfer*: all three models are less accurate on much finer meshes than the training
  meshes.
- *GNO*: no consistent gain over the GNNs, a higher cost (neighbour search, 7.26 M parameters,
  recomputation of every round during training) and random neighbour sampling, which makes the
  predictions depend slightly on the draw.
- *Scope*: one material, one heated face, spherical cavities and a single output time. Real parts
  would require more varied geometries and probably the complete time history.
]
