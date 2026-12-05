#import "../common.typ": *

= Models for random sponges <sec-sponge>

None of the cube models can be used on sponges. The MLP and POD need a fixed list of nodes. The
coordinate MLP could predict at any point, but it only receives $(x, y, z)$ and therefore cannot know
that a hole between the point and the heated face blocks the heat. A model for sponges must use the
neighbourhood of each node and propagate information through the part, as conduction does. Each
sponge is therefore represented as a graph, and the models of this chapter operate on that graph.

== Baseline

Predicting the mean training temperature (#calc.round(sstats.T_mean, digits: 1) °C) everywhere gives
an MAE of #sm("mean", "split") °C on the 150 test sponges. Sponges vary much more than the cube: the
hottest node ranges from 53 to 270 °C (@fig-sponge-stats).

== Graph neural network (GNN)

#idea(title: "Why")[In the discretised heat equation, each node is coupled only to its mesh
neighbours. A _message-passing_ network @gilmer2017mpnn has the same local structure: each node holds a
vector of numbers (its _state_); at every round it receives a message from each neighbour and updates
its state. After $L$ rounds, the receptive field of a node covers all nodes up to $L$ links away. The
same small networks are used at every node, so one model applies to any mesh.]

*How it works* (`models/gnn.py`, plain PyTorch).
+ An MLP encodes the 9 inputs of each node into a state of 64 numbers.
+ $L$ times: for every link $j -> i$, an MLP computes a message from the states of $i$ and $j$; node
  $i$ averages its messages, and another MLP updates its state ($h_i <- h_i + "update"(h_i, "mean message")$).
+ A linear layer reads the temperature from the final state.

We trained two versions, with $L = 4$ rounds (142 k parameters) and $L = 8$ rounds (274 k), with
batches of 4 sponges and Adam with a cosine schedule over 100 epochs (about 15 and 25 minutes on the GPU).

*Results.* On the 150 test sponges (resolutions 5–10, like training), the 4-round GNN reaches
*#sm("gnn", "split") °C* (CI #ci("gnn", "split")), i.e. #nm("gnn", "split") of the temperature range of
each sponge, 4.5 times better than the baseline. With 8 rounds it improves to
*#sm("gnn8", "split") °C* (CI #ci("gnn8", "split"), #nm("gnn8", "split")), the best of all our sponge
models on meshes like the training ones. We attribute the gain to the larger receptive field (8 links
instead of 4), which can capture heat paths that wind around holes; this explanation was not tested
separately.

== Graph neural operator (GNO)

#idea(title: "Why")[A GNN counts in _links_, not in metres. With `res` = 5 a link is about 20 cm long,
with `res` = 25 about 4 cm. With four rounds, the receptive field therefore spans about 80 cm on a
coarse mesh but only 16 cm on a fine one, and the neighbour average changes meaning when the node
degree grows from about 10 to 40. We therefore expected the GNN to fail on finer meshes, which are
precisely the meshes needed for more spatial detail. A _neural operator_ is designed to be independent
of the mesh: it works with physical distances.]

*How it works* (`models/gno.py`, after the graph kernel network of Li et al. @li2020gkn).
- The neighbours of a node are the nodes within a ball of radius 0.15 m, whatever the mesh. Six
  rounds therefore reach 0.9 m at any resolution.
- A message depends on the states of both nodes and on their relative position
  $(Delta x, Delta y, Delta z) \/ 0.15$ and distance. Averaging the messages approximates an integral
  over the ball, which does not depend on the mesh provided the nodes sample the ball uniformly in
  volume. Gmsh meshes do not fully satisfy this condition, which contributes to the bias discussed
  in @sec-gno-residual.
- On a fine mesh a ball holds hundreds of nodes; at most 24 are drawn at random (a new draw at every
  training step, which also acts as a regulariser).
- At every round, the mean state of the whole sponge is given back to every node. This global pooling
  term plays a role analogous to the global energy balance.
- The input `res` is ignored: the answer must not depend on the mesh.

It has 932 k parameters (states of 128 numbers, 6 rounds); 100 epochs take about 20 minutes on the
GPU (12 s per epoch, 6.8 GB of GPU memory with batches of 4 sponges).

*Results.* On the test split, the GNO reaches *#sm("gno", "split") °C* (CI #ci("gno", "split")),
#nm("gno", "split") of the range: between the two GNNs, and the confidence intervals overlap. This
agrees with an earlier run on a previous version of the sponge dataset (3.3 °C). On meshes similar to
the training ones, the GNO does not improve on the GNNs; its advantage appears when the mesh
resolution changes (@sec-resolution).

#figure(img("sponge_training_curves.png", w: 82%),
  caption: [Training (solid) and validation (dashed) losses of the graph models. All three overfit:
  the training loss keeps falling while the validation loss stalls after 40–80 epochs.],
) <fig-sponge-train>

== Changing the mesh resolution <sec-resolution>

This test measures robustness to mesh refinement, the property the GNO was designed for. All models
were trained on `res` 5–10 only, then
tested on new sponges meshed at `res` 7 (inside the training range), 12 (a bit finer), 18 and 25
(2.5 times finer than anything seen, about 14 000 nodes per sponge).

#figure(
  grid(columns: (1.45fr, 1fr), gutter: 8pt, align: horizon,
    img("sponge_resolution.png"),
    {
      set text(9pt)
      table(columns: 5, align: (left, right, right, right, right),
        [`res`], [mean], [GNN-4], [GNN-8], [GNO],
        ..("7", "12", "18", "25").map(k => (k, sm("mean", k), sm("gnn", k), sm("gnn8", k), [*#sm("gno", k)*])).flatten())
    }),
  caption: [MAE per simulation (°C) against the mesh resolution of the test sponges. Grey band:
  resolutions seen in training. Bars: 95 % confidence intervals.],
) <fig-sponge-resolution>

@fig-sponge-resolution gives the results:

- *Both GNNs break down on fine meshes*, and in opposite directions. At `res` 25 the 4-round GNN is
  on average #fmt(calc.abs(S("gnn", "25").bias), d: 1) °C too cold, and the 8-round GNN
  #fmt(S("gnn8", "25").bias, d: 1) °C too hot. Both are worse than predicting a constant. The
  better GNN on coarse meshes (8 rounds) is the worse one on fine meshes. This is consistent with
  GNN-8 depending more strongly on link count and node degree, both of which change with resolution.
- *The GNO degrades moderately*: from #sm("gno", "7") °C to #sm("gno", "25") °C while the mesh
  becomes 2.5 times finer than in training, i.e. 4 times
  better than the 4-round GNN and 14 times better than the 8-round GNN there. Its error stays near 8 %
  of the temperature range.

@fig-sponge-map25 shows one sponge at `res` 25. The GNN errors cover the whole part (a uniform shift);
the GNO error is small almost everywhere, and concentrated next to the heated face, where the field
changes fastest.

#figure(
  grid(columns: 4, gutter: 2pt,
    img("sponge_map_res25_true.png"), img("sponge_map_res25_err_gnn.png"), img("sponge_map_res25_err_gnn8.png"), img("sponge_map_res25_err_gno.png"),
    align(center, text(8.5pt)[true T (°C)]), align(center, text(8.5pt)[GNN-4 error]),
    align(center, text(8.5pt)[GNN-8 error (saturated)]), align(center, text(8.5pt)[GNO error])),
  caption: [One test sponge at `res` 25 (11 197 nodes), the median case of the GNO. Left: true
  temperature, 20 °C (black) to 55 °C (yellow). Errors: blue = too cold, red = too hot, colour scale
  ±30 °C. MAE: GNN-4 15.2 °C, GNN-8 80.5 °C, GNO 3.1 °C.],
) <fig-sponge-map25>

=== Sources of the residual error at res 25 <sec-gno-residual>

Two factors likely contribute to the GNO error of #sm("gno", "25") °C at `res` 25, although the
present experiments do not separate their effects. First, the reference
solution itself changes with the mesh (@sec-data-quality): the model was trained on coarse-mesh
solutions. Second, the GNO is slightly too cold on fine meshes (bias
#fmt(S("gno", "25").bias, d: 1) °C at `res` 25). A plausible explanation is that its global state is
an average over _nodes_, not over _volume_. gmsh places relatively more nodes inside a fine mesh than
on its faces, so the share of nodes on the heated face falls from 10.3 % (training) to 5.6 %
(`res` 25), and the global average under-represents the heat input. Weighting each node by its volume
is expected to reduce this bias; it has not yet been tested (@sec-conclusion).

== Where the errors are

#figure(img("sponge_where_gno.png"),
  caption: [GNO errors on the 150 test sponges. Left: error against cooling $h$ and hole radius $r$.
  Right: error against the temperature range of the sponge.],
) <fig-sponge-where>

The same pattern as for the cube appears (@fig-sponge-where): the hardest sponges have *weak cooling and
big holes*. Over the 150 test sponges, the Pearson correlation of the GNO error with $r$ is +0.55 and
with $h$ −0.44. Big holes make thin
walls and isolated regions that heat up a lot, and weak cooling keeps the part far from steady state.
The error grows with the temperature range of the sponge (correlation +0.67), so the relative error
stays about 5 %. The largest GNO errors occur at sharp, local hot spots, which are also where the
coarse-mesh data is least accurate.

#limit[
- *Accuracy*: about 3 °C, i.e. 4 to 5.5 % of the temperature range, against 0.3 % for the MLP on the
  cube. Variable geometry is a much harder problem, and
  the 700 training sponges (70 % of 1000) are few for it (all models overfit).
- *Data quality*: the training data comes from non-converged coarse meshes and contains rare numerical
  artefacts. Since the reference fields themselves carry errors of several °C at hot spots
  (@sec-data-quality), test errors below this level cannot be measured reliably.
- *GNNs do not transfer across meshes*: they must be used on meshes like the training ones.
- *GNO*: a small cold bias on fine meshes (node average instead of volume average), a higher cost
  (neighbour search, 6.8 GB of GPU memory with batches of 4), and random neighbour sampling, which
  makes its predictions depend slightly on the draw.
- *Scope*: one material, one heated face, spherical holes, and one output time. Real parts would need
  more varied geometry, and probably the whole time history.
]

