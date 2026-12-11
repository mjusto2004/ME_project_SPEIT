#import "../common.typ": *

= Models for the fixed cube <sec-cube>

#figure(img("cube_learning_curve.png", w: 88%),
  caption: [Error on the 100 independent simulations as a function of the dataset size (70 % of it is
  used for fitting, 15 % for validation). Shaded areas: 95 % confidence intervals. Both axes are
  logarithmic. From 90 simulations onwards, the error of POD + GP is two to three orders of magnitude
  lower than that of the other models.],
) <fig-learning>

== Baseline: mean field

Predicting the mean training field for every simulation gives an MAE of
#fmt(get("mean", 720).sim_MAE, d: 1) °C. This value is the reference to improve upon; it also shows
that the fields vary strongly between simulations (mean temperatures from 37 to 98 °C).

== Multi-layer perceptron (MLP)

#idea(title: "Motivation")[The most direct approach is a neural network that maps the 3 inputs to
the 560 nodal temperatures. It requires no knowledge of the physics or of the
mesh, which makes it the natural first model.]

*Method.* The network has four fully connected layers, $3 -> 128 -> 256 -> 256 -> 560$, with ReLU
activations (243 k parameters). Inputs and outputs are standardised (zero mean and unit variance,
computed on the training set). The mean squared error is minimised with Adam @kingma2015adam
(learning rate $10^(-3)$, batch size 64), and the epoch with the lowest validation error is kept.
Two learning-rate schedules were compared: a constant rate with early stopping (patience of 30
epochs), and a *cosine* schedule @loshchilov2017sgdr (10 warm-up epochs, then a smooth decrease to
0 over 1500 epochs).

#figure(
  table(columns: 6, align: (left, right, right, right, right, right),
    [MAE per simulation (°C)], [90], [180], [360], [720], [95 % CI at 720],
    [mean field], ..(90, 180, 360, 720).map(n => fmt(get("mean", n).sim_MAE, d: 2)), [],
    [MLP, constant lr], ..(90, 180, 360, 720).map(n => fmt(get("mlp", n).sim_MAE)),
      [#fmt(get("mlp", 720).sim_MAE_lo) – #fmt(get("mlp", 720).sim_MAE_hi)],
    [MLP, cosine lr], ..(90, 180, 360, 720).map(n => fmt(get("mlp_cos", n).sim_MAE)),
      [#fmt(get("mlp_cos", 720).sim_MAE_lo) – #fmt(get("mlp_cos", 720).sim_MAE_hi)],
    [POD + ridge], ..(90, 180, 360, 720).map(n => fmt(get("pod_ridge", n).sim_MAE)),
      [#fmt(get("pod_ridge", 720).sim_MAE_lo) – #fmt(get("pod_ridge", 720).sim_MAE_hi)],
    [POD + GP], ..(90, 180, 360, 720).map(n => fmt(get("pod_gp", n).sim_MAE)),
      [#fmt(get("pod_gp", 720).sim_MAE_lo) – #fmt(get("pod_gp", 720).sim_MAE_hi)],
  ),
  caption: [All cube models on the same 100 independent simulations, as a function of the number of
  simulations in the dataset. The coordinate MLP (@sec-coord) reaches 0.093 °C with 360
  simulations.],
) <tab-cube>

*Results.* With 720 simulations, the MLP reaches an error of 0.064 °C, 150 times lower than the
baseline and 0.3 % of the temperature range. It requires a large amount of data: increasing the
number of simulations by a factor of 8 (from 90 to 720) reduces the error by a factor of 5 to 6,
with no sign of saturation. The cosine schedule gives a lower error at every dataset size (−12 to
−30 %). @fig-training explains this difference: with a constant rate, the validation error
fluctuates strongly and early stopping selects a noisy epoch, whereas with the cosine schedule the
validation error is stable at the end of training and the network converges to a better minimum.

#figure(img("cube_training_curves.png"),
  caption: [Training (solid) and validation (dashed) losses of the MLP. With 90 simulations, the
  training loss is 300 times lower than the validation loss: the network overfits. With 720
  simulations, the two curves remain close.],
) <fig-training>

#figure(
  grid(columns: 4, gutter: 3pt,
    img("cube_errmap_true.png"), img("cube_errmap_pred_mlp.png"), img("cube_errmap_err_mlp.png"), img("cube_errmap_err_gp.png"),
    align(center, text(8.5pt)[reference (74 – 101 °C)]), align(center, text(8.5pt)[MLP prediction]),
    align(center, text(8.5pt)[MLP error (°C)]), align(center, text(8.5pt)[POD + GP error (*m*°C)])),
  caption: [Test simulation with the largest MLP error ($Phi_0 = 26 space 560$, $h = 60$). The MLP
  error is a nearly uniform offset of −0.44 °C: the spatial pattern is correct, but the temperature
  level is not. POD + GP on the same case: 0.07 m°C on average and 0.4 m°C at most.],
) <fig-errmap>

#idea(title: "Interpretation")[@fig-errmap is the key observation of this section: the MLP
reproduces the spatial pattern but not the temperature level. Its 560 outputs are independent
numbers, and the network has to learn by itself that they vary together. If the fields are
essentially a fixed pattern whose amplitude changes, this structure should be built into the model
rather than learned. This observation motivated the use of POD.]

#limit[
- Requires many simulations: 720 to reach 0.06 °C, and the error is still decreasing.
- Bound to one mesh: the 560 outputs correspond to 560 fixed nodes; a new mesh or geometry requires
  a new model.
- Poor extrapolation (@sec-extrap): the error increases by a factor of 57 outside the training
  range of $h$.
- Noisy training: the result depends on the learning-rate schedule.
]

== Coordinate MLP <sec-coord>

#idea(title: "Motivation")[The field MLP has 560 separate outputs. An alternative is to predict the
temperature _at one point_: $(T_0, Phi_0, h, x, y, z) -> T$. The same weights are then shared by all
nodes, 360 simulations provide 201 600 training rows instead of 360, and the model is not tied to a
mesh, since it can be evaluated at any point.]

*Method.* An MLP $6 -> 256 -> 256 -> 256 -> 256 -> 1$ (199 k parameters) is trained on the
`pointwise` dataset with batches of 4096 points and a cosine schedule over 300 epochs (about
4 minutes on the GPU).

*Results.* @tab-coord-curve follows the layout of @tab-cube: the coordinate MLP is trained with
90, 180, 360 and 720 simulations (the same simulations and split as the field MLP, with the same
settings at every size) and evaluated on the same 100 independent simulations. The field MLP with
the cosine schedule is repeated for comparison.

#let coord = json("../results/cube_coord_curve.json")
#let getc(n) = coord.find(r => r.n == n)
#figure(
  table(columns: 6, align: (left, right, right, right, right, right),
    [MAE per simulation (°C)], [90], [180], [360], [720], [95 % CI at 720],
    [mean field], ..(90, 180, 360, 720).map(n => fmt(get("mean", n).sim_MAE, d: 2)), [],
    [field MLP, cosine lr], ..(90, 180, 360, 720).map(n => fmt(get("mlp_cos", n).sim_MAE)),
      [#fmt(get("mlp_cos", 720).sim_MAE_lo) – #fmt(get("mlp_cos", 720).sim_MAE_hi)],
    [coordinate MLP, cosine lr], ..(90, 180, 360, 720).map(n => fmt(getc(n).sim_MAE)),
      [#fmt(getc(720).sim_MAE_lo) – #fmt(getc(720).sim_MAE_hi)],
  ),
  caption: [Learning curve of the coordinate MLP on the same 100 independent simulations as
  @tab-cube.],
) <tab-coord-curve>

The coordinate MLP has the lower mean error at every dataset size, but at 720 simulations the
difference (0.054 against 0.064 °C) is not significant: the 95 % bootstrap interval of the paired
difference, $-0.002$ to $0.022$ °C, contains zero. The mean also conceals the distribution of the
errors. With 90 and 180 simulations, the two models have similar median errors and each is more
accurate on about half of the test simulations (the coordinate MLP on 49 and 54 of 100); the lower
mean of the coordinate MLP results mainly from smaller large errors. With 720 simulations, the
field MLP has the lower median (0.040 against 0.052 °C) and is more accurate on 68 simulations,
whereas the coordinate MLP has a much lower 95th percentile (0.072 against 0.197 °C).

@tab-coord details the 360-simulation case. On the same 360-simulation dataset, from which both
models use the same 252 simulations for training (141 120 rows for the coordinate MLP), the
coordinate MLP has the lower mean error, *0.093 °C* against 0.160 °C, and is more accurate on 77 of
the 100 independent simulations. The gap is smaller for the median than for the 95th percentile, so
a large part of the improvement comes from a reduction of the largest errors. The field MLP trained
with 720 simulations has lower mean and median errors than the coordinate MLP trained with 360, and
is more accurate on 84 of the 100 simulations; its 95th percentile remains higher.

// coordinate MLP and median / 95th percentile values: computed from results/*_independent.csv
#figure(
  table(columns: 4, align: (left, right, right, right),
    [MAE per simulation (°C)], [Coordinate MLP], [Field MLP], [Field MLP],
    [simulations in the dataset], [360], [360], [720],
    [of which used for training], [252], [252], [504],
    [mean], [0.093], [0.160], [0.064],
    [95 % CI of the mean], [0.087 – 0.099],
      [#fmt(get("mlp_cos", 360).sim_MAE_lo) – #fmt(get("mlp_cos", 360).sim_MAE_hi)],
      [#fmt(get("mlp_cos", 720).sim_MAE_lo) – #fmt(get("mlp_cos", 720).sim_MAE_hi)],
    [median], [0.084], [0.117], [0.040],
    [95th percentile], [0.152], [0.463], [0.197],
  ),
  caption: [Coordinate MLP and field MLP (cosine schedule) on the same 100 independent simulations.
  The median and the 95th percentile are computed over the errors of these 100 simulations.],
) <tab-coord>

This comparison concerns two complete training configurations, not the effect of the coordinate
input alone: the two networks also differ in architecture, number of parameters (199 k against
243 k), batch size and number of epochs (300 against 1500). The confidence intervals reflect the
choice of test simulations, not the variability between training runs (one run per model and
size). The rows of one simulation share the same $(T_0, Phi_0, h)$ and are therefore not
independent examples. Training and test also use the same 560 node positions; predictions between
nodes were not evaluated.

#block(breakable: false, limit[
- The geometry is still fixed: $(x, y, z)$ gives the _position_ of the point but no information
  about its _surroundings_. A cavity elsewhere in the part changes the temperature at a point, and
  this model cannot represent that effect.
- A full field requires 560 network evaluations instead of one (still fast on a GPU).
])

== POD + regression <sec-pod>

#idea(title: "Motivation")[If all fields share a small number of spatial patterns, they can be
written as $T(bold(x)) approx overline(T)(bold(x)) + sum_(i=1)^k c_i phi_i (bold(x))$: a mean field
plus $k$ fixed patterns (_modes_) with coefficients $c_i$. The learning problem then reduces from
"3 inputs $->$ 560 outputs" to "3 inputs $->$ $k$ coefficients", which requires much less data.]

*Method.* _Proper Orthogonal Decomposition_ (POD) @holmes1996pod computes the optimal modes in the
least-squares sense, by a singular value decomposition (SVD) of the centred training fields.
@fig-pod shows the decay of the variance: the first mode alone explains 99.5 % of the variance,
three modes 99.9998 %, and five modes all but $10^(-9)$. We keep $k = 5$ modes. A regression model
then predicts $(c_1, ..., c_5)$ from $(T_0, Phi_0, h)$. Two regressors were compared:

- *ridge regression* @hoerl1970ridge, with the regularisation strength selected by
  cross-validation, on 9 features derived from the physics: $T_0, Phi_0, h, Phi_0\/h, T_0\/h, 1\/h,
  Phi_0 h, T_0 h, h^2$;
- *Gaussian process* (GP) regression @rasmussen2006gp, one per mode, with an anisotropic RBF kernel
  (one length scale per input) and a small noise term; the hyper-parameters are fitted by maximum
  likelihood.

#figure(
  grid(columns: (1.5fr, 1fr), gutter: 6pt, align: horizon,
    img("pod_spectrum.png"),
    grid(columns: 3, gutter: 2pt, img("pod_mode_1.png"), img("pod_mode_2.png"), img("pod_mode_3.png"),
      align(center, text(8pt)[mode 1]), align(center, text(8pt)[mode 2]), align(center, text(8pt)[mode 3]))),
  caption: [Left: fraction of the variance per POD mode and residual variance after keeping $k$
  modes. Right: the first three modes (red: positive, blue: negative). Mode 1 represents the heating
  around the channel; mode 2 changes the contrast between the channel and the corners.],
) <fig-pod>

*Results.* POD + GP is by far the most accurate model: *0.0001 °C* with 720 simulations and
0.0003 °C with 90. This is 600 times more accurate than the best MLP trained on the same data;
with only 90 simulations, it is still 190 times more accurate than the MLP trained on 720. Fitting
takes a few seconds on a CPU. POD + ridge levels off at about 0.08 °C whatever the dataset size:
its error is limited by the chosen set of features, not by the amount of data.

The accuracy of the GP is explained by the nature of the problem. The map
$(T_0, Phi_0, h) -> (c_1, ..., c_5)$ is very smooth and has only 3 inputs, and the FEM data is free
of noise. These are the conditions in which GP regression performs best: it interpolates the
training points with a smooth function whose smoothness is learned from the data. A neural network
trained by stochastic gradient descent does not reach this level of precision.

#limit[
- *Minimum amount of data* (@fig-learning). With 10, 20 and 45 simulations, the GP error is
  #fmt(limits.pod_gp_10, d: 2), #fmt(limits.pod_gp_20, d: 2) and #fmt(limits.pod_gp_45, d: 2) °C;
  below about 50 simulations, ridge regression is equally or more accurate. The GP requires enough
  points to estimate its length scales; its error then decreases by three orders of magnitude
  between 45 and 90 simulations.
- *Fixed mesh and geometry*: the modes are vectors defined on the 560 nodes. For the sponges, where
  each sample has a different mesh, POD cannot be applied directly.
- *Small number of inputs*: the cost of a GP scales as $O(n^3)$ with the number of training points,
  and its advantage decreases as the number of inputs grows (for example tens of geometric
  parameters).
- *Extrapolation* remains a weakness (next section).
]

== Extrapolation test <sec-extrap>

#idea(title: "Motivation")[In practice, a surrogate is also queried slightly outside its training
range. Each model was retrained on the 482 training simulations with $h >= 100$ only, and evaluated
on the 100 independent simulations, 39 of which have $h < 100$ and therefore lie outside the
training range.]

#figure(
  grid(columns: (1.55fr, 1fr), gutter: 8pt, align: horizon,
    img("cube_extrapolation.png"),
    table(columns: 4, align: (left, right, right, right),
      [MAE (°C)], [$h >= 100$], [$h < 100$], [$h < 70$],
      [MLP (cos.)], fmt(limits.extrap_mlp.inside), fmt(limits.extrap_mlp.outside, d: 2), fmt(limits.extrap_mlp.far_h_lt_70, d: 2),
      [POD + ridge], fmt(limits.extrap_pod_ridge.inside), fmt(limits.extrap_pod_ridge.outside, d: 2), fmt(limits.extrap_pod_ridge.far_h_lt_70, d: 2),
      [POD + GP], fmt(limits.extrap_pod_gp.inside), fmt(limits.extrap_pod_gp.outside), fmt(limits.extrap_pod_gp.far_h_lt_70),
    )),
  caption: [Models trained only on $h >= 100$. Grey band: values of $h$ absent from training. The
  error of every model increases progressively as $h$ moves away from the training range.],
) <fig-extrap>

All models degrade outside the training range, and the error increases with the distance to this
range. The MLP error rises from 0.04 °C to 4.2 °C for $h < 70$ (a factor of 100), and the POD + GP
error from $3 times 10^(-5)$ to 0.065 °C (a factor of 2000), which nevertheless remains the lowest.
Within the training range, all three models are 2 to 11 times more accurate than in @tab-cube: most
of the error of every model comes from the region $h < 100$, where the parts are hot and not yet in
steady state.

== Computational cost

On a laptop CPU, one prediction takes about 2 ms for the MLP and for POD + GP, and 0.5 ms for
POD + ridge, compared with about 1 s for one FEM simulation: a speed-up of 500 to 2000. A batch of
100 predictions takes 5 to 20 ms.
