#import "../common.typ": *

= Conclusion and perspectives <sec-conclusion>

== Summary of the results

The project started from a simple question: can a learned model replace the finite-element solver
for the temperature field of a part? Two problems were studied. The first is a fixed cube, where
only three physical parameters vary. The second is a set of random sponges, where the geometry and
the mesh change from one sample to the next. @tab-summary gathers the best result of each family of
models on the two problems. All models were evaluated with the protocol of @sec-protocol.

#figure(
  table(columns: 5, align: (left, left, right, left, left),
    [Problem], [Model], [MAE (°C)], [Strength], [Main limitation],
    [cube], [mean field], fmt(get("mean", 720).sim_MAE, d: 1), [–], [–],
    [cube], [MLP (cosine lr), 720 sims], fmt(get("mlp_cos", 720).sim_MAE), [no physics or mesh knowledge needed], [data-intensive, fixed mesh],
    [cube], [coordinate MLP, 360 sims], [0.093], [weights shared by all nodes], [no geometric information],
    [cube], [POD + ridge, 720 sims], fmt(get("pod_ridge", 720).sim_MAE), [5 modes, 0.5 ms per prediction], [limited by its features],
    [cube], [*POD + GP*, 720 sims], [*#fmt(get("pod_gp", 720).sim_MAE)*], [600× lower MAE than the cosine-lr MLP; fitted in seconds on a CPU], [needs ≥ 90 sims, fixed mesh],
    [sponge], [mean temperature], sm("mean", "split"), [–], [–],
    [sponge], [GNN, 4 rounds], sm("gnn", "split"), [lowest error at `res` 25 (#sm("gnn", "25") °C)], [highest error on training-like meshes],
    [sponge], [*GNN, 8 rounds*], [*#sm("gnn8", "split")*], [best on training-like meshes], [#sm("gnn8", "25") °C at `res` 25],
    [sponge], [GNO], sm("gno", "split"), [lowest error at `res` 12], [no consistent gain, cost],
  ),
  caption: [Summary. Cube: 100 independent simulations; the coordinate MLP was trained on 360
  simulations, all other cube models on 720. Sponges: 150-simulation test split.],
) <tab-summary>

The table answers the initial question in two ways. On the fixed cube, a surrogate model can replace
the solver: the error is a small fraction of a degree, and a prediction takes milliseconds instead
of a second. On the sponges, graph models can handle a mesh that changes from one sample to the
next, but their error stays at a few degrees. Five lessons follow from these results and from the
experiments of @sec-cube and @sec-sponge.

+ *A neural network can learn a three-dimensional temperature field*, but a standard MLP requires
  hundreds of simulations, and its error is dominated by the temperature level rather than by the
  spatial pattern.
+ *Exploiting the low-dimensional structure of the data was more effective than tuning the network.*
  The cube fields are described almost exactly by 3 to 5 POD modes. Predicting the mode weights with
  a Gaussian process gave an error 600 times lower than the best MLP with the same 720 simulations,
  and 190 times lower with only 90 simulations, on a CPU. For fixed-mesh problems with few
  parameters, this approach is preferable to a neural network.
+ *Variable geometry increases the relative error by more than an order of magnitude.* Fixed-size models no longer apply; graph
  models do, and reach about 4 °C (6 % of the temperature range).
+ *The choice of inputs matters for mesh transfer.* GNNs that also received the generation
  parameters $r$ and `res` failed on finer meshes. Without them, they are about as accurate there as
  the GNO, which is based on physical distances. All graph models still lose accuracy on much finer
  meshes. Evaluation outside the training conditions (finer meshes, new values of $h$) was the most
  informative experiment of the project.
+ *The quality of the reference data bounds the measurable error.* The coarse-mesh reference changes
  by up to 18 °C at hot spots under mesh refinement, and a few samples contain physically impossible
  temperatures. These effects set a lower bound on the error that can be measured for the sponge
  models; the cube results are not affected.

== Perspectives

The limitations above suggest the next steps. The sponge models are limited first by the quality of
the reference data, then by mesh transfer, and only then by the architecture. The perspectives below
are listed in that order. The last ones extend the scope of the problem.

- *Improved sponge data*: finer meshes (or a mesh-convergence study), an implicit convection term to
  remove the artefacts, and automatic rejection of samples that violate physical bounds.
- *Better mesh transfer*: volume-weighted averages in the GNO, to test whether they reduce its bias
  on fine meshes, and training on mixed resolutions.
- *Mesh-independent POD*: interpolation of the sponge fields onto a common grid, so that the POD + GP
  approach of @sec-pod can be reused.
- *More data and regularisation for the graph models* (all of them overfit the 700 training
  sponges), and physical constraints in the loss function (energy balance).
- *Time dependence*: prediction of the full history $T(bold(x), t)$ rather than the final field
  only.

These results are consistent with the state of the art. Regressing POD coefficients is a standard
non-intrusive reduced-order model, with neural networks @hesthaven2018nirom or Gaussian processes
@guo2018gpr, and it is well suited to fixed meshes with few parameters. For variable geometries,
recent models go beyond the graph networks used here: GINO @li2023gino maps the irregular mesh onto
a regular grid where a Fourier neural operator @li2021fno is applied, Transolver @wu2024transolver
replaces message passing by attention between learned groups of points, and physics-informed
networks @raissi2019pinn add the residual of the governing equation to the loss. These would be
natural next steps for the sponges. Our results show, however, that their mesh transfer must be
tested rather than assumed, and that a fair comparison first requires better reference data.
