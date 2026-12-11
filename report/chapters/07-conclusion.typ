#import "../common.typ": *

= Conclusion and perspectives <sec-conclusion>

== Summary of the results

#figure(
  table(columns: 5, align: (left, left, right, left, left),
    [Problem], [Model], [MAE (°C)], [Strength], [Main limitation],
    [cube], [mean field], fmt(get("mean", 720).sim_MAE, d: 1), [–], [–],
    [cube], [MLP (cosine lr), 720 sims], fmt(get("mlp_cos", 720).sim_MAE), [simple, generic], [data-intensive, fixed mesh],
    [cube], [coordinate MLP, 360 sims], [0.093], [weights shared by all nodes], [no geometric information],
    [cube], [POD + ridge, 720 sims], fmt(get("pod_ridge", 720).sim_MAE), [small, fast], [limited by its features],
    [cube], [*POD + GP*, 720 sims], [*#fmt(get("pod_gp", 720).sim_MAE)*], [600× more accurate, CPU, seconds], [needs ≥ 90 sims, fixed mesh],
    [sponge], [mean temperature], sm("mean", "split"), [–], [–],
    [sponge], [GNN, 4 rounds], sm("gnn", "split"), [lowest error at `res` 25 (#sm("gnn", "25") °C)], [highest error on training-like meshes],
    [sponge], [*GNN, 8 rounds*], [*#sm("gnn8", "split")*], [best on training-like meshes], [#sm("gnn8", "25") °C at `res` 25],
    [sponge], [GNO], sm("gno", "split"), [lowest error at `res` 12], [no consistent gain, cost],
  ),
  caption: [Summary. Cube: 100 independent simulations; sponges: 150-simulation test split.],
) <tab-summary>

The main findings of the project are the following.

+ *A neural network can learn a three-dimensional temperature field*, but a standard MLP requires
  hundreds of simulations, and its error is dominated by the temperature level rather than by the
  spatial pattern.
+ *Exploiting the structure of the data was more effective than tuning the network.* The cube fields
  lie in a 3- to 5-dimensional subspace (POD). Using this property, Gaussian process regression
  outperformed every neural network by three orders of magnitude, on a CPU and with 90
  simulations. When the problem permits it, this is the recommended method.
+ *Variable geometry changes the problem fundamentally.* Fixed-size models no longer apply; graph
  models do, and reach about 4 °C (6 % of the temperature range).
+ *The choice of inputs matters for mesh transfer.* GNNs that also received the generation
  parameters $r$ and `res` failed on finer meshes. Without them, they are about as accurate there as
  the GNO, which is based on physical distances. All graph models still lose accuracy on much finer
  meshes. Evaluation outside the training conditions (finer meshes, new values of $h$) was the most
  informative experiment of the project.
+ *The data must be verified.* The coarse-mesh reference changes by up to 18 °C at hot spots under
  mesh refinement, and a few samples contain physically impossible temperatures. These effects set
  a lower bound on all the errors reported above.

== Perspectives

- *Improved sponge data*: finer meshes (or a mesh-convergence study), an implicit convection term to
  remove the artefacts, and automatic rejection of samples that violate physical bounds.
- *Better mesh transfer*: volume-weighted averages in the GNO, to test whether they reduce its bias
  on fine meshes, and training on mixed resolutions.
- *Mesh-independent POD*: interpolation of the sponge fields onto a common grid, so that the POD + GP
  approach, which was highly effective on the cube, can be reused.
- *More data and regularisation for the graph models* (all of them overfit the 700 training
  sponges), and physical constraints in the loss function (energy balance).
- *Time dependence*: prediction of the full history $T(bold(x), t)$ rather than the final field
  only.
