#import "../common.typ": *

= Software: a surrogate-modelling toolkit <sec-product>

Comparing models requires that they are trained and evaluated under identical, reproducible
conditions. In the first weeks of the project, each experiment was a separate script with its own
data loading, data split and error formula, and the results could not be compared. The code was
therefore reorganised into a Python package, `me_project_speit`, with a single command-line
interface, `me-project-speit` (@fig-pipeline).

#figure(
  {
    set text(8.5pt)
    let box_(t, s) = rect(inset: 6pt, width: 100%, stroke: 0.5pt)[
      #align(center)[#text(weight: "bold")[#t] \ #s]]
    let arr = align(center + horizon, text(14pt)[#sym.arrow.r])
    grid(columns: (1fr, 0.25fr, 1fr, 0.25fr, 1fr, 0.25fr, 1fr), align: horizon,
      box_("generate", [EasyFEA simulations, \ in parallel, seeded]), arr,
      box_("dataset", [CSV + JSON spec \ (inputs, mesh, kind)]), arr,
      box_("train", [compatibility check, \ split, scaling, \ early stopping]), arr,
      box_("infer / plot", [errors per simulation, \ 3D viewer]),
    )
  },
  caption: [Processing pipeline. Each arrow corresponds to one command of `me-project-speit`.],
) <fig-pipeline>

The main design decisions, and the problem each one addresses, are the following.

- *Self-describing datasets.* Every `name.csv` file is accompanied by a `name.json` file (the
  _spec_) that lists the input names and ranges, the number of outputs, the mesh identifier and the
  dataset _kind_ (`field`, `pointwise` or `graph`, see @sec-data). An incompatible pairing of
  dataset and model, for example a 560-output MLP applied to a sponge dataset, is rejected before
  training, with a message listing the compatible models.
- *Model registry.* Models are registered by name (`mlp`, `coord_mlp`, `pod`, `gnn`, `gno`) and
  instantiated from the spec, so that the same code adapts to any number of inputs or nodes. A new
  model is added as a single file; tutorials are provided in `docs/`.
- *Reproducibility.* Each simulation receives a random seed derived from the dataset seed, so a
  dataset does not depend on the number of parallel workers. Checkpoints store the model weights,
  the constructor arguments, the normalisation statistics and the exact data split.
- *Split by simulation.* Data is split into 70 / 15 / 15 % (training / validation / held out) by
  simulation, never by row. With one row per node, a split by row would place nodes of the same
  simulation in both the training and the test sets, and the test error would be strongly
  underestimated.
- *Evaluation* (`infer`). Errors are computed per simulation and reported with confidence
  intervals; an independent test set is generated with a different seed, and a warning is issued
  when test parameters lie outside the training ranges.
- *Visual inspection.* A 3D viewer based on PyVista displays the reference,
  predicted and error fields side by side, with a cutting plane to inspect the interior of the part.

The package is covered by 95 automated tests (`pytest`) that run without the FEM solver.
Simulations use the open-source FEM library EasyFEA @easyfea and the mesh generator gmsh
@geuzaine2009gmsh; the models are implemented with PyTorch
@paszke2019pytorch and scikit-learn @pedregosa2011sklearn.
