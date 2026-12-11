#import "../common.typ": *

= Introduction

== Problem statement

The temperature distribution inside a part determines whether a component overheats, where its hot
spots are located and how fast it cools. It is usually computed with the *finite-element method*
(FEM): the part is discretised into tetrahedra (the *mesh*) and the heat
equation is integrated in time on this mesh. FEM is accurate but costly: one simulation takes about
one second for our smallest case and several tens of seconds on a fine mesh. Design optimisation,
uncertainty quantification and interactive tools require thousands of evaluations, which makes this
cost prohibitive.

A *surrogate model* replaces the solver by a fast approximation learned from examples. The solver is run a few hundred times, the inputs and the resulting
temperature fields are stored, and a model is trained to map the inputs to the fields. Once
trained, a prediction takes about one millisecond.

This project addresses the following question:

#align(center, block(width: 88%)[
  #text(style: "italic")[Can a machine-learning model predict the full three-dimensional temperature field of a part from
  its physical parameters, and then from its geometry, with an accuracy sufficient to replace the
  solver? How many simulations does it require?]
])

== Two test cases

The study is organised around two problems of increasing difficulty:

+ *A fixed cube* (@sec-cube). The geometry and the mesh (560 nodes) are always the same. Three
  physical parameters vary: the initial temperature $T_0$, the heat flux $Phi_0$ and the convection
  coefficient $h$. The output is a vector of 560 nodal temperatures. This is a standard
  parameter-to-field regression problem.
+ *Random sponges* (@sec-sponge). A cube with 1 to 20 random spherical cavities, heated through one
  randomly chosen face. Each sample has its own mesh (271 to 2977 nodes), so the output has no fixed
  size and a node index has no fixed physical meaning. The model must take the geometry into
  account, not only the physical parameters.

== Structure of the report

@sec-product presents the software developed for the project, @sec-data the physical model and the
datasets, and @sec-protocol the error metrics. Each family of models is then described in the same
order: motivation, method, results and limitations. Framed remarks give the reasoning that led from
one model to the next; those titled _Limitations_ summarise the limitations of each approach.
