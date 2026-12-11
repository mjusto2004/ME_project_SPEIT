#import "../common.typ": *

= Error metrics and evaluation protocol <sec-protocol>

All errors are expressed in °C; since they are temperature _differences_, 1 °C = 1 K.

- *MAE per simulation.* The mean absolute error over the nodes of one simulation, averaged over
  the test simulations. Each simulation has the same weight, whatever its number of nodes. This is
  the main metric.
- *95 % confidence interval.* Obtained by bootstrap @efron1993bootstrap: the test simulations are
  resampled with replacement 2000 times. Because the nodes of one simulation are strongly
  correlated, the simulation, not the node, is the independent unit. When the intervals of two
  models overlap, the test set does not separate them.
- *NMAE.* The MAE divided by the temperature range (maximum minus minimum) of the reference field.
  It relates the error to the variation that has to be predicted.
- *Baseline.* A constant prediction equal to the mean training temperature. A useful model must
  outperform it by a wide margin.

For the cube, all models are evaluated on the *same 100 independent simulations* (seed 2), which
are used neither for training nor for model selection. For the sponges, the 150-simulation test
split of the training set and the four additional test sets of @tab-sponge-sets are used.
