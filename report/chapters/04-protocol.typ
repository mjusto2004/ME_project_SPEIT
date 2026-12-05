#import "../common.typ": *

= Error metrics and evaluation protocol <sec-protocol>

All errors are in °C (a temperature difference, so 1 °C = 1 K).

- *MAE per simulation*: the mean absolute error over the nodes of one simulation, then averaged over
  simulations. Each simulation weighs the same, whatever its number of nodes. This is our main score.
- *95 % confidence interval*: obtained by bootstrap @efron1993bootstrap, i.e. by re-drawing the test simulations with
  replacement 2000 times. The nodes of one simulation are strongly correlated, so the simulation, not
  the node, is the independent unit. If the intervals of two models overlap, the test set cannot
  separate them.
- *NMAE*: MAE divided by the temperature range (max – min) of the true field. It expresses the
  error relative to the temperature variation of the field.
- *Baseline*: predicting the mean training temperature everywhere. It is the reference that
  every model must improve on.

Cube models are scored on *100 independent simulations* (seed 2), never used for training or model
selection. Sponge models are scored on the 15 % test split (150 sponges) and the four extra test sets
of @tab-sponge-sets.

