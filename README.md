# EPLB validation curves for ISSUE1129

100 paired updates on TP1/CP4/EP8, source commit `454bc66ad796f66a8121817e953f7563b30b43a9`, after common complete step1 checkpoint.
Plots contain unsmoothed loss, global grad norm before clip, and signed EPLB minus ordinary EP differences. Migration occurs after steps20/70. Red rings retain old pointwise-bound exceedances; the user subsequently accepted zero-axis oscillation and an occasional isolated TP2/CP2/SP outlier.
TP2/CP2/SP chart covers ten paired updates only. A later small refactor is verified separately and is not represented as a new100-step run.
This branch hosts charts and scalar data only; it does not change the feature PR or model YAML.
