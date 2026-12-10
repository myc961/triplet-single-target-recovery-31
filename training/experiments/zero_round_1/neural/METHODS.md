# Neural zero-budget adapters

Each fit reads only its own frozen `data/<fold>/train.npz`. No test arrays or other folds enter the process. Each method runs in a separate local process and creates predictions independently. These are direct task adapters trained from scratch and do not use downloaded single-cell or language-model weights.

## Supervision and prediction

For each non-hidden partner single perturbation in the current training fold, construct two potential double-minus-partner estimates and one triple-minus-complementary-double estimate. The query single is never included in its own features. A difference uses two training conditions from the same batch; when unavailable in that batch, use a weighted average of differences within other batches of the identical fold. Such weights are the harmonic count 1/(1/n1+1/n2). If neither condition is available together anywhere, fill with zero and flag via the zero count. Pair contrasts are ordered by effective count, with the triple contrast in the last position. Ties use the frozen atom order.

For each measured gene the 12 features are its three contrast values, three approximate standard errors derived from training group variances, three log effective counts, the training control mean and SD, and the equal-weight mean of the available contrasts. The latter is also used as an additive anchor. The supervised response is the partner single's mean training effect relative to the batch training control minus that anchor. During checkpoint selection labels are same-partner validation-cell means relative to the identical training control. The cells used in the validation mean never enter fitting. Rows are gene readouts of partner conditions, not independent biological replicates. Because the scored single is absent, the partner pseudo-queries typically have fewer usable contrasts than the scored query. All input normalization comes exclusively from partner training examples; query features are transformed by the frozen scaler. The recovered target effect is the mean of available matched differences plus a model-predicted residual. No hidden single labels enter fitting/validation, and in particular none enter the choice of model architecture, fold, or restart. Final scoring is delegated to the shared external evaluator.

This supervision uses the existing split. B and C are training examples with observed answers when A is the held-out single; no cell is reassigned by the adapter. A remains represented in the observed mixtures. At query time, the task input is A's available contrast evidence computed only from the training conditions in the fold. On this effect scale a zero model residual returns the equal-weight mean of available contrasts. A direct comparison with this precise anchor measures the learned residual's contribution.

## Architectures

| Method | Core and task-specific changes |
|---|---|
| KAN | B-spline KANLinear layers from efficient-kan (numerically efficient implementation of learnable univariate edge functions), 12→10→1, 5 intervals, cubic spline, fixed grid [-3,3]. Per-gene scalar residual target. |
| TabM | Official TabM tabular regressor with 8 ensemble members, 2 blocks of width 32, dropout 0.08. Memberwise squared-error losses during training; mean across ensemble heads at inference. |
| ModernNCA | Original TALENT implementation of learned Euclidean-distance soft nearest-neighbor regression, projection dimension 12, one 24-unit MLP block, temperature 0.65. The optional TALENT numerical-feature embedding factory is not imported because numerical embeddings are disabled. Per-gene support comes entirely from the OTHER observed training partner during fitting and validation; inference on the unobserved target can retrieve from both measured partners. Random subsets of up to 384 training support gene rows per training minibatch; full eligible support at inference. |
| Mamba-2 | The portable pure-PyTorch Mamba2 mixer and chunked SSD recurrence from mamba2-minimal, with Mamba2Simple initialization of dt_bias, A_log and D. Two thousand genes form the sequence, ordered by each gene's mean control expression across training batches, using stable tie breaking. One residual layer, model width 16, state size 8, head dimension 8, expansion 2, causal convolution width 4, SSD chunk 16. No arbitrary sequencing of the A,B,C perturbations. This rank order is a modeling choice, not a genomic/regulatory order. |

KAN, TabM and ModernNCA share their response model across genes. Mamba-2 scans all gene features jointly, preserving the training-derived order across partner and query sequences, and maps its output back to the original gene order. None of these formulations requires predicting expression for a particular individual cell.

## Optimization and output

Deterministic seed 1907 per fold (not a multi-seed study); AdamW. Initial phase uses up to 100 epochs and 14 epochs of early-stopping patience. Folds hitting 100 are continued from the selected checkpoint with a fresh AdamW optimizer and half the original learning rate. The extended schedule has up to 500 total epochs and stops after 30 epochs without a 0.5% further reduction in partner-validation residual MSE. The lowest absolute validation MSE observed across both phases selects weights. Whether each run met the convergence criterion or simply reached its cap is recorded per fold. Scores from a cap-limited run are not by themselves convergence evidence. Each `best.pt` holds the selected weights and train-derived scalers/ordering; `training_curve.csv` stores train and validation MSE at every epoch, on the unstandardized log-expression effect scale; `receipt.json` records the train input and prediction SHA-256, selected epoch and reason for stopping.

For exact reproduction, from this folder run `python -B run.py <method> --device cpu` (GPU was used here for Mamba-2 and ModernNCA), then `python -B run.py <method> --device <same-device> --extend --max-epochs 500 --patience 30`. Re-running with existing predictions/receipts skips completed phases. All caches are local to this experiment.

See the [released learning curves](../../../../learning-curves/README.md), [per-fold selection records](../../../../learning-curves/runs.csv), and [plotting script](../../../../learning-curves/plot.py) for the recorded training and validation series and checkpoint selection. The additive anchor described above corresponds to a zero predicted residual. Shared benchmark baselines are defined in the [scoring notes](../../../../results/formulas.md).

## Sources

- KAN architecture: https://arxiv.org/abs/2404.19756 ; implementation: https://github.com/Blealtan/efficient-kan
- TabM: https://github.com/yandex-research/tabm
- ModernNCA: https://github.com/LAMDA-Tabular/TALENT/blob/main/TALENT/model/models/modernNCA.py
- Mamba-2: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py ; equivalent portable SSD implementation: https://github.com/tommyip/mamba2-minimal
- Unmodified upstream files and their licenses are in `upstream/`. Mamba Python type declarations are adapted for Python 3.9 at import time. The optional ModernNCA numerical feature factory uses the no-embeddings configuration.
- Figure preparation guidance: [Kassis, Agarwal, He, Patel and Brueckner. Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents (2026)](https://doi.org/10.48550/arXiv.2609.00065).

