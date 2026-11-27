# GAN tuning and evaluation decisions

Start with one decision, such as whether to change the generator learning rate. Write down the observation that would justify the change, a plausible competing explanation, and the measurement that could distinguish them. A loss curve alone rarely answers all three questions.

## Choose which data to use

1. Define the population the model should generate. Decide how to handle corrupt files, duplicates, background-only frames and rare but valid examples before inspecting candidate results. Record the disposition and reason for each excluded item. Retain a count by reason and group.
2. Split by the unit that could leak across sets. If several frames show the same subject or scene, keep that entire group in one split. Reserve training images for fitting, a validation split for choosing settings and checkpoints, and an untouched test split for the final comparison. A small training set may justify an exploratory training-reference score. Label it explicitly.
3. Save an ordered manifest with a stable ID, source group, split and file digest. Inspect a seeded contact sheet and a small stratified sample from each split. Check color channels, ranges, orientation, resize/crop choices, images per group and duplicated content. Decide whether a rare group needs better representation based on the target population.
4. Treat a preprocessing or split change as a new dataset version. Rebuild affected feature caches and evaluate both the baseline and candidate on the new reference. Fix the encoder, weights, feature layer, resizing, real/fake counts, sampling method, PRDC neighborhood size and KID subset settings within a comparison.

## Decide which observations to collect

| Question | Minimum evidence to collect | Decision it supports |
| --- | --- | --- |
| Do samples improve while retaining diversity? | A fixed ordered latent grid, a fresh random draw, validation FID/KID and PRDC from the same checkpoint | Use the fixed grid for paired visual changes and the fresh draw to check whether the apparent change transfers. Examine precision and coverage separately. |
| Can the critic distinguish the two populations? | Real and fake score distributions for one frozen critic, one score per image, the score direction, the spatial reduction and ROC AUC | AUC measures ranking under the specified critic. An AUC near 0.5 can arise from a weak or constant critic as well as from similar distributions. Inspect the distributions and a known-different control. |
| Does the apparent gain generalize? | Metrics against both training and validation real references, with matched sample counts, plus generated-to-training nearest neighbors | A training-only gain suggests testing for split mismatch or memorization. Inspect repeated neighbors and coverage of underrepresented groups. |
| Does the model remain stable? | Separate adversarial and regularization terms, real/fake score summaries, update counts, checkpoint grids and the first non-finite step if one occurs | Locate the first divergence, inspect the affected component, and retain the last finite checkpoint and the failure record. |

For AUC, split scores by **image** before aggregating across examples. An image with a larger output map must still contribute one score. Standardize the reducer and score polarity. Raw critic scores have no probability interpretation. To compare two generators with AUC, fix the evaluator and real reference, or score both generators with each critic and report the complete comparison. Each generator evaluated by its own evolving critic answers a different question.

Finite-sample FID depends on sample count and can be biased even when counts match. PRDC estimates depend on feature geometry and neighborhood size. Density can exceed one. An unbiased KID estimate can fall below zero for a particular sample. Keep the signed value and record the kernel/subset settings. Variation across KID subsets describes sampling within a run. Repeat training seeds to estimate variation between runs. [FID sample bias](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chong_Effectively_Unbiased_FID_and_Inception_Score_and_Where_to_Find_CVPR_2020_paper.pdf) · [Kernel Inception Distance](https://arxiv.org/abs/1801.01401) · [Density and coverage](https://proceedings.mlr.press/v119/naeem20a.html)

## Choose the next training experiment

Measure a baseline first. Pick a single intervention and identify the quantity expected to move. The checks below are experiments to try, with the direction of any benefit determined by the result.

| Observation | Discriminating check | One candidate intervention |
| --- | --- | --- |
| Scores or gradients become non-finite | Replay the saved configuration on a small batch. Inspect input ranges, objective sign, output activation, precision and each loss component in order. | If the first bad value follows a large update, reduce the offending optimizer's learning rate and repeat from the same usable starting point. If it is already non-finite before the update, repair that computation first. |
| Sharp images repeat across latents while recall or coverage falls | Generate fresh latents and compare nearest neighbors against training images. Inspect subgroup frequency and confirm that sampling actually changes the latent input. | If the latent path works and coverage falls as the generator takes large updates, trial a lower generator learning rate. If a subgroup is absent from training, repair sampling instead. |
| Real/fake AUC remains high and generator quality stalls | Confirm matched transforms and image range for both classes. Compare discriminator scores on training real images versus held-out real images. | When the discriminator separates training real images much better, test a domain-valid augmentation applied symmetrically to both classes during adversarial training. [Limited-data GAN training](https://research.nvidia.com/publication/2020-12_training-generative-adversarial-networks-limited-data) |
| AUC is near chance while samples are visibly poor | Confirm score polarity, per-image aggregation and variation in both score populations. Check that discriminator gradients and weights actually change. | If the discriminator learns but consistently lags, trial more discriminator updates per generator update. Record the extra compute. |
| Changing resolution, width or batch size appears to help | Compare at matched examples seen, generator updates or wall time, and state which budget answers the question. Verify the dataset order, effective batch size and normalization behavior. | Run one architectural or batch-size change while holding the rest fixed where possible. Report any unavoidable change in compute or optimizer steps. |

For a minimized Wasserstein critic with higher scores for real inputs, the adversarial term is `mean(fake) - mean(real)`. Log the real and fake means separately. A more negative term indicates a larger observed gap for that critic. A changing gap alone cannot establish a generator improvement. Use the loss convention specified by the actual model when applying this check.

## Choose an architecture change

Use the same image split, fixed latents, objective and evaluation schedule for each pair. Record parameter count, peak device memory and time per training step so the cost of an architectural change is visible.

| Observation | Controlled test | Evidence for keeping the change |
| --- | --- | --- |
| Flat regions show a periodic checkerboard | Verify the pattern in the generated pixels before display resizing. Replace one strided transposed convolution with resize followed by convolution at the same scale and output width. | The grid-frequency peak and visible pattern shrink on fixed and fresh samples while fine details and held-out precision are retained. |
| Textures look plausible but parts are misplaced | Use a fixed set of intact real images and locally shuffled copies as a diagnostic. Compare the current critic with a version whose last block sees a larger spatial context. Keep the score reduction fixed. | The revised critic distinguishes disrupted layouts, and its paired generator improves whole-image structure on separate examples. Check that seams in the diagnostic images do not explain the response. |
| Small-batch training is sensitive to batch composition | Pass the same input with different batch companions through a frozen copy of the model in training mode. Compare the original normalization with a per-example alternative in the affected block, holding batch size fixed. | Companion dependence decreases and held-out generator metrics improve across runs. Also check ordinary inference with training mode off. |
| Distinct latent vectors produce nearly identical images | Trace activations for two fixed latents to find where they become indistinguishable. As a wiring check, try fitting a tiny set of fixed latent-to-image pairs with a reconstruction loss. Once the path works, widen only the suspected bottleneck in the adversarial run. | Widening restores meaningful differences for fresh latents and improves coverage at acceptable precision. Success on the tiny fit establishes only that the generator can represent those pairs. |
| A wider or higher-resolution model exceeds the device budget | Profile per-block activation sizes and step time. Narrow the most expensive high-resolution block in one trial, holding resolution, batch size and update ratio fixed. | Record the memory saved and examples processed per second. Keep the smaller block if it meets the budget and its validation quality stays within the predeclared tolerance. |

## Select checkpoints and record the decision

1. Set a checkpoint selection rule before training. For example, select the lowest validation FID on a fixed evaluation schedule, break exact ties at the earlier step and report the final scheduled checkpoint separately. Take all metrics and sample grids for the selected result from that same checkpoint.
2. Pair candidate and baseline by training seed when practical. Keep split, sample IDs, evaluation pipeline, selection rule and budget aligned. Report per-seed differences, the number of completed and failed runs, and the spread across independent runs. Nearby checkpoints from one training run are correlated observations.
3. Write down what would count as a meaningful improvement for this use case, including a tolerable tradeoff in the secondary metric and runtime. If the result changes sign across seeds or is comparable to evaluation noise, repeat the paired comparison before adopting it. If evidence still conflicts, keep the baseline and leave the result inconclusive. Use the test split after selecting the configuration.

### Example decision record

This example describes a proposed experiment. The record can be kept alongside run logs.

| Field | Example entry |
| --- | --- |
| Decision | Should the next run use a smaller generator learning rate? |
| Observation | Late samples from distinct latents look similar and validation coverage has fallen since the selected checkpoint. |
| Alternative explanation | The evaluation subset changed, or a sampling bug reused the same latents. |
| First check | Verify the validation manifest and latent IDs. Repeat PRDC on two independent fake draws from the frozen checkpoint. |
| Controlled change | Halve the generator learning rate. Retain discriminator settings, update ratio and the original evaluation schedule. |
| Selection and comparison | Record matched seeds, dataset and code versions, images seen, selected and final checkpoint IDs, sample counts, metric settings and wall time. |
| Decision rule | Adopt only if the predeclared coverage gain persists across seeds within the agreed precision and runtime budgets. Record the outcome as adopted, rejected or inconclusive. |

For executable examples of the gradient, score-agreement, nearest-neighbor, spatial-response and failure-replay checks, see the [diagnostics walkthrough](diagnostics.md).
