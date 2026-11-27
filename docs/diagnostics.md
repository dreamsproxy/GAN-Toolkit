# GAN diagnostics

Start with the synthetic shapes from the [README example](../README.md). These commands assume that the example produced `data/shapes`, `runs/demo` and `samples/demo`. If you made the shapes with version 0.1, generate them in a fresh location to get the additional calibration split. Use a fresh directory for each gallery or agreement report. Each command is also available in `gan-toolkit gui`.

To follow the same image pools across checkpoints or test response against a known edit mask, see the [field timeline and corruption guide](spatial-diagnostics.md).

## Which images are closest to my generated samples?

```bash
gan-toolkit neighbors data/shapes/train data/shapes/validation samples/demo reports/neighbors --gallery-count 12 --seed 7
```

Open `reports/neighbors/gallery.html`. Compare a generated image with its nearest training and held-out neighbors. Then look at the held-out-to-training controls. A very small distance is more informative when held-out examples seldom get that close to training images. Look for duplicates, ordinary similarities and unrepresented subgroups in the actual images before drawing conclusions about memorization.

Both real reference pools use the same number of examples. `--reference-count` sets that number, and `--block-size` sets how many distances are computed at once. The gallery shows a subset. `neighbors.csv` contains every query's matches. You can pass ID-bearing feature caches in place of image folders and use `--train-root`, `--heldout-root` and `--generated-root` to supply the original images for the thumbnails. Distinct folders can still contain duplicate copies. Check split provenance.

## Does a critic's spatial response follow an image translation?

This model has a single-channel patch output. The trainer reduces that field to a score. The explorer retains the field.

```bash
gan-toolkit train data/shapes/train runs/patch-a --model-file examples/spatial_models.py --seed 11 --epochs 2 --batch-size 8 --export-every 1
gan-toolkit fields data/shapes/validation/000.png reports/fields --critic runs/patch-a/exports/epoch-0001/critic.keras --compare-critic runs/patch-a/critic.keras --shift-x 4
```

Open `reports/fields/fields.html`. Start with the original and shifted image. Compare the raw responses across checkpoints, then inspect each field after subtracting its spatial mean. The aligned difference is measured only where translated field centers can be sampled. The alignment assumes a grid that uniformly covers the input. Border receptive fields can still see padding. `fields.npz` contains the arrays and overlap masks for further analysis. Scalar critics can be evaluated with `auc` and `agreement`.

## Do independently trained critics score the same images similarly?

Train a second critic with a different initialization, then score the same held-out and generated tensors with both critics.

```bash
gan-toolkit train data/shapes/train runs/patch-b --model-file examples/spatial_models.py --seed 29 --epochs 2 --batch-size 8
gan-toolkit agreement data/shapes/calibration reports/agreement --critic seed11 runs/patch-a/critic.keras --critic seed29 runs/patch-b/critic.keras --pool real data/shapes/validation --pool generated samples/demo --raw-margin 0.1 --normalized-margin 0.25
```

Choose meaningful margins before looking at the evaluation images. The numbers above illustrate the interface. Open `agreement.html` for the cross-critic matrix. `agreement.json` reports rank correlation, paired differences and the fraction inside each tolerance for each pool. `paired_scores.csv` lets you trace a disagreement to an image. Independent Wasserstein critics can have different score offsets. Normalization subtracts each critic's calibration median and divides by its calibration interquartile range (IQR). A constant calibration score has no usable scale. Use the raw measurements and inspect that critic separately. Keep score direction, reduction, input range and model geometry consistent.

## Do my loss terms push the generator in opposing directions?

```bash
gan-toolkit gradients runs/demo/generator.keras runs/demo/critic.keras --real data/shapes/validation --loss-file examples/gradient_objectives.py --weight channel_mean=0.1 --batch-size 8 --seed 7 --out reports/gradients.json
```

The [example loss module](../examples/gradient_objectives.py) adds a channel-mean matching term for demonstration. For a trained model, supply the auxiliary terms and weights you actually minimized. The module receives real and generated images plus the critic's raw outputs. Return a dictionary mapping each objective name to a scalar TensorFlow tensor. The built-in adversarial gradient uses the selected `--objective` and `--reducer`.

Read the weighted norms alongside the pairwise cosines. A cosine near -1 means two nonzero gradients point in opposing directions. The extent of cancellation also depends on their magnitudes. `alignment_ratio` divides the norm of the combined gradient by the sum of the component norms. A ratio near zero indicates strong cancellation on that minibatch. Repeat with other fixed batches or checkpoints before changing a weight. The measurement is taken before an optimizer transforms the update.

## What happened at the first nonfinite training update?

```bash
gan-toolkit train data/shapes/train runs/capture --model-file examples/spatial_models.py --epochs 2 --batch-size 8 --record-failures
```

On a nonfinite update, the recorder saves `runs/capture/first-failure/`. Replay the captured stage in the same environment. A healthy run produces no failure bundle.

```bash
gan-toolkit replay runs/capture/first-failure --model-file examples/spatial_models.py --out reports/replay.json
```

Recording has a per-update memory and runtime cost. The bundle contains training pixels, model state and optimizer state. Treat it like the source data and model. Reproduction of custom stochastic operations can depend on the original TensorFlow version and device.

To demonstrate a failure on demand without a private dataset, run `python -m unittest discover -s tests -p test_failures.py -v` from the repository root. The WGAN-GP test injects a NaN at the seventh minibatch, checks the recorded IDs and optimizer step, moves the original data away, and replays the same numerical failure.
