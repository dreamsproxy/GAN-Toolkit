# Checkpoint field timelines and masked-corruption probes

Both workflows run locally with a saved TensorFlow/Keras spatial critic. They use the critic's own output grid and run in inference mode. For an existing checkout and TensorFlow environment, activate that environment, update the checkout, and install the toolkit into the same Python:

```bash
git pull --ff-only
python -m pip install -e .
python -m gan_toolkit gui
```

For a fresh environment, follow the [installation guide](../README.md#install). In the desktop app, choose the working folder, select a run and use **Run selected** on **Field timeline** or **Corruption localization**. **Open in manual tools** gives access to individual checkpoint choices, paired masks and other CLI options. The CLI examples below run the same analyses.

## Try both on synthetic shapes

From the repository root, choose new paths if these already exist. This sequence trains a small patch-output critic, exports two checkpoints, and generates one fixed image folder. It requires no external dataset or feature-extractor download.

```bash
python examples/make_demo_data.py data/spatial-smoke
python -m gan_toolkit train data/spatial-smoke/train runs/spatial-smoke --model-file examples/spatial_models.py --epochs 2 --batch-size 8 --export-every 1
python -m gan_toolkit sample runs/spatial-smoke/generator.keras samples/spatial-smoke --count 12 --seed 7
python -m gan_toolkit timeline data/spatial-smoke/validation samples/spatial-smoke reports/spatial-timeline --exports runs/spatial-smoke/exports --limit 12
python -m gan_toolkit corruption data/spatial-smoke/validation reports/spatial-corruption --critic runs/spatial-smoke/critic.keras --limit 12 --seed 7
```

Open `reports/spatial-timeline/timeline.html` and `reports/spatial-corruption/corruption.html`. The HTML works offline. Each report directory also contains machine-readable results.

## Track a critic across your own checkpoints

```bash
python -m gan_toolkit timeline /data/heldout /data/fixed-generated reports/timeline --exports /models/run/checkpoints --reducer sum
```

Supply the directory **containing the numbered subdirectories**. Discovery accepts names such as `epoch-0001/critic.keras` and `00001000/c_model.keras` and sorts by numerical epoch. A TensorFlow optimizer/state checkpoint alone does not contain a portable Keras model. For arbitrary layouts, pass the critics in the order you want them displayed:

```bash
python -m gan_toolkit timeline /data/heldout /data/fixed-generated reports/timeline-manual --critic early /models/early.keras --critic late /models/late.keras --reducer sum
```

Choose the spatial reduction and input range used during training. The example above uses a sum. The default is a mean. For a critic that exposes multiple outputs, use `--field-output` with a mapping key, Keras output name, or positional index for a list or tuple. Use `--definitions layers.py` to load trusted custom layers. Both workflows accept `--image-size HEIGHT WIDTH` for dynamic image inputs. The selected output must be a spatial grid with one score per cell.

The timeline tracks **fixed images**, including fixed generated pixels. Generating the fake folder once isolates changes in critic behavior. Supply distinct, representative real and fake pools. Each checkpoint uses the same selected IDs, pixel geometry and field grid. The first critic establishes the effective batch size. A partial final batch repeats its last image to preserve the same batch companions at each checkpoint. Only original examples enter the results. With a dynamic first critic and a fixed-batch later critic, set `--batch-size` to the required batch size. The per-image CSV contains the image ID, input hash and individual metrics. The checkpoint CSV and JSON report retain cohort summaries and counts of defined values.

Read the real and generated mean scores together. The **gap** is real minus generated. The **midpoint** is their average. If both curves rise by a similar amount, the midpoint moves and the gap stays roughly steady. The other plots track the fraction of energy in the field's spatial mean, entropy of the absolute mean-centered field, total variation and interior Laplacian energy. Use the counts when a field is constant or too small to define a statistic.

## Test where the critic responds

```bash
python -m gan_toolkit corruption /data/heldout reports/patch-probe --critic /models/critic.keras --seed 7
```

The built-in probe deterministically inverts the colors in a local rectangular patch and retains its mask. For your own registered pairs, pass corresponding directories:

```bash
python -m gan_toolkit corruption /data/clean reports/paired-probe --critic /models/critic.keras --corrupted-dir /data/altered --mask-dir /data/masks
```

Keep each image in the same relative location under each root. Use a lossless binary mask with black background and white marking the intended edit. Start with aligned clean and altered images at the same native size. Keep unedited pixels identical when possible. Compression or geometric changes can affect pixels outside your intended edit.

The probe takes the absolute change between clean and corrupted field values. It projects the mask onto the critic's grid using fractional cell coverage, then compares the average change inside and outside. Shifted-mask controls measure how much contrast other placements of the same mask would get on the same response map. These placements wrap at the grid edges and can overlap the original mask. The difference from the control is a localization diagnostic. Broad receptive fields can legitimately respond beyond an edit, and a high response can reflect an artificial patch edge.

The CSV contains every evaluated pair, including counts of changed pixels outside the supplied mask before and after resizing. Empty masks, full masks, unchanged pairs and masks with uniform coverage across the field grid carry an explicit status when contrast is undefined. The illustrated examples include the paired inputs, mask, field response and overlay. Use `--preview-count` to adjust the illustrated subset and `--save-pairs` when you want the full input and response arrays for every pair. Choose a fresh output directory for each run.
