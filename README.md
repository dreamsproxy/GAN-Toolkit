# GAN Toolkit

Train an image GAN from your own TensorFlow model definitions, then evaluate the saved generator and critic on held-out images. You can also run the metrics independently on NumPy features or saved critic scores.

| Command | Input | Output |
| --- | --- | --- |
| `train` | Image folder + built-in template, Python model file or saved Keras pair | Models, resumable training state and per-epoch loss and score history |
| `sample` | Saved generator + count and seed | Ordered PNGs and a manifest with model and latent hashes |
| `features` | Image folder | Reusable InceptionV3 feature cache with ordered relative image paths |
| `evaluate` | Real and generated images, compatible caches or two feature matrices | FID, KID and precision/recall/density/coverage |
| `compare` | Exported epoch directory + one real reference | Checkpoint-by-checkpoint metrics in CSV and JSON, plus optional fixed-critic AUC |
| `auc` | Two score files, or a frozen critic + two image folders | Tie-aware ROC AUC, ROC curve, score distributions and optional confidence interval |
| `neighbors` | Training, held-out and generated image folders or feature caches | Nearest-neighbor gallery, all matched IDs and distances, held-out control |
| `agreement` | Frozen critics, separate real calibration images and named image pools | Per-image scores and pairwise agreement in raw units and calibration IQR units |
| `fields` | One image and one or two spatial critics | Shared-scale heatmaps, translated fields, aligned differences and overlap masks |
| `timeline` | Fixed real and generated image folders plus ordered spatial critics | Checkpoint plots of score levels, their gap and midpoint, and spatial field statistics |
| `corruption` | A frozen spatial critic and clean images, with optional paired corruptions and masks | A localization report comparing field changes inside and outside each mask against shifted-mask controls |
| `gradients` | A generator, critic and optional Python loss definitions | Per-loss weighted gradient norms, pairwise cosines and combined gradient norm |
| `replay` | First nonfinite update saved by `train --record-failures` | Replay verdict and numerical diagnostics |
| `gui` | A working folder containing one or more runs | Searchable run inventory, report previews and a queue for missing analyses |

## Install

From a terminal with Python 3.10+ and a compatible TensorFlow wheel:

```bash
git clone https://github.com/dreamsproxy/GAN-Toolkit.git
cd GAN-Toolkit
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[tensorflow]'
gan-toolkit --help
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For metrics on arrays and score files, `python -m pip install -e .` is enough. `python -m gan_toolkit` accepts the same commands as `gan-toolkit`.

## Open the desktop workspace

```bash
gan-toolkit gui --workspace "/path/to/experiments"
```

Select a run to see its checkpoints, manifests, reports and available analyses. **Open result** displays an existing report. **Run all missing** queues the available work for that run and handles prerequisites such as sampling and feature extraction. To run just one diagnostic, select it and click **Run selected**. If a dataset or model head needs clarification, set it once under **Inputs**.

![The run browser showing two experiments and the selected run's completed metrics, prior AUC report and remaining analyses](docs/desktop-run-browser.png)

On the next launch, `gan-toolkit gui` reopens your last working folder. Use **Choose folder...** to switch projects, **Refresh** after another process writes new checkpoints, or **Manual tools** for individual CLI workflows. The desktop uses Tk and the current Python environment. `python -m tkinter` checks desktop availability. See the [run browser guide](docs/run-browser.md) for legacy model layouts, input selection and how the queue reuses results.

For a live walkthrough, try the [spatial critic and nearest-neighbor galleries](docs/diagnostics.md). Both examples use synthetic shapes that you can generate locally.

For a local TensorFlow workstation, the [checkpoint timeline and masked-corruption walkthrough](docs/spatial-diagnostics.md) covers both the synthetic smoke test and commands for your own models.

## Run a complete example

The example generates its own small train, validation and calibration folders of colored shapes. The run demonstrates the interfaces; its scores have no benchmark significance. Use new output paths for a fresh run. The first image-feature evaluation downloads the public Keras ImageNet weights (about 88 MB).

```bash
python examples/make_demo_data.py data/shapes
gan-toolkit train data/shapes/train runs/demo --model-file examples/experimental_model.py --epochs 2 --batch-size 8 --export-every 1
gan-toolkit sample runs/demo/generator.keras samples/demo --count 32 --seed 7
gan-toolkit features data/shapes/validation cache/shapes-real.npz
gan-toolkit evaluate cache/shapes-real.npz samples/demo --k 3 --out reports/demo-metrics.json
gan-toolkit auc data/shapes/validation samples/demo --model runs/demo/critic.keras --bootstrap 500 --out reports/demo-critic.json
```

The trainer writes `generator.keras`, `critic.keras`, `run.json`, `history.json` and a TensorFlow checkpoint directory. `--export-every 1` also keeps portable model pairs in `exports/epoch-0001/`, `exports/epoch-0002/`, etc. Omit the option to save disk space. To extend the example to four total epochs and restore optimizer state and the training noise generator:

```bash
gan-toolkit train data/shapes/train runs/demo --model-file examples/experimental_model.py --epochs 4 --batch-size 8 --export-every 1 --resume
```

## Use your own models

Edit [experimental_model.py](examples/experimental_model.py). It defines `generator()` and `critic()` with **no arguments**. Change `IMG_SHAPE`, `LD` and the calls to `g_block` and `c_block` in that file. The trainer imports the file, builds both models and checks their shapes. Use trusted local Python files.

- **Generator** takes a batch of standard-normal latent vectors and returns floating-point, channels-last images in `[-1, 1]`, normally with a `tanh` output.
- **Critic/discriminator** takes images of the same shape and returns raw scores, with higher values for real images. For spatial outputs, choose `--score-reduction mean` or `sum` and use the same `--reducer` during AUC evaluation. The default is mean. For WGAN-GP, use a critic whose output for one sample is independent of its batch neighbors.
- **Saved models** can initialize a fresh training run with `--generator-path G.keras --critic-path D.keras`. Reuse the original run directory with `--resume` to continue optimizer state. The demos use standard Keras layers that deserialize directly. For custom Keras layers, pass `--definitions experimental_model.py` when sampling, comparing, scoring, or initializing from saved files. The file can register its classes with `@keras.utils.register_keras_serializable` or expose a `CUSTOM_OBJECTS` mapping.
- **Other templates** include a convolutional GAN (`--template dcgan`, square power-of-two sizes 8–256), a small dense GAN (`--template mlp`), and [parameterized Python factories](examples/custom_models.py). The trainer supports non-saturating logistic loss and WGAN-GP. A custom architecture can set non-square image dimensions in its external file.

```bash
gan-toolkit train data/shapes/train runs/wasserstein --template dcgan --image-size 32 --latent-dim 64 --objective wgan-gp --critic-steps 3 --gp-weight 10 --epochs 2
```

## Compare checkpoints after training

Compare every exported generator to one real reference. This command reuses the Inception encoder and real features, verifies that each checkpoint receives the same ordered latent draws, and writes a CSV plus per-checkpoint JSON reports. The optional critic is held fixed across the whole comparison. Choose a new output directory for each comparison.

```bash
gan-toolkit compare data/shapes/validation runs/demo/exports reports/epochs --count 32 --seed 7 --k 3 --critic runs/demo/critic.keras
```

Use a single frozen critic across generators when comparing AUC on the same scale. Scoring each model with its own critic measures how well that particular pair separates real and generated inputs.

### What the metrics measure

| Measure | Interpretation under one fixed evaluation protocol |
| --- | --- |
| FID | Gaussian distance between real and generated features. Lower is closer. Sample count affects the estimate. |
| KID | Unbiased cubic-kernel MMD². Lower is closer. An estimate can be negative. The report gives raw mean, subset SD, actual subset size and subset count. |
| PRDC precision and recall | Fractions of generated features inside real neighborhoods and real features inside generated neighborhoods, respectively. |
| PRDC density and coverage | Average number of real neighborhoods containing each fake, normalized by `k`, and fraction of real neighborhoods containing any fake. Density can exceed 1. |
| Critic ROC AUC | Probability that a random real image outranks a random fake image, with ties receiving half credit. An AUC of 0.5 can also arise from a constant critic. AUC is a ranking statistic. |

Image evaluation uses the average-pooled 2,048-dimensional Keras ImageNet InceptionV3 embedding. Images are EXIF-oriented, converted to RGB, resized to 299x299 using TensorFlow bilinear resize without antialiasing, and scaled to the model's input range. This differs from common FID-specific weights and resizing conventions. Compare numbers only with matching feature protocols, sample populations and counts.

KID samples without replacement within each subset. PRDC uses strict neighborhood membership and excludes each point from its own neighbors. Both input sets need more than `k` samples. PRDC tiles the distance calculations to bound memory, while runtime is quadratic in sample count. Use `--limit` and `--seed` for reproducible sampling from large directories. Limits apply to directory inputs only. Preselect rows explicitly when using saved feature matrices.

### Bring existing features or scores

```bash
gan-toolkit evaluate real.npy fake.npy --metrics fid kid prdc --k 5 --kid-subsets 50 --out metrics.json
gan-toolkit auc real_scores.csv fake_scores.csv --bootstrap 1000 --seed 7 --out critic.json
```

Feature matrices have shape `(images, features)`. Both raw matrices must use the same encoder and preprocessing. For toolkit caches the protocol identifiers are checked. AUC accepts a numeric column in `.npy`, `.txt` or `.csv`, including a named `score` column in a wider CSV. Use held-out scores, pooled across batches. Use `--lower-is-real` for reversed polarity. `--probabilities` is for outputs that already represent probabilities and adds probability summaries and Brier score. A raw Wasserstein score or logit has no intrinsic probability interpretation. For images, match the critic's trained input range with `--value-range`.

The optional percentile bootstrap interval resamples images independently within each class. Groups of correlated frames or repeated subjects require group-aware resampling for uncertainty estimates. KID subset spread and AUC confidence intervals quantify different things.

## Diagnose a trained model

The [diagnostics walkthrough](docs/diagnostics.md) includes runnable examples for inspecting individual neighbors, comparing independent critics, viewing spatial responses, checking loss-gradient cancellation and replaying a captured failure.

## Make the next experiment count

The [tuning and datapoint decision guide](docs/decision-protocols.md) covers split leakage, artifact handling, the choice of datapoints to collect, loss and score diagnostics, single-change experiments, seed pairing, failed runs and checkpoint selection. It includes a worked example for investigating declining coverage.

Run the offline regression suite with `python -m unittest discover -s tests -v`. TensorFlow integration tests use small local models and synthetic images. The pure numerical tests also run in a base installation.

## Methods and license

[FID](https://arxiv.org/abs/1706.08500) · [KID](https://arxiv.org/abs/1801.01401) · [Precision and recall](https://arxiv.org/abs/1904.06991) · [Density and coverage](https://proceedings.mlr.press/v119/naeem20a.html) · [WGAN-GP](https://arxiv.org/abs/1704.00028) · [Keras InceptionV3](https://keras.io/api/applications/inceptionv3/)

The toolkit generalizes image evaluation, seeded checkpoint sampling and critic diagnostics developed during Attractor-Field GAN research. Source is licensed under the repository's [GNU Affero General Public License v3](LICENSE).
