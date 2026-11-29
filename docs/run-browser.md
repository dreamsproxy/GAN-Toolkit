# Browse and analyze local GAN runs

In an existing checkout on your TensorFlow workstation, activate the environment you use for inference and run the following commands. Replace the example directory with the parent of your runs or the path to a single run.

```bash
git pull --ff-only
python -m pip install -e .
python -m gan_toolkit gui --workspace "/path/to/experiments"
```

`--cwd` is an alias for `--workspace`. Launching without either option uses your last working folder, or the shell's current directory on first use. You can type a new path into **Working folder** and press Enter, or click **Choose folder...**.

## Find a run and see what's already there

Select a folder in the run list. **Files** shows associated model files, checkpoints, training history, manifests, feature caches and reports. Search by filename, path or kind. Open an HTML gallery, preview a JSON or CSV, or inspect a model's location. **Workspace files** also lists recognized artifacts whose owning run could not be determined.

The browser recognizes toolkit runs with `run.json`, final `generator.keras` or `critic.keras` files, and `exports/epoch-*/` folders. Older exports such as `00001000/g_model.keras` and `00001000/c_model.keras` are grouped by epoch under their run. A partial export can still be inspected. If training is running in another terminal, click **Refresh** to pick up new exports.

## Set the inputs once

Open **Inputs** for the selected run. Check the detected training, held-out and generated pools. A training path recorded by the toolkit and sampling manifests that point back to a generator help associate data with a run. When several datasets could fit, choose the folder you used. Paths entered relative to the working folder are supported. **Apply to this run** remembers your choices across restarts.

- If you already have a fixed generated pool, select it. The browser can fill this field when a sampling manifest points to the selected generator. Older checkpoint samples are available to select explicitly. Leave the field empty to let the queue generate samples when needed.
- Set the sample count and seed for the comparison you want. A small count makes a quick pipeline check. For comparable experiment results, keep the selected populations, count and seed consistent.
- For older spatial critics, set the score reduction used in training. Choose `sum` for a critic that sums its field. For a custom or multi-output critic, specify the spatial output or confirm that the critic produces a field. Supply a trusted Python definitions file if the model needs custom Keras objects.

## Run an analysis or fill the gaps

| Status | What you can do |
| --- | --- |
| Ready | Select **Run selected** for this analysis and its prerequisites, or **Run all missing** for all eligible analyses in the selected run. |
| Complete | Select **Open result** to inspect the toolkit-managed output that matches the current inputs and settings. |
| Prior report | Open an existing report associated with this run. **Run all missing** leaves it alone. **Run selected** computes a fresh report with the current settings when the required inputs are available. |
| Needs input | Select the row to see the missing input or incompatible model requirement. Use **Edit inputs...** or **Open in manual tools** for command-specific options. |
| Provided | The selected generated image folder supplies the samples. |

For example, select **Distribution metrics** and click **Run selected**. The queue prepares the held-out and generated feature caches, sampling the generator first if needed, then evaluates FID, KID and PRDC. **Field timeline** uses the same real and generated pools across ordered critic checkpoints. **Corruption localization** can run with clean held-out images and a single spatial critic.

The queue runs sequentially and shows its log. You can cancel it, then resume by clicking **Run all missing** again. Completed outputs with matching receipts are reused. A failed step blocks its dependents while independent analyses can finish. The first Inception feature extraction may download the Keras ImageNet weights.

Browser-generated outputs live under `<run>/analysis/<analysis>/<signature>/`. Each successful attempt has a receipt alongside its output. Changes to inputs or settings produce a fresh result, and incomplete or edited outputs remain available for inspection. Use **Manual tools** for training, multi-run critic agreement, failure replay or a custom evaluation protocol.
