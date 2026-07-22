# CNN Sample Visualizer (Template)

An interactive Jupyter notebook for stepping through samples of a trained
binary CNN classifier with live saliency overlays (vanilla gradients, guided
backprop, Grad-CAM). Built for gridded/raster inputs (satellite imagery,
medical imaging, or any multi-band `(H, W, C)` array), and driven entirely
by a `.env` file so it can be reused on a new dataset without touching code.

This is a **template repo**: it assumes you already have (1) a trained
`SpatialCNN` checkpoint and (2) prepped `X`/`y`/metadata arrays for a test
split. It does not train models: it's a visualization/inspection tool for
models you've already trained elsewhere.

## What it looks like

- **Loader Panel**: pick a window/model tag, saliency method, display
  channel, and a sample filter (all / positives only / TP / FP / FN / TN)
- **Navigation Panel**: Prev / Next buttons and a jump slider to step
  through the filtered sample list
- **Image Panel**: composite view (e.g. RGB) alongside a grayscale channel
  with the saliency heatmap overlaid
- **Metadata Strip**: true label, predicted probability, outcome, coverage,
  and any metadata columns for the current sample
- **Export cell**: batch-save the current filter/method/channel selection
  as PNGs to disk

## Setup

1. Clone this repo and `cd` into it.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Copy the env template and fill in your own paths/config:
   ```
   cp .env.example .env
   ```
   At minimum, set `DATA_DIR`, `MODEL_DIR`, `OUTPUT_DIR`, `WINDOWS`, and
   `CHANNEL_NAMES` to match your project. See the comments in
   `.env.example` for what each variable controls.
4. Make sure your checkpoint naming matches what `load_checkpoint()`
   expects (`{tag}_best.pt`, `{tag}.pt`, `model_{tag}.pt`, or
   `{tag}_checkpoint.pt` in `MODEL_DIR`, where `{tag}` is one of your
   `WINDOWS` values).
5. Launch Jupyter (locally, or via your HPC cluster's OnDemand/JupyterHub)
   and open `notebooks/5_cnn_visualizer.ipynb`.

## Adapting this to your own CNN

- **Model architecture**: `src/saliency_utils.py`'s `SpatialCNN` takes
  `in_channels`, `base_channels`, and `num_stages` as constructor args. If
  your model architecture differs meaningfully (e.g. it's not a plain
  stride-2 stack), swap in your own model class but keep the same
  `forward(x, return_features=False)` signature so `SaliencyEngine` keeps
  working.
- **Channels**: set `CHANNEL_NAMES` and `COMPOSITE_CHANNELS` in `.env` to
  match your data's band order and however you want the composite panel
  rendered.
- **File naming**: if your arrays/metadata don't follow an
  `X_{window}d.npy` style pattern, adjust `X_PATTERN` / `Y_PATTERN` /
  `META_PATTERN` in `.env` (they're plain `str.format()` templates).
- **No lookback windows**: if your project doesn't have a windowed setup
  at all, set `WINDOWS` to a single placeholder value and drop `{window}`
  from the file patterns.

## Repo structure

```
.
├── .env.example         # copy to .env and fill in your paths/config
├── .gitignore
├── requirements.txt
├── src/
│   └── saliency_utils.py   # model, saliency engine, plotting, split, checkpoint loading
├── notebooks/
│   └── 5_cnn_visualizer.ipynb
└── docs/                # optional: screenshots for this README
```

## Notes

- No GPU required: this notebook runs single-sample forward/backward
  passes for saliency, not batch training, so a CPU-only session is fine.
- Data, checkpoints, and generated outputs are intentionally excluded from
  version control (`.gitignore`); only code and structure are published.
