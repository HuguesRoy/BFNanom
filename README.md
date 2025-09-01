# PET Anomaly Detection with Bayesian Flow Networks (BFN)

This repository contains code for anomaly detection in PET scans using our **BFN framework**.  
The project is structured into training, inference, and evaluation modules with clean utilities for configuration, data handling, and models.

---

## Project Structure

```
src/
├── 0_train.py            # Training script
├── 1_inference.py        # Inference script
├── 2_evaluate.py         # Evaluation script
├── data/                 # (Optional) raw or preprocessed data
├── eval/
│   ├── __init__.py
│   └── metrics.py        # Evaluation metrics
├── model/
│   ├── bfn.py            # Bayesian Flow Network model
│   ├── network.py        # UNet backbone
│   └── __init__.py
├── trainer/
│   ├── trainer.py        # Training loop
│   └── __init__.py
└── utils/
    ├── config.py         # Config dataclasses (NetworkOption, BNFOption, etc.)
    ├── data_utils.py     # Preprocessing transforms
    ├── ema.py            # Exponential Moving Average utils
    ├── simplex_noise.py  # Simplex noise
    └── __init__.py
```

---

## ⚙️ Installation

Create and activate a Python environment (≥3.9 recommended):

```bash
conda create -n bfn python=3.9 -y
conda activate bfn
```

Install dependencies:

```bash
pip install torch torchvision torchaudio
pip install toml
pip install -e .
```

 Note: `clinicaDL` is required for the `CapsDatasetSlice_hr`. You may need to install it manually:
```bash
pip install git+https://github.com/aramis-lab/clinicaDL.git
```

---

## Usage

### 1. Training
Run training from the project root with:

```bash
python -m src.0_train     /path/to/caps_dir     /path/to/preprocessing.json     /path/to/train.tsv     /path/to/validation.tsv     /path/to/config.toml     train
```

- The `.toml` config contains sections for `[Network]`, `[BNF_network]`, `[Optimizer]`, `[EMA]`, and `[Training]`.

To resume training from a checkpoint:

```bash
python -m src.0_train     /path/to/caps_dir     /path/to/preprocessing.json     /path/to/train.tsv     /path/to/validation.tsv     /path/to/config.toml     resume_training
```

---

### 2. Inference

After training, run inference:

```bash
python -m src.1_inference     /path/to/config.toml     /path/to/caps_dir     /path/to/tsv_dir     /path/to/preprocessing.json     output_caps_name
```

- Predictions are saved under:
  ```
  prediction/<output_caps_name>/image_prediction/
  ```

---

### 3. Evaluation

Once predictions are generated, evaluate them with:

```bash
python -m src.2_evaluate     --prediction_dir prediction/<output_caps_name>     --ground_truth_dir /path/to/ground_truth
```

(Metrics are implemented in `src/eval/metrics.py`.)

---

## Notes

- Always run scripts with the `-m src.<script>` style (not `python src/0_train.py`) to ensure relative imports work.
- Modify `utils/config.py` if you want to add new hyperparameters in your `.toml` files.
- Checkpoints are saved under `<experiment_folder>/checkpoint/`.

---

## Example `.toml` Config

```toml
[Network]
in_channels = 1
out_channels = 1
features = [64, 128, 256]

[BNF_network]
latent_dim = 128
dropout = 0.1

[Optimizer]
lr = 1e-4
weight_decay = 1e-5

[EMA]
decay = 0.999

[Training]
n_epochs = 200
batch_size = 8
clip_grad_norm = 1.0
is_continous_loss = true
data_loss = "mse"
```

---

## License

MIT License.  
This code is intended for research purposes only.
