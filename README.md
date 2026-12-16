# FKRSBM

Official PyTorch implementation of **Feynman-Kac Reweighted Schrödinger Bridge Matching (FKRSBM)** for unpaired cross-tracer cortical surface tau PET harmonization.

## Requirements

- Python 3.9+
- PyTorch, NumPy, SciPy, Pandas, nibabel

```bash
pip install -r requirements.txt
```

## Data CSV Format

Example CSV files are provided in `source_example.csv` and `target_example.csv`:

```csv
data_id,data_path
subject_0001,/path/to/subject_lh.curv
```

## Training

Run from the `FKRSBM` directory.

```bash
python train.py \
  --train_source_csv_paths source_example.csv \
  --train_target_csv_paths target_example.csv \
  --data_header data_path \
  --hemi lh \
  --checkpoint_dir checkpoints
```

Outputs saved under `--checkpoint_dir`:
- `fkrsbm_iter_*.pt`
- `fkrsbm_final.pt`

## Inference

Forward harmonization (source -> target) using the default 100-step Euler-Maruyama SDE sampler and EMA weights:

```bash
python inference.py \
  --checkpoint checkpoints/fkrsbm_final.pt \
  --direction forward \
  --input_csv_paths source_example.csv \
  --data_header data_path \
  --output_path harmonized_outputs.npz
```
