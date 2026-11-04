# Dataset layout

The pig RGB-D dataset is available on Harvard Dataverse:

**Pigs_weight** [Data set], Harvard Dataverse, 2024.<br>
DOI: [10.7910/DVN/AZ5IBM](https://doi.org/10.7910/DVN/AZ5IBM)

This repository does not redistribute the dataset. The dataset is released under CC0 1.0. The Dataverse record contains:

- `Pigs_weight.7z.001` ... `Pigs_weight.7z.010` (multi-volume archive)
- `train.txt`, `val.txt`, `test.txt` (split files)

Request access on the Dataverse page, download all parts, and extract them with 7-Zip from the directory containing the archives:

```bash
7z x Pigs_weight.7z.001 -odata/700x700
```

On Windows, select `Pigs_weight.7z.001`, choose **7-Zip → Extract**, and use `data/700x700` as the destination. If the archive creates a top-level folder, move its contents so the layout below is satisfied.

## Rewrite absolute paths

The released split files may contain absolute paths from the authors' storage. Rewrite them to your local data root:

```bash
python scripts/rewrite_split_paths.py \
  --split-dir data/700x700 \
  --data-root data/700x700 \
  --inplace
```

This keeps `.bak` backups. Omit `--inplace` to write `train.local.txt`, `val.local.txt`, and `test.local.txt` instead; in that case, update the three data paths in `configs/best.yaml` accordingly.

## Expected layout

```text
data/700x700/
├── train.txt
├── val.txt
├── test.txt
├── train/
│   ├── rgb/...
│   └── depth/...
├── val/
│   ├── rgb/...
│   └── depth/...
└── test/
    ├── rgb/...
    └── depth/...
```

Each line in a split file has four comma-separated fields:

```text
rgb_path,depth_path,weight_kg,posture_name
```

Example:

```text
data/700x700/train/rgb/000001.jpg,data/700x700/train/depth/000001.png,92.5,standing
```

`posture_name` must be one of:

- `standing`
- `lyingonstomach`
- `lyingonside`

After preparing the dataset, update the `data.train.path`, `data.val.path`, and `data.test.path` entries in `configs/best.yaml` if your paths differ from the defaults.
