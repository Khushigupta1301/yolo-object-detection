# Dataset Directory

Place your **real** 25-class COCO 2017 YOLO-format dataset in `datasets/coco25/`.

Do **not** add fake images or synthetic labels.

## Expected Structure

```text
datasets/
├── coco25/
│   ├── train/
│   │   ├── images/    (*.jpg, *.jpeg, *.png)
│   │   └── labels/    (*.txt - matching filenames)
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
└── difficult_conditions/
    ├── daytime/       (images/ + labels/)
    ├── nighttime/     (images/ + labels/)
    ├── blurry/        (images/ + labels/)
    └── different_angles/ (images/ + labels/)
```

## YOLO Label Format

Each image `example.jpg` must have a matching `example.txt` file containing one object per line:

```text
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are normalized between `0.0` and `1.0`. `class_id` must be an integer from `0` to `24` matching `configs/data.yaml`.

## Converting from Raw COCO 2017 JSON

If you have the official Microsoft COCO 2017 files (`train2017`, `val2017`, `instances_train2017.json`, `instances_val2017.json`), run:

```powershell
python ml\prepare_coco_subset.py --coco-dir datasets\raw_coco --output-dir datasets\coco25
```

After placing your dataset, always validate it:

```powershell
python ml\validate_dataset.py --data configs\data.yaml
```
