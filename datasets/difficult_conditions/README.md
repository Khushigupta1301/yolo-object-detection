# Difficult Conditions Test Sets

This folder is for **genuinely labelled** test images grouped by real-world challenging conditions.

> **Important Academic Note:** Microsoft COCO 2017 does **not** include verified metadata tags for daytime, nighttime, blur, or camera angle. Do not assume COCO images automatically belong to these categories.

For an honest and defensible evaluation:
1. Manually collect/curate real test images for each condition (from COCO 2017 test/val images or your own photographs).
2. Create matching YOLO-format `.txt` label files using the **exact 0–24 class IDs** from `configs/data.yaml` (tools like [LabelImg](https://github.com/HumanSignal/labelImg), [Roboflow](https://roboflow.com/), or [CVAT](https://www.cvat.ai/) can export YOLO format directly).
3. Place them in the corresponding folder:
   - `daytime/images/` and `daytime/labels/` — well-lit outdoor/indoor daytime scenes
   - `nighttime/images/` and `nighttime/labels/` — low-light, dusk, or night scenes
   - `blurry/images/` and `blurry/labels/` — motion blur, out-of-focus, or low-resolution captures
   - `different_angles/images/` and `different_angles/labels/` — overhead, low-angle, occluded, or varied backgrounds
4. Run evaluation after training finishes:

```powershell
python ml\evaluate_conditions.py --weights models\best.pt
```

Empty folders are cleanly skipped and reported as **Not Evaluated Yet** — no fake scores are ever generated.
