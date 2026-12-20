# Ignore-aware YOLO11s parking bay detector

Full-frame training with custom classification-loss ignore masks. Training pixels are **not** grayed out. For each training image, only anchors inside the monitored zone and outside unknown rectangles contribute negative classification BCE. Task-aligned assigned positive anchors always contribute; bounding box and DFL losses remain standard.

## Setup
Install a compatible PyTorch build and `pip install -r requirements.txt`. Put `data/`, `evaluate.py`, and `score_val.py` in the same directory as these files. First run downloads `yolo11s.pt` if not cached.

## Train and test
```
python train.py --config config.yaml
python predict.py --split data/splits/val.jsonl --out val_predictions.jsonl
python score_val.py val_predictions.jsonl
python tune_count.py --pred val_predictions.jsonl
python predict.py --split data/splits/test.jsonl --out test_predictions.jsonl
```

Set `inference.count_conf` using validation threshold tuning. Test inference does not require lot or group and does not mask the image. The custom checkpoint is a PyTorch state dict, not a standard Ultralytics `best.pt` checkpoint.

## Limitations / important verification
- This code targets the YOLO11 v8DetectionLoss API from Ultralytics 8.3.x; newer loss internals may differ. Pin an 8.3 release and smoke-test a training batch. The loss hook deliberately raises if BCE or anchor dimensions change.
- Full PyTorch training and AP could not be run without the dataset and weights.
- The validation loss is only a training-stability proxy; use `score_val.py` AP to select final checkpoints. Current training saves lowest validation loss, not highest COCO AP.
- This ignores classification negatives by **anchor center**, not predictions with boxes intersecting ignored areas. Positive assignment still uses only known GT; unknown regions are never positive labels.
- Synchronized rotation, scale, translation and perspective now transform RGB, ignore masks and known bounding boxes using one homography. Boxes are transformed by their four corners and re-enclosed axis-aligned; large perspective transformations may enlarge the boxes. Mosaic remains disabled.
- For 3000 images from two fixed cameras, perform leave-one-lot-out tests before deciding on hyperparameters.

## Synchronized horizontal flip
`training.geometry.fliplr: 0.5` independently applies a left-right flip to training images with probability 50%, even when the random perspective/affine transform is skipped. A single combined homography transforms the RGB image, the valid-background/ignore mask, and all four corners of every known bounding box. Validation and prediction are not flipped. Set `fliplr: 0.0` to disable.

## Object-aware cropping (last augmentation)
After synchronized geometric transforms (including horizontal flips) and brightness/contrast/saturation, training attempts a square crop on the 640x640 letterboxed canvas, then resizes it to 640x640. Default: 30% probability, crop area 70-100%, >=3 retained known bays, >=70% of each retained bay's original area, 10 attempts. Unaccepted partial bays are marked invalid for negative BCE. If no crop satisfies the constraints, the original augmented frame is used. Validation and inference are never cropped. Cropping last is intentional.

## Absolute paths
`paths.train_split`, `paths.val_split`, `paths.train_labels`, `paths.val_labels`, `paths.pretrained`, and `paths.weights` accept absolute paths (e.g. `/datasets/parking/train.jsonl` or `/models/yolo11s.pt`). Relative dataset/label paths are resolved from the project directory. Relative `pretrained: yolo11s.pt` is resolved locally if the file exists; otherwise Ultralytics may download it. Image and zone paths inside JSONL are resolved from the project directory when relative, and used as-is when absolute.
