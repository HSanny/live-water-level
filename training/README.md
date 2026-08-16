# Training on public data

`train.py` reproduces the water-segmentation recipe on **public** data. It never uses
proprietary imagery and does not ship weights.

## Data layout

```
data/public/
├── images/   img001.png, img002.png, ...
└── masks/    img001.png, img002.png, ...   (grayscale; white = water)
```

Public sources you can use (check each licence): water-segmentation datasets on
Kaggle/Roboflow, river/flood-scene sets, or masks you label yourself in CVAT on
Creative-Commons imagery.

## Run

```bash
pip install -r ../requirements-optional.txt
python train.py --images ../data/public/images --masks ../data/public/masks --epochs 50
```

Outputs a `.pt` you can use with the `segformer`/DeepLab path. **Do not commit any
weights trained on non-public data** — `.gitignore` already blocks `*.pt/*.pth/...`.
