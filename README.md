# SARA: Semantic Anchor-Guided Reliable Multi-Granularity Alignment for Cross-Modal Hashing

## Dependencies

We build SARA on top of PyTorch and use a small set of standard scientific Python packages. The following versions have been verified, but newer minor releases should also work:

- python >= 3.8
- pytorch >= 1.12.1 (with CUDA support)
- torchvision
- numpy
- scipy
- scikit-learn
- tqdm
- pillow
- openpyxl
- tensorboard

## Training

### 1. Processing dataset

Before training, you need to download the original data of **MS COCO**, **NUS-WIDE**, and **MIRFLICKR-25K** (due to submission requirements and the large size of the datasets, the specific download links will be provided at a later date), then use the scripts under `dataset/` to generate the `.mat` files SARA expects:

```bash
python dataset/make_coco.py         --coco-dir <path-to-coco-2017>     --save-dir ./dataset/coco
```

After all the files have been generated, the `dataset/` directory should look like this:

```
dataset
├── __init__.py
├── base.py
├── dataloader.py
├── make_coco.py
├── make_mirflickr25k.py
├── make_nuswide.py
├── coco
│   ├── caption.mat
│   ├── index.mat
│   └── label.mat
├── mirflckr25k
│   ├── caption.mat
│   ├── index.mat
│   └── label.mat
└── nuswide
    ├── caption.txt    # Notice: NUS-WIDE captions are stored as a .txt file
    ├── index.mat
    └── label.mat
```

### 2. Download the CLIP pretrained model

SARA uses CLIP (ViT-B/32) as the modality-specific feature extractor. The pretrained checkpoint URL can be found near the top of [`CLIP/clip/clip.py`](https://github.com/openai/CLIP/blob/main/clip/clip.py). Download `ViT-B-32.pt` and place it in the repository root, i.e. alongside `main.py`.

### 3. Start training

Once the datasets and the CLIP checkpoint are in place, you can launch training with:

```bash
python main.py --dataset coco --output-dim ** --batch-size ** --numclass ** --save-dir ./result/**
```

All command-line options (learning rates, code length, loss weights, label-noise ratio, etc.) are defined in `utils/get_args.py`. Run `python main.py --help` for the full list.

For the label-noise robustness study reported in the paper, pass `--noise-ratio` and `--noise-mode`, for example:

