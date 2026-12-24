# S2AM-Net

Official PyTorch implementation of **[S²AM-Net: Structure-semantic SAM-guided Network for Few-Shot Segmentation in Mining Areas](https://www.sciencedirect.com/science/article/abs/pii/S0924271626006489)**.

## Data

- **DLRSD-mining-6ⁱ:** [Download](https://pan.baidu.com/s/1i7Z8RJLRJ6H8y9aAcKA9Zg?pwd=5en2) (code `5en2`).

Fold split lists are provided in `splits/`. Set `datapath` in the corresponding YAML under `Config/` (or pass `--datapath /your/dataset/path` on the command line):

- **DLRSD-mining-6ⁱ (`benchmark: dlrsd-mining`)** expects `Images/`, `Labels/`, and `sam_mask_vit_h_t64_p32_s50/` under `datapath`.
- **iSAID-5ⁱ (`benchmark: isaid`)** expects `train/` and `val/` under `datapath`, each containing `images/`, `semantic_png/`, and `sam_mask_vit_h_t64_p32_s50/`.

Image normalization (ImageNet RGB mean/std) is shared across training and evaluation.

## Checkpoints and Logs

| Dataset | Backbone | Config Directory | Checkpoints and Logs (Folds 0–2) |
| --- | --- | --- | --- |
| DLRSD-mining-6ⁱ | ResNet-50 | `Config/dlrsd-mining/res50/` | [Download](https://pan.baidu.com/s/1BG8r8Wk5Mbq29kSzHBzQgg?pwd=s2am) |
| DLRSD-mining-6ⁱ | ResNet-101 | `Config/dlrsd-mining/res101/` | [Download](https://pan.baidu.com/s/1g7sICTKd2OGXEWOmzrCNRg?pwd=s2am) |
| DLRSD-mining-6ⁱ | VGG-16 | `Config/dlrsd-mining/vgg16/` | [Download](https://pan.baidu.com/s/16Ar1NXvv0WjODdL-A4SKlw?pwd=s2am) |
| iSAID-5ⁱ | ResNet-50 | `Config/isaid/res50/` | [Download](https://pan.baidu.com/s/13N_moG6jNGEmQjbXB9MSpg?pwd=s2am) |
| iSAID-5ⁱ | ResNet-101 | `Config/isaid/res101/` | [Download](https://pan.baidu.com/s/1w8PVbqpTWZbp9lDSVZTZug?pwd=s2am) |

## Setup

Use Python ≥ 3.9. Install a CUDA-compatible PyTorch and torchvision, then install dependencies:

```bash
pip install -r requirements.txt
```

Pre-extracted SAM mask PKLs can be used directly without regenerating them. To generate masks from raw patches, install [Segment Anything](https://github.com/facebookresearch/segment-anything) (or set `preprocess.sam_source` to a local checkout) and download the [SAM ViT-H checkpoint](https://github.com/facebookresearch/segment-anything#model-checkpoints) to `checkpoints/sam_vit_h_4b8939.pth` (or update `preprocess.sam_checkpoint` in the YAML).

## Usage

Run commands from the repository root (either edit `datapath` in the YAML file or pass `--datapath` directly):

```bash
# 1. Generate offline SAM masks from raw patches (skip if mask PKLs already exist)
python mask_generator.py Config/dlrsd-mining/res50/S2AM-Net_res50_dm_0.yaml --datapath /path/to/DLRSD-mining

# 2. Train one fold with AMP (1-shot episodic training)
python amp_train.py Config/dlrsd-mining/res50/S2AM-Net_res50_dm_0.yaml --datapath /path/to/DLRSD-mining

# 3. Evaluate a saved checkpoint under 1-shot or 5-shot settings
python 'test+.py' Config/dlrsd-mining/res50/S2AM-Net_res50_dm_0.yaml logs/S2AM-Net_res50_dm_0/train_TIMESTAMP/best.pth 1 --datapath /path/to/DLRSD-mining
python 'test+.py' Config/dlrsd-mining/res50/S2AM-Net_res50_dm_0.yaml logs/S2AM-Net_res50_dm_0/train_TIMESTAMP/best.pth 5 --datapath /path/to/DLRSD-mining --visualize --class 17 --visualize-limit 20

# 4. Plot training/validation loss and mIoU curves
python plot_metrics.py logs/S2AM-Net_res50_dm_0/train_TIMESTAMP/metrics.csv
# Or launch TensorBoard: tensorboard --logdir logs
```

Replace `train_TIMESTAMP` with the run directory printed at startup. Each training run saves `config.yaml`, `log.txt`, `metrics.csv`, TensorBoard events, and `best.pth` under `logs/<config>/<run>/`. Evaluation writes `results.json` (in percentage IoU) and optional `visualizations/` panels in its own run directory.

## CITE
```
@article{CUI2027765,
title = {S2AM-Net: Structure-semantic SAM-guided Network for few-shot segmentation in mining areas},
journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
volume = {244},
pages = {765-779},
year = {2027},
issn = {0924-2716},
doi = {https://doi.org/10.1016/j.isprsjprs.2026.12.021},
url = {https://www.sciencedirect.com/science/article/pii/S0924271626006489},
author = {Quan Cui and Longzhou Hu and Yan Zhou and Gaodian Zhou and Jianxun Li},
}
```
