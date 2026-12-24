# OwareMatch

Implementation of **OwareMatch: Transferring Open-Set Knowledge for Open-Set Semi-Supervised Learning**.

OwareMatch is a method for open-set semi-supervised learning (OSSL), designed to incorporate open-set knowledge directly into the classifier's optimization process. This repository provides the code used for the experiments in the paper.

## Requirements

- Python 3.8.20
- torch==1.11.0
- torchvision==0.12.0
- tensorboard
- numpy
- pandas
- tqdm
- scikit-learn
- torchmetrics
- pillow

```bash
pip install torch==1.11.0 torchvision==0.12.0 tensorboard numpy pandas tqdm scikit-learn torchmetrics pillow
```

## Datasets

All datasets are read from `./data` (change with `--root`).

1. **CIFAR-10 / CIFAR-100**: downloaded automatically.
2. **ImageNet-30**: download from the [CSI repository](https://github.com/alinlab/CSI) and place the images in `./data/imagenet_30imagenet_30/` (paths are listed in `./filelist`).
3. **Unseen OOD datasets** (evaluation only). SVHN is downloaded automatically; the others must be placed as below. Missing datasets are skipped with a warning.

```
data/
├── LSUN_fix/                          # LSUN
├── Imagenet_fix/                      # ImageNet (for CIFAR models)
├── places/                            # Places365
├── sun/                               # SUN
├── inaturalist/                       # iNaturalist
├── dtd/images/                        # DTD
├── CUB_200_2011/CUB_200_2011/images/  # CUB-200
├── flowers102/                        # Flowers-102
├── caltech_256/256_ObjectCategories/  # Caltech-256
└── stanford_dogs/                     # Stanford Dogs
```

LSUN, ImageNet (fix) and the other unseen OOD sets follow the [CSI repository](https://github.com/alinlab/CSI) and [OpenOOD benchmark repository](https://github.com/jingkang50/openood).

## Running Experiments

Replace `$seed` with the random seed and `$gpu_id` with the GPU device ID. `run.sh` runs all settings for seeds 0, 1, 2.

### CIFAR-10 (6 ID classes / 4 OOD classes)

```bash
python main.py --seed=$seed --dataset=cifar10 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --arch=wideresnet
```

### CIFAR-100 (55 ID classes / 45 OOD classes)

```bash
python main.py --seed=$seed --dataset=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=11 --arch=wideresnet
```

### CIFAR-100 (80 ID classes / 20 OOD classes)

```bash
python main.py --seed=$seed --dataset=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=16 --arch=wideresnet
```

### ImageNet-30 (20 ID classes / 10 OOD classes)

```bash
python main.py --seed=$seed --dataset=imagenet --mu=7 --gpu-id=$gpu_id --arch=resnet
```

### Evaluation only

Evaluate the saved `model_best_val.pth.tar` (best validation accuracy) of an experiment on the test set and all unseen OOD datasets:

```bash
python main.py --seed=$seed --dataset=cifar10 --num-labeled=25 --gpu-id=$gpu_id --eval_only=1
```

Results are appended to `./result/results_{dataset}_{num_labeled}[_{num_super}].csv`.

## Hyperparameters

| Flag | Default | Description |
|---|---|---|
| `--threshold` | 0.95 | confidence threshold τ |
| `--start_ent` | 100 | epoch to start detector entropy minimization (E_start) |
| `--lambda_u` | 1.0 | weight of OOD-aware consistency loss |
| `--lambda_con` | 1.0 | weight of detector soft consistency loss |
| `--lambda_ent` | 0.1 | weight of detector entropy minimization loss |
| `--agg` | `lse` | aggregation of the unknown logit (`lse`, `sum`, `mean`, `max`) |
| `--T_lse` | 1.0 | temperature of the LSE aggregation |
| `--ratio` | 0.0 | OOD mismatch ratio of the unlabeled set |

## Architectures

- **WideResNet-28-2** for CIFAR-10 and CIFAR-100
- **ResNet-18** for ImageNet-30

## Citation

If you use this code in your research, please cite the corresponding paper:

```bibtex
@article{owarematch,
title = {OwareMatch: Transferring open-set knowledge for open-set semi-supervised learning},
journal = {Pattern Recognition},
volume = {186},
pages = {115473},
year = {2027},
issn = {0031-3203},
doi = {https://doi.org/10.1016/j.patcog.2026.115473},
url = {https://www.sciencedirect.com/science/article/pii/S0031320326024362},
author = {Saerin Lim and Seoung Bum Kim}
}
```

## Contact

For questions regarding the code or paper, please contact the authors.
