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

You can install the main dependencies with:

```bash
pip install torch==1.11.0 torchvision==0.12.0 tensorboard numpy pandas tqdm scikit-learn torchmetrics pillow
```

## Datasets

Our experiments use the following datasets:

1. **CIFAR-10**
   - Automatically downloaded when running the code.

2. **CIFAR-100**
   - Automatically downloaded when running the code.

3. **ImageNet30**
   - Must be downloaded manually from the [CSI repository](https://github.com/alinlab/CSI).
   - Place the downloaded images in:
```bash
./data/imagenet_30/
```

4. **Unseen OOD**
   - Must be downloaded manually from the [CSI repository](https://github.com/alinlab/CSI).
## Running Experiments

Replace `$seed` with your desired random seed and `$gpu_id` with the GPU device ID.

### CIFAR-10 (6 ID classes / 4 OOD classes)

```bash
python main.py --seed=$seed --data=cifar10 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --arch=wideresnet
```

### CIFAR-100 (55 ID classes / 45 OOD classes)

```bash
python main.py --seed=$seed --data=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=11 --arch=wideresnet
```

### CIFAR-100 (80 ID classes / 20 OOD classes)

```bash
python main.py --seed=$seed --data=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=16 --arch=wideresnet
```

### ImageNet30 (20 ID classes / 10 OOD classes)

Make sure the training and test images are placed in `./data/imagenet_30/` before running:

```bash
python main.py --seed=$seed --data=imagenet --mu=7 --gpu-id=$gpu_id --arch=resnet
```

## Training Procedure

Each dataset configuration requires **two steps**:

1. Run `main.py`
2. Run `main_retrain.py`

Please make sure to complete both steps for each experiment setting.

## Architectures

Different architectures are used depending on the dataset:

- **WideResNet** for CIFAR-10 and CIFAR-100
- **ResNet** for ImageNet30

## Notes

- CIFAR-10 and CIFAR-100 are downloaded automatically.
- ImageNet30 must be prepared manually before training.
- Please set the random seed and GPU ID explicitly for reproducibility.

## Citation

If you use this code in your research, please cite the corresponding paper:

```bibtex
@article{owarematch,
  title={OwareMatch: Transferring Open-Set Knowledge for Open-Set Semi-Supervised Learning},
  author={Saerin Lim and Seoung Bum Kim},
  journal={},
  year={}
}
```

## Contact

For questions regarding the code or paper, please contact the authors.
