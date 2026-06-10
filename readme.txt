================================================================================
OwareMatch: Implementation Code for ICML 2026 Submission
================================================================================

This repository contains the implementation of OwareMatch, a method for 
open-world semi-supervised learning.

================================================================================
Requirements
================================================================================

Python version: 3.8.20

Required packages:
- torch==1.11.0
- torchvision==0.12.0
- tensorboard
- numpy
- pandas
- tqdm
- scikit-learn
- torchmetrics
- pillow

================================================================================
Datasets
================================================================================

Our experiments use three datasets:

1. CIFAR-10: Automatically downloaded when running the code
2. CIFAR-100: Automatically downloaded when running the code
3. ImageNet30: Must be downloaded manually from https://github.com/alinlab/CSI
   - Place the downloaded images in ./data/imagenet_30/ folder

================================================================================
Running Experiments
================================================================================

Replace $seed with your desired random seed and $gpu_id with GPU device ID.

### CIFAR-10 (6 ID classes / 4 OOD classes)
python main.py --seed=$seed --data=cifar10 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --arch=wideresnet

### CIFAR-100 (55 ID classes / 45 OOD classes)
python main.py --seed=$seed --data=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=11 --arch=wideresnet

### CIFAR-100 (80 ID classes / 20 OOD classes)
python main.py --seed=$seed --data=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=16 --arch=wideresnet

### ImageNet30 (20 ID classes / 10 OOD classes)
# Note: Ensure train and test images are in ./data/imagenet_30/ folder before training
python main.py --seed=$seed --data=imagenet --mu=7 --gpu-id=$gpu_id --arch=resnet

================================================================================
Notes
================================================================================

- Each dataset configuration requires running two scripts: main.py followed by 
  main_retrain.py
- Different architectures are used for different datasets: WideResNet for CIFAR 
  datasets and ResNet for ImageNet30