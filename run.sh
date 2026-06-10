#!/bin/bash
# 하이퍼파라미터 설정
seed_arr=(0 1 2)
gpu_id=0
for seed in "${seed_arr[@]}"
    do
    # CIFAR-10: 6 ID classes / 4 OOD classes
    python main.py --seed=$seed --data=cifar10 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --arch=wideresnet
    python main_retrain.py --seed=$seed --data=cifar10 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=10 --arch=wideresnet --use-ema=False --lambda_oem=0.1 --lambda_socr=0.5

    # CIFAR-100: 55 ID classes / 45 OOD classes
    python main.py --seed=$seed --data=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=10 --arch=wideresnet
    python main_retrain.py --seed=$seed --data=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=10 --arch=wideresnet --use-ema=False --lambda_oem=0.1 --lambda_socr=1.0

    # CIFAR-100: 80 ID classes / 20 OOD classes
    python main.py --seed=$seed --data=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=15 --arch=wideresnet
    python main_retrain.py --seed=$seed --data=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=15 --arch=wideresnet --use-ema=False --lambda_oem=0.1 --lambda_socr=1.0

    # ImageNet30: 20 ID classes / 10 OOD classes
    # before training, train and test images must be in ./data/imagenet_30imagenet_30 folder.
    # python main.py --seed=$seed --data=imagenet --mu=7 --gpu-id=$gpu_id --arch=resnet
    # python main_retrain.py --seed=$seed --data=imagenet --mu=7 --gpu-id=$gpu_id --arch=resnet --use-ema=False --lambda_oem=0.1 --lambda_socr=1.0
    done