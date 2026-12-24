#!/bin/bash
seed_arr=(0 1 2)
gpu_id=0
for seed in "${seed_arr[@]}"
do
    # CIFAR-10: 6 ID classes / 4 OOD classes
    python main.py --seed=$seed --dataset=cifar10 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --arch=wideresnet

    # CIFAR-100: 55 ID classes / 45 OOD classes
    python main.py --seed=$seed --dataset=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=11 --arch=wideresnet

    # CIFAR-100: 80 ID classes / 20 OOD classes
    python main.py --seed=$seed --dataset=cifar100 --num-labeled=25 --mu=7 --gpu-id=$gpu_id --num-super=16 --arch=wideresnet

    # ImageNet-30: 20 ID classes / 10 OOD classes
    # images must be placed in ./data/imagenet_30imagenet_30 before training.
    # python main.py --seed=$seed --dataset=imagenet --mu=7 --gpu-id=$gpu_id --arch=resnet
done
