"""图像预处理：统一 resize / 归一化（ImageNet 统计量，匹配 ResNet 骨干）。

两套模型共用同一 ResNet 骨干，因此图像预处理只在此定义一份。
"""
from __future__ import annotations

import torchvision.transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def get_image_transform(train: bool = True):
    """返回图像 transform。

    train=True 时前置随机水平翻转；所有分支都做 Resize(224) + ToTensor + Normalize。
    """
    ops = []
    if train:
        ops.append(T.RandomHorizontalFlip())
    ops += [
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return T.Compose(ops)
