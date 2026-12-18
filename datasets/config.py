from enum import Enum
from typing import List, Optional
from torchvision import transforms

class DatasetConfig:
    def __init__(self, target_size: int, num_classes: int, normalize: Optional[List]):
        self.target_size = target_size
        self.num_classes = num_classes
        self.normalize = normalize

class Datasets(Enum):
    VisDA2017 = 'visda'
    Office = 'office'
    OfficeHome = 'officehome'
    Default = 'default'
    PACS = 'pacs'

def get_transform(img_size: int, is_train: bool,
                  normalize: Optional[List] = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]],) -> transforms.Compose:
    transform = [
        transforms.Resize((img_size, img_size)),
        transforms.RandomCrop((img_size, img_size), padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ] if is_train else [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ]
    if normalize is not None:
        transform.append(transforms.Normalize(*normalize))
    return transforms.Compose(transform)


dataset_config = {
    Datasets.VisDA2017: DatasetConfig(
        target_size=32,
        num_classes=12,
        normalize=[[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]
    ),
    Datasets.Office: DatasetConfig(
        target_size=32,
        num_classes=31,
        normalize=[[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]
    ),
    Datasets.OfficeHome: DatasetConfig(
        target_size=32,
        num_classes=65,
        normalize=[[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]
    ),
    Datasets.PACS: DatasetConfig(
        target_size=32,
        num_classes=7,
        normalize=[[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]
    ),
}
