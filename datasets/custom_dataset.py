import os
from argparse import Namespace
from typing import List, Tuple, Union

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, Subset, ConcatDataset
from torchvision.datasets import ImageFolder

from datasets.config import get_transform, dataset_config


def ConcatAndSplitDatasets(
    datasets: List[List[Dataset]],
    ratio: Union[List[float], Tuple[float]]
) -> Tuple[List[Dataset], List]:

    if len(ratio) not in (2, 3):
        raise ValueError(f"ratio must have 2 (train/eval) or 3 (train/eval/test) entries, got {ratio}")

    res_dataset = [[] for _ in ratio]
    split_info = []

    for dataset in datasets:
        assert len(dataset) == 2, "the structure of each domain must be [train_d, eval_d]"

        n_train = len(dataset[0])
        n_eval  = len(dataset[1])
        assert n_train == n_eval, "The length of train_d and eval_d must be same."

        n = n_train

        idx_perm = torch.randperm(n)

        if len(ratio) == 2:
            train_ratio, eval_ratio = ratio
            test_ratio = 0.0
        else:
            train_ratio, eval_ratio, test_ratio = ratio

        train_size = int(train_ratio * n)
        eval_size  = int(eval_ratio  * n)

        train_idxs = idx_perm[:train_size]
        eval_idxs  = idx_perm[train_size : train_size + eval_size]
        test_idxs  = idx_perm[train_size + eval_size : ]

        if len(ratio) == 2:
            split_info.append([train_idxs, eval_idxs])
        else:
            split_info.append([train_idxs, eval_idxs, test_idxs])

        train_subset = Subset(dataset[0], train_idxs)
        eval_subset  = Subset(dataset[1], eval_idxs)
        if len(ratio) == 3:
            test_subset = Subset(dataset[1], test_idxs)

        res_dataset[0].append(train_subset)
        res_dataset[1].append(eval_subset)
        if len(ratio) == 3:
            res_dataset[2].append(test_subset)

    final_datasets = [ConcatDataset(d) for d in res_dataset]

    return final_datasets, split_info

def LoadImageFolders(dirs: List[str], args: Namespace, normalize: bool = True) -> List[List[ImageFolder]]:
    config = dataset_config[args.dataset]
    datasets = []

    for d in dirs:
        train_d = ImageFolder(
            root=d,
            transform=get_transform(
                config.target_size,
                True,
                config.normalize if normalize else None
            )
        )
        eval_d = ImageFolder(
            root=d,
            transform=get_transform(
                config.target_size,
                False,
                config.normalize if normalize else None
            )
        )
        datasets.append([train_d, eval_d])

    return datasets

class CustomDataset(Dataset):
    def __init__(self, root_dir: str, transform: transforms.Compose):
        self.root_dir = root_dir
        self.transform = transform

        attr_df = pd.read_csv(os.path.join(root_dir, 'image_list.txt'),
                              header=None, delimiter=' ', names=['filename', 'y'])
        self.filename_arr = attr_df.loc[:, 'filename']
        self.y_arr = attr_df.loc[:, 'y']

    def __len__(self):
        return len(self.filename_arr)

    def __getitem__(self, item):
        y = self.y_arr[item]
        img_name = os.path.join(self.root_dir, self.filename_arr[item])
        img = Image.open(img_name).convert('RGB')
        return self.transform(img), y
