import argparse
import json
import logging
import os
import random
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import torch
from torch import optim
from torch.optim.lr_scheduler import ConstantLR
from torch.utils.data import ConcatDataset, DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import list_models

from datasets.config import Datasets, dataset_config, get_transform
from datasets.custom_dataset import ConcatAndSplitDatasets, LoadImageFolders, CustomDataset
from models import get_pretrained_model
from utils.criteria import Compose, CrossEntropy, Accuracy, TopKAccuracy, MultiLevelDistillLoss, DistillLoss, VAELoss
from utils.logger import logger, print_args, save_results
from utils.trainer import validate, run, uses_trace, Ablation, Mode
from utils.util import infer_feature_dim
from vae import BidirectionalVAE

DEFAULT_SPLIT = [0.8, 0.2]       # train / eval
DA_SPLIT = [0.8, 0.1, 0.1]       # train / eval / test

# Grid for `--ablation hyper_search` (Kalman smoother process noise q, measurement noise r).
HYPER_SEARCH_Q = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
HYPER_SEARCH_R = [0.1, 1.0, 10.0]


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def pad_last_batch(batch):
    data, labels = zip(*batch)
    if len(batch) == 1:
        data = list(data) + [data[0]]
        labels = list(labels) + [labels[0]]
    return torch.stack(data), torch.tensor(labels)


def best_metric(cur: Dict, prev: Optional[Dict]) -> bool:
    """True if `cur` beats `prev` on Acc, then Acc@3, then Acc@5."""
    if (prev is None) or \
        (cur['Acc'] > prev['Acc']) or \
        (cur['Acc'] == prev['Acc'] and cur['Acc@3'] > prev['Acc@3']) or \
        (cur['Acc'] == prev['Acc'] and cur['Acc@3'] == prev['Acc@3'] and cur['Acc@5'] > prev['Acc@5']):
        return True
    else:
        return False


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--teacher', type=str, default='resnet34')
    parser.add_argument('--teacher_dir', type=str, default='./model/resnet34_single/office_amazon/resnet34_ckpt.pt')
    parser.add_argument('--student', type=str, choices=list_models(), default='mobilenet_v3_small')

    parser.add_argument('--dataset', type=Datasets, choices=list(Datasets), default=Datasets.Office)
    parser.add_argument('--target', type=str, default=['./datasets/office/dslr'], nargs='+')
    parser.add_argument('--test', type=str, default=['./datasets/office/dslr'], nargs='+')

    parser.add_argument('--lr', '--learning_rate', type=float, default=1e-3)
    parser.add_argument('--vaelr', '--vae_learning_rate', type=float, default=1e-3)
    parser.add_argument('--wd', '--weight_decay', type=float, default=1e-4)
    parser.add_argument('--vae_wd', type=float, default=1e-4)
    parser.add_argument('--epoch', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--log_dir', type=str, default='./model/')
    parser.add_argument('--postfix', type=str, default='')
    parser.add_argument('--save_checkpoint', default=True, action='store_true')

    parser.add_argument('--ablation', type=Ablation, choices=list(Ablation), default=Ablation.TRACE)
    parser.add_argument('--vfm', action='store_true',
                        help='Use 224x224 inputs (needed for CLIP / DINOv2 models) instead of 32x32.')

    # Kalman smoother used by the Phase-1 gradient surgery
    parser.add_argument('--q', type=float, default=1e-2, help='Kalman process noise')
    parser.add_argument('--r', type=float, default=1.0, help='Kalman measurement noise')

    subparsers = parser.add_subparsers(dest='cmd')

    # teacher
    t_parser = subparsers.add_parser('train_teacher')
    t_parser.add_argument('--t_epoch', type=int, default=200)
    t_parser.add_argument('--t_lr', '--t_learning_rate', type=float, default=1e-3)
    t_parser.add_argument('--t_wd', '--t_weight_decay', type=float, default=0)
    t_parser.add_argument('--t_data', type=str, default=['./datasets/office/amazon'], nargs='+')
    t_parser.add_argument('--t_mode', type=Mode, default=Mode.Split, choices=list(Mode))

    args = parser.parse_args()

    if args.cmd is None:
        args.log_dir = os.path.join(args.log_dir, f'{args.teacher}_to_{args.student}', args.postfix)

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    logger.addHandler(logging.FileHandler(f'{args.log_dir}/result.log', mode='w'))
    print_args(args)
    seed_everything(args.seed)

    loader_kwargs = {'batch_size': args.batch_size, 'num_workers': 8, 'pin_memory': True}
    setattr(args, 'loader_kwargs', loader_kwargs)
    setattr(args, 'num_classes', dataset_config[args.dataset].num_classes)
    metrics = Compose([Accuracy(), TopKAccuracy(3), TopKAccuracy(5)])

    if args.vfm:
        dataset_config[args.dataset].target_size = 224
    config = dataset_config[args.dataset]
    if args.cmd == 'train_teacher':
        setattr(args, 'model', args.teacher)
        if args.t_mode == Mode.AutoSplit:
            datasets, t_split = ConcatAndSplitDatasets(LoadImageFolders(args.t_data, args), DEFAULT_SPLIT)
            t_train_data, t_eval_data = datasets
            setattr(args, 'split', t_split)
        elif args.t_mode == Mode.Split:
            assert len(args.t_data) == 2, "Only accept train / val split here"
            t_train_data = ImageFolder(root=args.t_data[0],
                                       transform=get_transform(config.target_size, True, config.normalize))
            t_eval_data = ImageFolder(root=args.t_data[1],
                                      transform=get_transform(config.target_size, False, config.normalize))
        else:
            raise NotImplementedError
        logger.info(f'Start to train teacher {args.teacher} on {args.t_data}')
        logger.info(f'For better performance, use weights pretrained on ImageNet to initialize feature extractors.')

        teacher = get_pretrained_model(args.teacher, config.num_classes)
        t_dataloader = {
            'train': DataLoader(t_train_data, shuffle=True, **loader_kwargs),
            'eval': DataLoader(t_eval_data, shuffle=False, **loader_kwargs)
        }

        optimizer = optim.Adam(teacher.parameters(), lr=args.t_lr)
        run(teacher, criterion=CrossEntropy(), optimizer=optimizer,
            scheduler=ConstantLR(optimizer),
            eval_metrics=metrics, n_epochs=args.t_epoch, do_eval=True,
            save_best=best_metric,
            dataloader=t_dataloader, args=args)
    else:
        args.normalize = True
        setattr(args, 'model', args.student)

        if args.target == args.test:
            datasets, split = ConcatAndSplitDatasets(LoadImageFolders(args.target, args, False), DA_SPLIT)
            train_data, eval_data, test_data = datasets
        else:
            datasets, split = ConcatAndSplitDatasets(LoadImageFolders(args.target, args, False), DEFAULT_SPLIT)
            train_data, eval_data = datasets
            test_transform = get_transform(config.target_size, False, None)
            if args.dataset == Datasets.VisDA2017:
                test_data = ConcatDataset([CustomDataset(root_dir=d, transform=test_transform) for d in args.test])
            else:
                test_data = ConcatDataset([ImageFolder(root=d, transform=test_transform) for d in args.test])
        setattr(args, 'split', split)

        student = get_pretrained_model(args.student, config.num_classes)
        init_s_sd = deepcopy(student.state_dict())
        teacher = get_pretrained_model(args.teacher, config.num_classes, pt_path=args.teacher_dir)
        init_t_sd = deepcopy(teacher.state_dict())

        loader = {
            'eval': DataLoader(eval_data, shuffle=False, sampler=None, **loader_kwargs),
            'test': DataLoader(test_data, shuffle=False, sampler=None, **loader_kwargs),
        }
        loader['train'] = DataLoader(train_data, collate_fn=pad_last_batch, shuffle=True, **loader_kwargs)

        s_optimizer = optim.Adam(student.parameters(), lr=args.lr, weight_decay=args.wd)
        if uses_trace(args):
            # Feature sizes at the tapped layers, e.g. ResNet-34 512, MobileNetV3-Small 576 (32x32),
            # CLIP ViT-B/32 512, DINOv2 ViT-L/14 1024.
            args.t_dim = infer_feature_dim(teacher, args.teacher, config.target_size)
            args.s_dim = infer_feature_dim(student, args.student, config.target_size)
            logger.info(f'Feature dims: teacher={args.t_dim}, student={args.s_dim}')

            vae = BidirectionalVAE(input_dim=args.t_dim, hidden_dim=args.t_dim // 8,
                                   latent_dim=args.t_dim // 32).to('cuda')
            init_v_sd = deepcopy(vae.state_dict())
            vae_optimizer = optim.Adam(vae.parameters(), lr=args.vaelr, weight_decay=args.vae_wd)

        if args.ablation == Ablation.TRACE:
            logger.info(f'Teacher: {validate(teacher, criteria=metrics, loader=loader["test"], args=args)}')

            s_scheduler = ConstantLR(s_optimizer)
            v_scheduler = ConstantLR(vae_optimizer)

            results = run(student, vae=vae,
                          criterion=MultiLevelDistillLoss(),
                          vae_criterion=VAELoss(),
                          optimizer=s_optimizer,
                          vae_optimizer=vae_optimizer,
                          scheduler=s_scheduler,
                          v_scheduler=v_scheduler,
                          eval_metrics=metrics,
                          n_epochs=args.epoch,
                          dataloader=loader,
                          do_eval=True,
                          do_test=True,
                          save_best=best_metric,
                          args=args,
                          teacher=teacher)
        elif args.ablation == Ablation.NoKD:
            logger.info(f'Teacher: {validate(teacher, criteria=metrics, loader=loader["test"], args=args)}')
            results = run(student,
                          criterion=CrossEntropy(),
                          optimizer=s_optimizer,
                          scheduler=ConstantLR(s_optimizer),
                          eval_metrics=metrics,
                          n_epochs=args.epoch,
                          dataloader=loader,
                          do_eval=True,
                          do_test=True,
                          save_best=best_metric, args=args)
        elif args.ablation == Ablation.RawKD:
            logger.info(f'Teacher: {validate(teacher, criteria=metrics, loader=loader["test"], args=args)}')
            results = run(student,
                          criterion=DistillLoss(t=1),
                          optimizer=s_optimizer,
                          scheduler=ConstantLR(s_optimizer),
                          eval_metrics=metrics,
                          n_epochs=args.epoch,
                          dataloader=loader,
                          do_eval=True,
                          do_test=True,
                          save_best=best_metric,
                          args=args,
                          teacher=teacher)
        elif args.ablation == Ablation.HyperSearch:
            # Each (q, r) is trained from the same initial weights. The setting is selected on the
            # eval (validation) split; the test split is only reported.
            best_root = os.path.join(args.log_dir, "best_overall")
            Path(best_root).mkdir(parents=True, exist_ok=True)
            best_overall_path = os.path.join(best_root, f"{args.model}_ckpt.pt")
            best_eval = None

            rows = []
            for q in HYPER_SEARCH_Q:
                for r in HYPER_SEARCH_R:
                    args.q, args.r = q, r
                    logger.info(f'----------Hyper Setting: q={args.q},r={args.r}----------')
                    student.load_state_dict(init_s_sd)
                    vae.load_state_dict(init_v_sd)
                    teacher.load_state_dict(init_t_sd, strict=True)

                    s_optimizer = optim.Adam(student.parameters(), lr=args.lr, weight_decay=args.wd)
                    vae_optimizer = optim.Adam(vae.parameters(), lr=args.vaelr, weight_decay=args.vae_wd)

                    s_scheduler = ConstantLR(s_optimizer)
                    v_scheduler = ConstantLR(vae_optimizer)

                    combo_tag = f"q={args.q}_r={args.r}"
                    old_log_dir = args.log_dir
                    combo_dir = os.path.join(old_log_dir, "hs", combo_tag)
                    Path(combo_dir).mkdir(parents=True, exist_ok=True)
                    args.log_dir = combo_dir

                    results = run(student, vae=vae,
                                  criterion=MultiLevelDistillLoss(),
                                  vae_criterion=VAELoss(),
                                  optimizer=s_optimizer,
                                  vae_optimizer=vae_optimizer,
                                  scheduler=s_scheduler,
                                  v_scheduler=v_scheduler,
                                  eval_metrics=metrics,
                                  n_epochs=args.epoch,
                                  dataloader=loader,
                                  do_eval=True,
                                  do_test=True,
                                  save_best=best_metric,
                                  args=args,
                                  teacher=teacher)

                    args.log_dir = old_log_dir

                    rows.append({
                        "q": float(f"{q:.6g}"),
                        "r": float(f"{r:.6g}"),
                        "eval": results["eval"],
                        "test": results["test"],
                    })

                    ckpt_src = os.path.join(combo_dir, f"{args.model}_ckpt.pt")
                    if best_metric(results["eval"], best_eval) and os.path.exists(ckpt_src):
                        best_eval = results["eval"]
                        shutil.copyfile(ckpt_src, best_overall_path)
                        with open(os.path.join(best_root, "best.json"), "w") as f:
                            json.dump({"q": args.q, "r": args.r, "selected_by": "eval",
                                       "eval": results["eval"], "test": results["test"]}, f, indent=2)

            def to_py(o):
                if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
                if isinstance(o, list): return [to_py(v) for v in o]
                if isinstance(o, (np.generic,)): return o.item()
                return o

            out_path = os.path.join(args.log_dir, 'hyper_search.json')
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(to_py(rows), f, ensure_ascii=False, indent=2)
        save_results(results['train'], os.path.join(args.log_dir, 'train.csv'))


if __name__ == '__main__':
    main()
