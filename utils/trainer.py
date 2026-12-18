import os
from argparse import Namespace
from collections import deque
from collections.abc import Iterable
from enum import Enum
from typing import Optional, Dict, Union, Tuple, Any, Callable, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torchvision.transforms.functional import normalize
from tqdm import tqdm

from datasets.config import dataset_config
from utils import util
from utils.criteria import Metric, Compose
from utils.logger import logger


class Ablation(Enum):
    NoAblation = 'no_ablation'
    NoKD = 'nokd'
    RawKD = 'rawkd'
    HyperSearch = 'hyper_search'
    TRACE = 'TRACE'


class Mode(Enum):
    Torch = 'torch'
    AutoSplit = 'auto_split'
    Split = 'split'


def uses_trace(args: Namespace) -> bool:
    return args.ablation in (Ablation.TRACE, Ablation.HyperSearch)


def set_eval(models: List[Optional[nn.Module]], device: str):
    for model in models:
        if model is not None:
            model.to(device)
            model.eval()


def set_train(models: List[Optional[nn.Module]], device: str):
    for model in models:
        if model is not None:
            model.to(device)
            model.train()


def set_requires_grad(module: nn.Module, flag: bool):
    for p in module.parameters():
        p.requires_grad = flag


def get_classifier(model: nn.Module) -> nn.Module:
    """Classification head that maps the tapped feature to logits.

    `head` for the CLIP/DINOv2 wrappers in `models`, `fc` for ResNet/ShuffleNet,
    `classifier` for MobileNet/EfficientNet.
    """
    for attr in ('head', 'fc', 'classifier'):
        head = getattr(model, attr, None)
        if isinstance(head, nn.Module):
            return head
    raise AttributeError(f'{model.__class__.__name__} has no `head`, `fc` or `classifier` module.')


class Align(nn.Module):
    """Bias-free linear projection between feature spaces (A_{S->T} and A_{T->S})."""

    def __init__(self, from_, to_):
        super(Align, self).__init__()
        self.linear = nn.Linear(from_, to_, bias=False)

    def forward(self, x):
        return self.linear(x)


def train(epoch: int, model: nn.Module, criterion: Metric, optimizer: Optimizer,
          scheduler: Any,
          loader: DataLoader,
          eval_metrics: Optional[Metric] = None,
          teacher: Optional[nn.Module] = None,
          args: Optional[Namespace] = None, device: str = 'cuda:0', show_progress: bool = True) -> Dict:
    """One epoch of plain training (teacher training, `nokd`) or vanilla KD (`rawkd`)."""
    config = dataset_config[args.dataset]

    set_train([model], device)
    set_eval([teacher], device)

    if show_progress:
        loader = tqdm(loader, total=len(loader))

    criterion.reset()
    if eval_metrics is not None:
        eval_metrics.reset()

    tot_loss = 0

    with torch.set_grad_enabled(True):
        for batch_idx, batch in enumerate(loader):
            batch = tuple(t.to(device) for t in batch)
            x = batch[0]
            y = batch[1]

            if teacher is not None:
                if hasattr(args, 'normalize') and args.normalize:
                    x = normalize(x, *config.normalize)
                outputs = model(x)
                t_outputs = teacher(x)

                loss = criterion.update(outputs, y, t_outputs=t_outputs).get_results()
                if eval_metrics is not None:
                    with torch.no_grad():
                        eval_metrics.update(outputs, y, t_outputs=t_outputs)
            else:
                if hasattr(args, 'normalize') and args.normalize:
                    x = normalize(x, *config.normalize)
                outputs = model(x)
                loss = criterion.update(outputs, y).get_results()
                if eval_metrics is not None:
                    with torch.no_grad():
                        eval_metrics.update(outputs, y)

            tot_loss += loss.detach().cpu().numpy()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            criterion.reset()

            if show_progress:
                loader.set_description('epoch: {:04} loss = {:8.3f} {}'.format(epoch, tot_loss, eval_metrics))
    return {
        'epoch': epoch,
        'loss': tot_loss,
        **eval_metrics.get_results()
    } if eval_metrics is not None else {
        'epoch': epoch,
        'loss': tot_loss
    }


def train_trace(epoch: int, model: nn.Module, vae: nn.Module, s2talign: nn.Module, t2salign: nn.Module,
                criterion: Metric, optimizer: Optimizer,
                scheduler: Any,
                loader: DataLoader,
                teacher: nn.Module,
                eval_metrics: Optional[Metric] = None,
                args: Optional[Namespace] = None, device: str = 'cuda', show_progress: bool = True) -> Dict:
    """Phase 2: train the student and the projections A_{S->T}, A_{T->S} with the VAE and teacher frozen."""
    config = dataset_config[args.dataset]
    set_train([model], device)
    set_eval([teacher, vae], device)

    if show_progress:
        loader = tqdm(loader, total=len(loader))

    criterion.reset()
    if eval_metrics is not None:
        eval_metrics.reset()

    tot_loss = 0
    teacher.zero_grad()
    set_requires_grad(teacher, False)
    # The VAE is frozen in Phase 2. Gradients still flow through it to A_{S->T}.
    set_requires_grad(vae, False)

    t_head = get_classifier(teacher)
    s_head = get_classifier(model)

    with torch.set_grad_enabled(True):
        for batch_idx, batch in enumerate(loader):
            batch = tuple(t.to(device) for t in batch)
            x = batch[0]
            y = batch[1]

            tap_t = util.FeatureTap(teacher, model_name=args.teacher)
            tap_s = util.FeatureTap(model, model_name=args.model)

            if getattr(args, "normalize", False):
                x = normalize(x, *config.normalize)

            outputs = model(x)
            t_outputs = teacher(x)

            t_feat = tap_t.pop()
            s_feat = tap_s.pop()
            tap_t.close(); tap_s.close()

            s2t_feat = s2talign(s_feat)

            t_feat_hat, _, _ = vae(t_feat)
            s2t_feat_hat, _, _ = vae(s2t_feat)

            t2t_logits = t_head(t_feat_hat)
            s2s_logits = s_head(t2salign(s2t_feat_hat))

            loss = criterion.update(outputs, y, t_outputs=t_outputs, t2t_logits=t2t_logits, s2s_logits=s2s_logits,
                                    t_hat=t_feat_hat, s_hat=s2t_feat_hat).get_results()

            if eval_metrics is not None:
                with torch.no_grad():
                    eval_metrics.update(outputs, y, t_outputs=t_outputs)

            tot_loss += loss.detach().cpu().numpy()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            criterion.reset()

            if show_progress:
                loader.set_description('[Phase 2] epoch: {:04} loss = {:8.3f} {}'.format(epoch, tot_loss, eval_metrics))
    return {
        'epoch': epoch,
        'loss': tot_loss,
        **eval_metrics.get_results()
    } if eval_metrics is not None else {'epoch': epoch, 'loss': tot_loss}


def unflatten_to_model_params(vec, shapes, param_list):
    idx = 0
    for shape, param in zip(shapes, param_list):
        if shape is None:
            param.grad = None
            continue
        size = 1
        for dim in shape:
            size *= dim
        param.grad = vec[idx:idx+size].view(shape).clone()
        idx += size


def compute_cosine_similarity(vec1: torch.Tensor, vec2: torch.Tensor) -> float:
    eps = 1e-12
    dot = torch.dot(vec1, vec2)
    norm1 = torch.norm(vec1) + eps
    norm2 = torch.norm(vec2) + eps
    return (dot / (norm1 * norm2))


class AdaptiveConflictChecker:
    def __init__(self,
                 window: int = 100,
                 lambda_sigma: float = 1.0,
                 init_threshold: float = 0.25,
                 final_threshold: float = 0.10,
                 total_epochs: int = 100):
        self.window = deque(maxlen=window)
        self.lambda_sigma = lambda_sigma
        self.init_threshold = init_threshold
        self.final_threshold = final_threshold
        self.total_epochs = max(total_epochs, 1)

    def update(self, cos_value: float):
        self.window.append(float(cos_value))

    def _epoch_scheduled_threshold(self, epoch: int) -> float:
        progress = min(max(epoch / max(self.total_epochs - 1, 1), 0.0), 1.0)
        return self.init_threshold * (1 - progress) + self.final_threshold * progress

    def threshold(self, epoch: int) -> float:
        if len(self.window):
            mu = float(np.mean(self.window))
            sigma = float(np.std(self.window))
            stats_thr = mu - self.lambda_sigma * sigma
        else:
            stats_thr = self.init_threshold
        sched_thr = self._epoch_scheduled_threshold(epoch)
        return min(stats_thr, sched_thr)

    def is_conflict(self, cos_value: float, epoch: int) -> bool:
        return cos_value < self.threshold(epoch)


def adaptive_grad_clip(
    parameters: Iterable[nn.Parameter],
    clipping_coeff: float = 0.01,
    eps: float = 1e-4,
) -> None:
    with torch.no_grad():
        for p in parameters:
            if p.grad is None:
                continue
            param_norm = torch.norm(p.detach())
            grad_norm = torch.norm(p.grad)
            max_norm = clipping_coeff * max(param_norm, eps)
            if grad_norm > max_norm:
                p.grad.mul_(max_norm / (grad_norm + 1e-6))


def steer_toward_slerp(vec, target_dir, alpha: float, eps: float = 1e-8):
    u = F.normalize(vec, dim=0, eps=eps)
    t = F.normalize(target_dir, dim=0, eps=eps)

    dot = torch.clamp(torch.dot(u, t), -1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)
    s = torch.sin(theta)

    if float(s) < eps:
        dir_ = F.normalize((1 - alpha) * u + alpha * t, dim=0, eps=eps)
    else:
        dir_ = (torch.sin((1 - alpha) * theta) / s) * u + (torch.sin(alpha * theta) / s) * t

    return vec.norm() * dir_


def vae_train(
    epoch: int,
    model: nn.Module,
    vae: nn.Module,
    s2talign: nn.Module,
    criterion: Any,
    optimizer: Optimizer,
    scheduler: Any,
    loader: DataLoader,
    checker: AdaptiveConflictChecker,
    teacher: nn.Module,
    args: Optional[Namespace] = None,
    device: str = "cuda:0",
    show_progress: bool = True,
) -> Dict:
    """Phase 1: train the VAE with gradient surgery while the student, teacher and A_{S->T} are frozen.

    `s2talign` is the same projection A_{S->T} that Phase 2 trains; here it is only applied, never updated.
    """
    set_train([vae], device)
    set_eval([model, teacher], device)
    set_requires_grad(vae, True)

    if show_progress:
        loader = tqdm(loader, total=len(loader))

    criterion.reset()
    tot_loss = 0.0

    # One Kalman smoother per VAE parameter tensor, created on its first conflict; reset every epoch.
    smoothers: Dict[str, util.KalmanSmoother] = {}

    skip_threshold = 0.001
    conflict_cnt = 0
    p_cnt = 0

    all_named_params = list(vae.named_parameters())
    all_params = [p for _, p in all_named_params]
    all_shapes = [p.shape for p in all_params]

    with torch.set_grad_enabled(True):
        for batch_idx, batch in enumerate(loader):

            x, y = (t.to(device) for t in batch[:2])

            tap_t = util.FeatureTap(teacher, model_name=args.teacher)
            tap_s = util.FeatureTap(model, model_name=args.model)

            if getattr(args, "normalize", False):
                x = normalize(x, *dataset_config[args.dataset].normalize)

            with torch.no_grad():
                _ = model(x)
                _ = teacher(x)

            t_feat = tap_t.pop().detach()
            s_feat = tap_s.pop().detach()
            tap_t.close()
            tap_s.close()

            z_t, t_hat, t_mu, t_logvar = vae(t_feat, z_out=True)
            with torch.no_grad():
                s2t_feat = s2talign(s_feat)  # A_{S->T} is fixed in Phase 1
            z_s, s2t_hat, s_mu, s_logvar = vae(s2t_feat, z_out=True)

            reg_loss = util.coral_distance(s2t_hat, t_hat)

            T_recon, T_kl = criterion.update(t_feat, t_hat, t_mu, t_logvar)
            S_recon, S_kl = criterion.update(s2t_feat, s2t_hat, s_mu, s_logvar)

            gT_recon = torch.autograd.grad(T_recon, all_params, retain_graph=True, allow_unused=True)
            gS_recon = torch.autograd.grad(S_recon, all_params, retain_graph=True, allow_unused=True)
            gT_kl = torch.autograd.grad(T_kl, all_params, retain_graph=True, allow_unused=True)
            gS_kl = torch.autograd.grad(S_kl, all_params, retain_graph=True, allow_unused=True)
            gReg_all = torch.autograd.grad(reg_loss, all_params, retain_graph=True, allow_unused=True)

            final_slices = []
            for (name, p), gTr, gSr, gTk, gSk, gR in zip(all_named_params, gT_recon, gS_recon, gT_kl, gS_kl, gReg_all):
                vR = torch.zeros_like(p).view(-1) if gR is None else gR.view(-1)
                vTr = torch.zeros_like(p).view(-1) if gTr is None else gTr.view(-1)
                vSr = torch.zeros_like(p).view(-1) if gSr is None else gSr.view(-1)
                vTk = torch.zeros_like(p).view(-1) if gTk is None else gTk.view(-1)
                vSk = torch.zeros_like(p).view(-1) if gSk is None else gSk.view(-1)

                cos_before = compute_cosine_similarity(vTr, vSr)
                checker.update(cos_before)

                n_surg = True
                eps = 1e-8
                if vSr.norm() < eps or vTr.norm() < eps:
                    n_surg = False
                do_surg = (checker.is_conflict(cos_before, epoch) and abs(cos_before) >= skip_threshold and cos_before < 0 and n_surg)

                if do_surg:
                    conflict_cnt += 1

                    eR = F.normalize(vR, dim=0)

                    if name not in smoothers:
                        smoothers[name] = util.get_online_smoother(shape=eR.shape, device=eR.device, dtype=eR.dtype,
                                                                   q=args.q, r=args.r)
                    smoother = smoothers[name]

                    eR_hist = smoother.value()
                    if eR_hist is not None:
                        eR_hist = F.normalize(eR_hist, dim=0)

                    u1 = eR
                    have_plane = False
                    if eR_hist is not None:
                        v2 = eR_hist - torch.dot(eR_hist, u1) * u1
                        if v2.norm() > 1e-8:
                            u2 = v2 / (v2.norm() + 1e-8)
                            have_plane = True
                        else:
                            u2 = None
                    else:
                        u2 = None

                    smoother.update(eR)

                    def project_to_plane(v, p_cnt):
                        comp1 = torch.dot(v, u1) * u1
                        if have_plane:
                            p_cnt += 1
                            comp2 = torch.dot(v, u2) * u2
                            return comp1 + comp2, p_cnt
                        else:
                            return comp1, p_cnt

                    pS, p_cnt = project_to_plane(vSr, p_cnt)
                    pT, p_cnt = project_to_plane(vTr, p_cnt)

                    c_mid = 0.5 * (pS + pT)
                    c_vec = F.normalize(c_mid, dim=0)

                    alpha = min(max(abs(float(cos_before)), 0.0), 1.0)
                    vS_c = steer_toward_slerp(vSr, c_vec, alpha)
                    vT_c = steer_toward_slerp(vTr, c_vec, alpha)

                    final = vT_c + vS_c + vTk + vSk
                else:
                    final = vTr + vSr + vTk + vSk

                final_slices.append(final)

            final_vec = torch.cat(final_slices) if final_slices else torch.tensor([], device=device)
            unflatten_to_model_params(final_vec, all_shapes, all_params)

            adaptive_grad_clip(list(vae.parameters()))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            with torch.no_grad():
                tot_loss += float(T_recon + T_kl) + float(S_recon + S_kl)

            if show_progress:
                loader.set_description(f"[Phase 1] epoch: {epoch:04} VAE loss = {tot_loss:8.3f}")

    return {"vae_loss": tot_loss, 'conflict': conflict_cnt, 'plane_cnt': int(p_cnt / 2)}


def validate(model: nn.Module, criteria: Metric, loader: DataLoader,
             teacher: Optional[nn.Module] = None,
             args: Optional[Namespace] = None, device: str = 'cuda:0', show_progress: bool = True,
             return_results: bool = False) -> Union[Metric, Tuple[Metric, Tensor]]:
    set_eval([model, teacher], device)

    if show_progress:
        loader = tqdm(loader, total=len(loader))
    config = dataset_config[args.dataset]

    criteria.reset()
    results = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch = tuple(t.to(device) for t in batch)
            x = batch[0]
            if hasattr(args, 'normalize') and args.normalize:
                x = normalize(x, *config.normalize)
            y = batch[1]

            outputs = model(x)
            criteria.update(outputs, y)
            results.append(outputs)

        results = torch.cat(results).to(device).softmax(dim=-1)
        return (criteria, results) if return_results else criteria


def run(model: nn.Module, criterion: Metric, optimizer: Optimizer,
        scheduler: Any,
        n_epochs: int, dataloader: Dict[str, DataLoader],
        vae: nn.Module = None, vae_criterion: Metric = None, vae_optimizer: Optimizer = None, v_scheduler: Any = None,
        eval_metrics: Optional[Metric] = None,
        do_train: bool = True, do_eval: bool = False, do_test: bool = False,
        teacher: Optional[nn.Module] = None,
        save_best: Callable[[Any, Any], bool] = None,
        args: Optional[Namespace] = None, device: str = 'cuda:0') -> Dict:
    """Train for `n_epochs`, keep the checkpoint that is best on the eval split, then evaluate it.

    The returned dict holds `train` (per-epoch logs) and, with `do_test`, `eval` and `test`:
    the eval-split and test-split metrics of the selected checkpoint.
    """
    assert (('train' in dataloader.keys()) or not do_train) and \
           (('eval' in dataloader.keys()) or not do_eval) and \
           (('test' in dataloader.keys()) or not do_test) and \
           (do_train or do_eval or do_test)
    stat_ckpt_name = f'{model.__class__.__name__.lower()}_stat_ckpt.pt'
    if do_eval and not isinstance(eval_metrics, Compose):
        eval_metrics = Compose([eval_metrics])

    train_results = []
    train_loader = dataloader['train']
    best_result = None
    res = {}

    if uses_trace(args):
        # A_{S->T} and A_{T->S}: trained in Phase 2; A_{S->T} is also applied (frozen) in Phase 1.
        s2talign = Align(args.s_dim, args.t_dim).to(device)
        t2salign = Align(args.t_dim, args.s_dim).to(device)
        # Not used in any forward pass and never receive gradients (so the optimizer skips them).
        # They are kept, in this order, because their initialization draws random numbers: removing
        # them would change the random-number sequence of the experiments for a given seed.
        s2talign_vae = Align(args.s_dim, args.t_dim).to(device)
        align = Align(args.t_dim * 2, args.t_dim).to(device)
        align2 = Align(args.t_dim * 2, args.t_dim).to(device)

        def _add_if_new(opt, module: nn.Module):
            existing = {p for g in opt.param_groups for p in g['params']}
            new_params = [p for p in module.parameters() if p not in existing]
            if new_params:
                opt.add_param_group({'params': new_params})
        _add_if_new(optimizer, s2talign)
        _add_if_new(optimizer, t2salign)
        _add_if_new(optimizer, align)
        _add_if_new(optimizer, align2)
        _add_if_new(vae_optimizer, s2talign_vae)

        checker = AdaptiveConflictChecker(window=100, lambda_sigma=1.0, init_threshold=0.25,
                                          final_threshold=0.10, total_epochs=n_epochs)

    for epoch in range(n_epochs):
        if do_train:
            if uses_trace(args):
                vae_result = vae_train(epoch=epoch, model=model, vae=vae, s2talign=s2talign,
                                       criterion=vae_criterion, optimizer=vae_optimizer, scheduler=v_scheduler,
                                       loader=train_loader, checker=checker, teacher=teacher,
                                       args=args, device=device)
                student_result = train_trace(epoch=epoch, model=model, vae=vae, s2talign=s2talign, t2salign=t2salign,
                                             criterion=criterion, optimizer=optimizer, scheduler=scheduler,
                                             loader=train_loader, teacher=teacher, eval_metrics=eval_metrics,
                                             args=args, device=device)
                results = {**student_result, **vae_result}
            else:
                results = train(epoch=epoch, model=model, criterion=criterion, optimizer=optimizer, loader=train_loader,
                                eval_metrics=eval_metrics, args=args, device=device, scheduler=scheduler,
                                teacher=teacher)
            train_results.append(results)
        if do_eval:
            eval_metrics = validate(model=model, criteria=eval_metrics, loader=dataloader['eval'], args=args,
                                    device=device, show_progress=False,
                                    teacher=teacher,
                                    return_results=False)
            logger.info(f'Eval [{epoch}/{n_epochs}]:{eval_metrics}')

        if args.save_checkpoint:
            result = eval_metrics.get_results() if do_eval else train_results[-1]['loss']
            if save_best is None or save_best(result, best_result):
                if save_best:
                    logger.info(f'Best is saved at epoch {epoch}')
                best_result = result
                res = {
                    'epoch': epoch,
                    'optim': optimizer.state_dict(),
                    'sched': scheduler.state_dict(),
                    'metrics': eval_metrics.get_results() if eval_metrics is not None else '',
                    'state_dict': model.state_dict(),
                }
                if hasattr(args, 'split'):
                    res['split'] = args.split
                torch.save(res, os.path.join(args.log_dir, stat_ckpt_name))
                torch.save(model.state_dict(), os.path.join(args.log_dir, f'{args.model}_ckpt.pt'))

    res['train'] = train_results
    if args.save_checkpoint and n_epochs > 0:
        model.load_state_dict(torch.load(os.path.join(args.log_dir, f'{args.model}_ckpt.pt')))
    if do_test:
        eval_metrics = validate(model=model, criteria=eval_metrics, loader=dataloader['eval'], args=args,
                                device=device, show_progress=False,
                                teacher=teacher,
                                return_results=False)
        logger.info(f'Eval [best]:{eval_metrics}')
        res['eval'] = eval_metrics.get_results()
        eval_metrics, results = validate(model=model, criteria=eval_metrics, loader=dataloader['test'],
                                         args=args,
                                         teacher=teacher,
                                         device=device, show_progress=False,
                                         return_results=True)
        logger.info(f'Test:{eval_metrics}')
        res['test'] = eval_metrics.get_results()
        results = results.clone().detach().cpu().numpy()

        with open(os.path.join(args.log_dir, 'results.txt'), 'w') as f:
            for i in range(results.shape[0]):
                print(results[i], file=f)
    try:
        ckpt = torch.load(os.path.join(args.log_dir, stat_ckpt_name))
        ckpt['epoch'] = n_epochs
        torch.save(ckpt, os.path.join(args.log_dir, stat_ckpt_name))
    except FileNotFoundError:
        pass
    return res
