from abc import ABC, abstractmethod
from typing import Any, Dict, List

import torch
from torch import nn, Tensor
from torch.nn import functional as F


class Metric(ABC):
    @staticmethod
    def kl_div(predictions: Tensor, target: Tensor, t: float = 1.0, reduction: str = 'sum'):
        """KL(softmax(target / t) || softmax(predictions / t)) * t^2.

        `F.kl_div(log q, p)` computes KL(p || q), so the target (teacher-side) distribution comes first,
        as in standard KD. Used by both TRACE (`MultiLevelDistillLoss`) and the RawKD baseline.
        """
        return F.kl_div(F.log_softmax(predictions / t, dim=-1), (target / t).softmax(dim=-1).clip(min=1e-8),
                        reduction=reduction) * (t * t)

    def __init__(self):
        self._name = 'Metric'
        self._loss = 0
        self._cnt = 0

    @abstractmethod
    def update(self, predictions: Tensor, target: Tensor, **kwargs) -> 'Metric':
        raise NotImplementedError()

    def get_results(self) -> Any:
        return self._loss / self._cnt if self._cnt != 0 else 0

    def reset(self):
        self._loss = 0
        self._cnt = 0

    def __str__(self):
        return f'{self.name} = {self.get_results():.3f}'

    @property
    def name(self):
        return self._name


class Accuracy(Metric):
    def __init__(self):
        super().__init__()
        self._name = 'Acc'
        self._correct = 0
        self._cnt = 0

    def update(self, predictions: Tensor, target: Tensor, **kwargs) -> 'Metric':
        predictions = predictions.softmax(dim=-1).argmax(dim=-1)
        self._cnt += target.shape[0]
        self._correct += (predictions.long() == target.long()).sum()
        return self

    def get_results(self) -> float:
        return (self._correct / self._cnt).item() if self._cnt != 0 else 0

    def reset(self):
        self._cnt = 0
        self._correct = 0


class TopKAccuracy(Accuracy):
    def __init__(self, k: int):
        super().__init__()
        self._name = f'Acc@{k}'
        self._correct = 0
        self._cnt = 0
        self._k = k

    def update(self, predictions: Tensor, target: Tensor, **kwargs) -> 'Metric':
        predictions = predictions.softmax(dim=-1)
        predictions = torch.topk(predictions, k=self._k).indices
        self._cnt += target.shape[0]
        for i in range(self._k):
            self._correct += (predictions[:, i].long() == target.long()).sum()
        return self


class CrossEntropy(Metric):
    def __init__(self):
        super().__init__()
        self._name = 'CE'
        self._ce = nn.CrossEntropyLoss(reduction='sum')
        self._loss = 0
        self._cnt = 0

    def update(self, predictions: Tensor, target: Tensor, **kwargs) -> 'Metric':
        self._cnt += predictions.shape[0]
        self._loss += self._ce(predictions, target)
        return self


class DistillLoss(Metric):
    """Vanilla KD baseline: u * CE + (1 - u) * KL(teacher || student)."""

    def __init__(self, t: float = 1.0):
        super().__init__()
        self._name = 'DistillLoss'
        self._ce = nn.CrossEntropyLoss(reduction='none')
        self._loss = 0
        self._t = t
        self._cnt = 0

    def update(self, predictions: Tensor, target: Tensor, **kwargs) -> 'Metric':
        self._cnt += predictions.shape[0]
        t_outputs = kwargs['t_outputs']
        u = kwargs.get('u', 0.5)
        self._loss += (u * self._ce(predictions, target) +
                       (1 - u) * self.kl_div(predictions, t_outputs, self._t, 'none').sum(dim=-1)).sum()
        return self


class MultiLevelDistillLoss(Metric):
    """Phase-2 student objective: CE + mean of three KL(teacher || student) terms."""

    def __init__(self):
        super().__init__()
        self._name = 'MultiLevelDistillLoss'
        self._ce = nn.CrossEntropyLoss(reduction='none')
        self._loss = 0
        self._t = 1.0
        self._cnt = 0

    def update(self, predictions: Tensor, target: Tensor, **kwargs) -> 'Metric':
        self._cnt += predictions.shape[0]
        t_outputs = kwargs['t_outputs']    # teacher logits
        t2t_logits = kwargs['t2t_logits']  # teacher head applied to the VAE reconstruction of the teacher feature
        s2s_logits = kwargs['s2s_logits']  # student head applied to the VAE reconstruction of the projected student feature
        s_hat = kwargs['s_hat']            # VAE reconstruction of the projected student feature
        t_hat = kwargs['t_hat']            # VAE reconstruction of the teacher feature

        ce = self._ce(predictions, target).sum()

        # kl_div(student, teacher) = KL(teacher || student)
        kl1 = (self.kl_div(predictions, t2t_logits, self._t, 'none').sum(dim=-1)).sum()
        kl2 = (self.kl_div(s_hat, t_hat, self._t, 'none').sum(dim=-1)).sum()
        kl3 = (self.kl_div(s2s_logits, t_outputs, self._t, 'none').sum(dim=-1)).sum()
        kl = (kl1 + kl2 + kl3)/3

        self._loss += ce + kl
        return self


class VAELoss(Metric):
    """Phase-1 VAE objective. `update` returns the per-sample (reconstruction, KL) terms."""

    def __init__(self):
        super().__init__()
        self._name = 'VAELoss'
        self._loss = 0
        self._cnt = 0

    def update(self, x: Tensor, x_hat: Tensor, mu: Tensor, logvar: Tensor):
        n = x.shape[0]
        recon_loss = F.mse_loss(x_hat, x, reduction='none').mean(-1).sum()
        kl_loss = -0.5 * torch.sum(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

        self._cnt += n
        self._loss += (recon_loss + kl_loss).detach()  # bookkeeping only; do not keep the autograd graph alive
        return recon_loss / n, kl_loss / n


class Compose(Metric):
    def __init__(self, metric: List[Metric] = []):
        super().__init__()
        self._list = metric
        self.reset()

    def __getitem__(self, index: int) -> Metric:
        return self._list[index]

    def update(self, predictions: Tensor, target: Tensor, **kwargs) -> 'Metric':
        for metric in self._list:
            metric.update(predictions, target, **kwargs)
        return self

    def get_results(self) -> Dict[str, float]:
        return {
            metric.name: metric.get_results() for metric in self._list
        }

    def reset(self):
        for metric in self._list:
            metric.reset()

    @staticmethod
    def compose(metrics: List[Metric]) -> 'Compose':
        _list = []
        for metric in metrics:
            if isinstance(metric, Compose):
                _list += metric._list
            else:
                _list.append(metric)
        return Compose(_list)

    def __str__(self):
        return ' '.join([metric.__str__() for metric in self._list])
