"""ArcFace, AdaFace, MagFace, and BatchHardTripletLoss implementations in PyTorch."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class ArcFaceLoss(nn.Module):
    """ArcFace Loss (Additive Angular Margin Loss) for deep face recognition."""

    def __init__(self, embedding_size: int, num_classes: int, s: float = 64.0, m: float = 0.50):
        super().__init__()
        self.embedding_size = embedding_size
        self.num_classes = num_classes
        self.s = s
        self.m = m
        self.weight = Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m
        self.eps = 1e-7

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # 1. Normalize L2 both embeddings and weight
        norm_embeddings = F.normalize(embeddings, p=2, dim=1)
        norm_weight = F.normalize(self.weight, p=2, dim=1)

        # 2. Calculate cosine similarity
        cosine = F.linear(norm_embeddings, norm_weight)
        cosine = torch.clamp(cosine, -1.0 + self.eps, 1.0 - self.eps)

        # 3. Calculate sine from cosine
        sine = torch.sqrt(torch.clamp(1.0 - torch.pow(cosine, 2), min=self.eps))

        # cos(theta + m) = cos(theta) * cos(m) - sin(theta) * sin(m)
        phi = cosine * self.cos_m - sine * self.sin_m

        # Monotonic fallback for theta + m > pi (easy_margin=False requirement)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # One-hot encoding of labels
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        # Apply margin only to target classes
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s

        return F.cross_entropy(output, labels)


class AdaFaceLoss(nn.Module):
    """AdaFace Loss (Quality Adaptive Margin Loss) for deep face recognition."""

    def __init__(self, embedding_size: int, num_classes: int, m: float = 0.4, h: float = 0.333, s: float = 64.0, t_alpha: float = 0.01):
        super().__init__()
        self.embedding_size = embedding_size
        self.num_classes = num_classes
        self.m = m
        self.h = h
        self.s = s
        self.t_alpha = t_alpha

        self.weight = Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

        self.register_buffer("batch_mean", torch.tensor(20.0))
        self.register_buffer("batch_std", torch.tensor(2.0))
        self.eps = 1e-7

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        raw_norm = torch.norm(embeddings, p=2, dim=1, keepdim=True)
        norms = raw_norm.clamp(0.001, 100.0)

        if self.training:
            with torch.no_grad():
                cur_mean = norms.mean().detach()
                cur_std = norms.std().detach()
                self.batch_mean.mul_(1.0 - self.t_alpha).add_(cur_mean * self.t_alpha)
                self.batch_std.mul_(1.0 - self.t_alpha).add_(cur_std * self.t_alpha)

        margin_scaler = ((norms - self.batch_mean) / (self.batch_std + 1e-3)) * self.h
        margin_scaler = torch.clamp(margin_scaler, -1.0, 1.0).detach()

        norm_embeddings = embeddings / raw_norm.clamp(min=self.eps)
        norm_weight = F.normalize(self.weight, p=2, dim=1)

        cosine = F.linear(norm_embeddings, norm_weight)
        cosine = torch.clamp(cosine, -1.0 + self.eps, 1.0 - self.eps)

        g_angle = -self.m * margin_scaler
        g_add = self.m + (self.m * margin_scaler)

        theta = torch.acos(cosine)
        phi = torch.cos(theta + g_angle) - g_add

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s

        return F.cross_entropy(output, labels)


class MagFaceLoss(nn.Module):
    """MagFace Loss (Magnitude-Aware Embedding Loss) for deep face recognition."""

    def __init__(
        self,
        embedding_size: int,
        num_classes: int,
        s: float = 64.0,
        l_a: float = 10.0,
        u_a: float = 110.0,
        l_margin: float = 0.45,
        u_margin: float = 0.8,
        lambda_g: float = 20.0,
    ):
        super().__init__()
        self.embedding_size = embedding_size
        self.num_classes = num_classes
        self.s = s
        self.l_a = l_a
        self.u_a = u_a
        self.l_margin = l_margin
        self.u_margin = u_margin
        self.lambda_g = lambda_g

        self.weight = Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)
        self.eps = 1e-7

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        raw_norm = torch.norm(embeddings, p=2, dim=1, keepdim=True)
        norm_embeddings = embeddings / raw_norm.clamp(min=self.eps)
        x_norm = raw_norm.clamp(self.l_a, self.u_a)

        margin = self.l_margin + (self.u_margin - self.l_margin) * (x_norm - self.l_a) / (self.u_a - self.l_a)

        norm_weight = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(norm_embeddings, norm_weight)
        cosine = torch.clamp(cosine, -1.0 + self.eps, 1.0 - self.eps)

        cos_m = torch.cos(margin)
        sin_m = torch.sin(margin)
        th = torch.cos(math.pi - margin)
        mm = torch.sin(math.pi - margin) * margin

        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=self.eps))
        phi = cosine * cos_m - sine * sin_m
        phi = torch.where(cosine > th, phi, cosine - mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        ce_loss = F.cross_entropy(output, labels)

        loss_g = (1.0 / (self.u_a ** 2)) * x_norm + (1.0 / x_norm)
        return ce_loss + self.lambda_g * loss_g.mean()


class BatchHardTripletLoss(nn.Module):
    """Batch Hard Triplet Loss operating directly on L2-normalized batch embeddings."""

    def __init__(self, margin: float = 0.3, use_cosine: bool = True):
        super().__init__()
        self.margin = margin
        self.use_cosine = use_cosine

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        embeddings = F.normalize(embeddings, p=2, dim=1)

        if self.use_cosine:
            sim_matrix = torch.mm(embeddings, embeddings.t())
            dist_matrix = 1.0 - sim_matrix
        else:
            dot_product = torch.mm(embeddings, embeddings.t())
            square_norm = torch.diag(dot_product).unsqueeze(0)
            dist_matrix = square_norm + square_norm.t() - 2.0 * dot_product
            dist_matrix = torch.clamp(dist_matrix, min=1.0e-12).sqrt()

        labels = labels.view(-1, 1)
        mask_same = torch.eq(labels, labels.t())
        mask_diff = ~mask_same

        identity_mask = torch.eye(labels.size(0), device=embeddings.device, dtype=torch.bool)
        mask_same_pos = mask_same & ~identity_mask

        dist_pos = dist_matrix.clone()
        dist_pos[~mask_same_pos] = -float("inf")
        hardest_positive, _ = torch.max(dist_pos, dim=1)
        hardest_positive = torch.where(hardest_positive == -float("inf"), torch.zeros_like(hardest_positive), hardest_positive)

        dist_neg = dist_matrix.clone()
        dist_neg[~mask_diff] = float("inf")
        hardest_negative, _ = torch.min(dist_neg, dim=1)
        hardest_negative = torch.where(hardest_negative == float("inf"), torch.zeros_like(hardest_negative), hardest_negative)

        loss = F.relu(hardest_positive - hardest_negative + self.margin)
        return loss.mean()