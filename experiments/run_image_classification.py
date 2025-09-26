"""ReplicaNorm-Q image classification training script."""
from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.transforms as transforms

from experiments.replicanorm_q import ReplicaNormQConfig, register_replica_norm_q
from experiments.replicanorm_q.utils import AverageMeter, barrier, init_distributed, is_main_process, save_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReplicaNorm-Q ImageNet training")
    parser.add_argument("--train-dir", type=Path, required=True, help="Path to training dataset (ImageFolder)")
    parser.add_argument("--val-dir", type=Path, required=True, help="Path to validation dataset (ImageFolder)")
    parser.add_argument("--output", type=Path, default=Path("results/image/metrics.json"), help="Result JSON output path")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet50", "vit_b_16", "vit_s_16"])
    parser.add_argument("--rnq", action="store_true", help="Enable ReplicaNorm-Q communication hook")
    parser.add_argument("--rnq-bits", type=int, default=8)
    parser.add_argument("--rnq-tau", type=float, default=4.0)
    parser.add_argument("--rnq-mode", type=str, default="tensor", choices=["tensor", "channel", "group"])
    parser.add_argument("--rnq-error-feedback", action="store_true")
    parser.add_argument("--rnq-ema", type=float, default=None)
    parser.add_argument("--rnq-outlier", type=float, default=0.0)
    parser.add_argument("--rnq-group-size", type=int, default=32)
    parser.add_argument("--backend", type=str, default="nccl")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--autoaugment", action="store_true")
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--cutmix", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--standalone", action="store_true", help="torchrun 環境が無い場合でも単一プロセスで動かす（RNQは無効）")
    parser.add_argument("--max-train-steps", type=int, default=None, help="Limit the number of training steps per epoch for quick sanity runs")
    parser.add_argument("--max-eval-steps", type=int, default=None, help="Limit the number of validation steps for quick sanity runs")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_model(name: str, num_classes: int = 1000) -> nn.Module:
    if name == "resnet50":
        model = models.resnet50(weights=None)
    elif name == "vit_b_16":
        model = models.vit_b_16(weights=None)
    elif name == "vit_s_16":
        model = models.vit_s_16(weights=None)
    else:
        raise ValueError(f"Unsupported model {name}")
    if getattr(model, "num_classes", num_classes) != num_classes:
        if hasattr(model, "head") and isinstance(model.head, nn.Linear):
            model.head = nn.Linear(model.head.in_features, num_classes)
        elif hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def get_transforms(autoaugment: bool) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transforms = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    if autoaugment:
        train_transforms.append(transforms.AutoAugment())
    train_transforms.extend([transforms.ToTensor(), normalize])

    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    return transforms.Compose(train_transforms), val_transforms


def mixup_cutmix(images: torch.Tensor, targets: torch.Tensor, mixup_alpha: float, cutmix_alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
    if mixup_alpha <= 0.0 and cutmix_alpha <= 0.0:
        return images, targets

    lam = 1.0
    if mixup_alpha > 0.0 and cutmix_alpha > 0.0:
        if torch.rand(1).item() < 0.5:
            lam, perm = _mixup_lambda(images.size(0), mixup_alpha)
            images = lam * images + (1.0 - lam) * images[perm]
            targets = (targets, targets[perm], lam)
        else:
            images, targets = _cutmix(images, targets, cutmix_alpha)
    elif mixup_alpha > 0.0:
        lam, perm = _mixup_lambda(images.size(0), mixup_alpha)
        images = lam * images + (1.0 - lam) * images[perm]
        targets = (targets, targets[perm], lam)
    else:
        images, targets = _cutmix(images, targets, cutmix_alpha)
    return images, targets


def _mixup_lambda(batch_size: int, alpha: float) -> Tuple[float, torch.Tensor]:
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    perm = torch.randperm(batch_size)
    return lam, perm


def _cutmix(images: torch.Tensor, targets: torch.Tensor, alpha: float) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, float]]:
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    batch_size, _, h, w = images.size()
    cx = torch.randint(0, w, (1,)).item()
    cy = torch.randint(0, h, (1,)).item()
    cut_w = int(w * (1 - lam) ** 0.5)
    cut_h = int(h * (1 - lam) ** 0.5)

    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, w)
    y2 = min(cy + cut_h // 2, h)

    perm = torch.randperm(batch_size)
    images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (w * h))
    targets = (targets, targets[perm], lam)
    return images, targets


def compute_loss(output: torch.Tensor, target, smoothing: float) -> torch.Tensor:
    if isinstance(target, tuple):
        target_a, target_b, lam = target
        return lam * _cross_entropy(output, target_a, smoothing) + (1.0 - lam) * _cross_entropy(output, target_b, smoothing)
    return _cross_entropy(output, target, smoothing)


def _cross_entropy(output: torch.Tensor, target: torch.Tensor, smoothing: float) -> torch.Tensor:
    if smoothing > 0.0:
        confidence = 1.0 - smoothing
        log_prob = torch.log_softmax(output, dim=-1)
        n_class = output.size(-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_prob)
            true_dist.fill_(smoothing / (n_class - 1))
            true_dist.scatter_(1, target.unsqueeze(1), confidence)
        return torch.mean(torch.sum(-true_dist * log_prob, dim=-1))
    return nn.functional.cross_entropy(output, target)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)) -> Tuple[torch.Tensor, ...]:
    maxk = max(topk)
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k)
    return tuple(res)


def train_one_epoch(model: nn.Module, loader: data.DataLoader, optimizer: optim.Optimizer, scaler: torch.cuda.amp.GradScaler, device: torch.device, epoch: int, args: argparse.Namespace) -> Dict[str, float]:
    model.train()
    loss_meter = AverageMeter("loss")
    top1_meter = AverageMeter("top1")
    top5_meter = AverageMeter("top5")

    for step, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        images, mix_targets = mixup_cutmix(images, targets, args.mixup, args.cutmix)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(images)
            loss = compute_loss(outputs, mix_targets, args.label_smoothing)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            if isinstance(mix_targets, tuple):
                target_eval = mix_targets[0]
            else:
                target_eval = mix_targets
            prec1, prec5 = accuracy(outputs, target_eval, topk=(1, 5))

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(prec1.item(), batch_size)
        top5_meter.update(prec5.item(), batch_size)

        if is_main_process() and step % args.log_interval == 0:
            print(f"Epoch {epoch} Step {step}: loss={loss_meter.avg:.4f} top1={top1_meter.avg:.2f} top5={top5_meter.avg:.2f}")

        if args.max_train_steps is not None and (step + 1) >= args.max_train_steps:
            break

    return {"loss_sum": loss_meter.total, "top1_sum": top1_meter.total, "top5_sum": top5_meter.total, "count": loss_meter.count}


def evaluate(model: nn.Module, loader: data.DataLoader, device: torch.device, max_steps: int | None = None) -> Dict[str, float]:
    model.eval()
    loss_meter = AverageMeter("loss")
    top1_meter = AverageMeter("top1")
    top5_meter = AverageMeter("top5")
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for step, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(images)
                loss = criterion(outputs, targets)
            prec1, prec5 = accuracy(outputs, targets, topk=(1, 5))
            batch_size = images.size(0)
            loss_meter.update(loss.item(), batch_size)
            top1_meter.update(prec1.item(), batch_size)
            top5_meter.update(prec5.item(), batch_size)

            if max_steps is not None and (step + 1) >= max_steps:
                break

    return {"loss_sum": loss_meter.total, "top1_sum": top1_meter.total, "top5_sum": top5_meter.total, "count": loss_meter.count}


def aggregate_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    tensor = torch.tensor([metrics["loss_sum"], metrics["top1_sum"], metrics["top5_sum"], metrics["count"]], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(tensor)
    count = max(tensor[3].item(), 1.0)
    return {"loss": tensor[0].item() / count, "top1": tensor[1].item() / count, "top5": tensor[2].item() / count}


def main() -> None:
    args = parse_args()
    init_distributed(backend=args.backend, allow_standalone=args.standalone)
    set_seed(args.seed)

    for path, desc in ((args.train_dir, "training"), (args.val_dir, "validation")):
        if not path.exists():
            raid_hint = Path("/raid") / os.environ.get("USER", "")
            raise FileNotFoundError(f"{desc.capitalize()} dataset directory '{path}' not found. 配置場所の例: {raid_hint}/datasets/... または既存パスを指定してください。")

    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    train_transform, val_transform = get_transforms(args.autoaugment)

    train_dataset = datasets.ImageFolder(str(args.train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(args.val_dir), transform=val_transform)

    train_sampler = data.distributed.DistributedSampler(train_dataset) if dist.is_initialized() else None
    val_sampler = data.distributed.DistributedSampler(val_dataset, shuffle=False) if dist.is_initialized() else None

    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, shuffle=train_sampler is None, num_workers=args.workers, pin_memory=True)
    val_loader = data.DataLoader(val_dataset, batch_size=args.batch_size, sampler=val_sampler, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = build_model(args.model, num_classes=len(train_dataset.classes))
    model.to(device)

    if dist.is_initialized():
        ddp_kwargs = {"device_ids": [torch.cuda.current_device()]} if torch.cuda.is_available() else {}
        model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
    elif args.rnq:
        raise RuntimeError("ReplicaNorm-Q は DDP 環境でのみ利用できます。torchrun を使用するか --rnq を外してください。")

    if args.rnq:
        config = ReplicaNormQConfig(bits=args.rnq_bits, tau=args.rnq_tau, mode=args.rnq_mode, use_error_feedback=args.rnq_error_feedback, ema_decay=args.rnq_ema, outlier_ratio=args.rnq_outlier, group_size=args.rnq_group_size)
        register_replica_norm_q(model, config)

    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    history = {"train": [], "val": []}

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        start = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, scaler, device, epoch, args)
        barrier()
        train_metrics = aggregate_metrics(train_metrics)

        val_metrics = evaluate(model, val_loader, device, max_steps=args.max_eval_steps)
        barrier()
        val_metrics = aggregate_metrics(val_metrics)

        lr_scheduler.step()
        epoch_time = time.time() - start

        if is_main_process():
            print(f"Epoch {epoch} done in {epoch_time:.1f}s train_top1={train_metrics['top1']:.2f} val_top1={val_metrics['top1']:.2f}")
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

    if is_main_process():
        save_metrics({"args": vars(args), "history": history}, args.output)

    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
