"""ReplicaNorm-Q language modeling training script."""
from __future__ import annotations

import argparse
import math
import os
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data

from experiments.replicanorm_q import ReplicaNormQConfig, register_replica_norm_q
from experiments.replicanorm_q.utils import barrier, init_distributed, is_main_process, save_metrics

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:  # pragma: no cover - guidance for missing dependency
    raise ImportError("run_language_model.py requires the transformers package") from exc


class StreamingTokenDataset(data.Dataset):
    """Tokenizes text and exposes contiguous sequences for language modeling."""

    def __init__(self, path: Path, tokenizer, seq_len: int):
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        text = path.read_text(encoding="utf-8")
        tokenized = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        tokens = tokenized["input_ids"].squeeze(0)
        if tokens.numel() <= seq_len:
            raise ValueError("Text is shorter than seq_len")
        total = tokens.numel() - 1
        usable = (total // seq_len) * seq_len
        self.inputs = tokens[:usable].view(-1, seq_len).contiguous()
        self.labels = tokens[1 : usable + 1].view(-1, seq_len).contiguous()

    def __len__(self) -> int:
        return self.inputs.size(0)

    def __getitem__(self, idx: int):
        return self.inputs[idx], self.labels[idx]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReplicaNorm-Q causal language modeling")
    parser.add_argument("--train-data", type=Path, required=True, help="Path to training text file")
    parser.add_argument("--val-data", type=Path, required=True, help="Path to validation text file")
    parser.add_argument("--output", type=Path, default=Path("results/language/metrics.json"), help="Result JSON output path")
    parser.add_argument("--model-name", type=str, default="gpt2", help="HF model identifier (default: gpt2 ~125M)")
    parser.add_argument("--tokenizer-name", type=str, default=None, help="HF tokenizer identifier (defaults to model-name)")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--backend", type=str, default="nccl")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--rnq", action="store_true")
    parser.add_argument("--rnq-bits", type=int, default=8)
    parser.add_argument("--rnq-tau", type=float, default=4.0)
    parser.add_argument("--rnq-mode", type=str, default="tensor", choices=["tensor", "channel", "group"])
    parser.add_argument("--rnq-error-feedback", action="store_true")
    parser.add_argument("--rnq-ema", type=float, default=None)
    parser.add_argument("--rnq-outlier", type=float, default=0.0)
    parser.add_argument("--rnq-group-size", type=int, default=32)
    parser.add_argument("--standalone", action="store_true", help="torchrun を使わず単一プロセスで実行（RNQ不可）")
    parser.add_argument("--max-train-steps", type=int, default=None, help="Limit training steps per epoch for quick sanity runs")
    parser.add_argument("--max-eval-steps", type=int, default=None, help="Limit evaluation steps for quick sanity runs")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def aggregate(values: Dict[str, float]) -> Dict[str, float]:
    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    tensor = torch.tensor([values["loss_sum"], values["token_count"]], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(tensor)
    count = max(tensor[1].item(), 1.0)
    return {
        "loss": tensor[0].item() / count,
        "ppl": math.exp(tensor[0].item() / count),
    }


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, epoch: int, args: argparse.Namespace) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_tokens = 0
    start = time.time()

    for step, batch in enumerate(loader):
        inputs, labels = batch
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(input_ids=inputs, labels=labels)
            loss = outputs.loss

        scaler.scale(loss).backward()
        if args.grad_clip > 0.0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        token_count = inputs.numel()
        total_loss += loss.item() * token_count
        total_tokens += token_count

        if is_main_process() and step % args.log_interval == 0:
            elapsed = time.time() - start
            avg_loss = total_loss / max(total_tokens, 1)
            print(f"Epoch {epoch} Step {step}: loss={avg_loss:.4f} ppl={math.exp(avg_loss):.2f} tokens={total_tokens} elapsed={elapsed:.1f}s")

        if args.max_train_steps is not None and (step + 1) >= args.max_train_steps:
            break

    return {"loss_sum": total_loss, "token_count": float(total_tokens)}


def evaluate(model, loader, device, max_steps: int | None = None) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for step, (inputs, labels) in enumerate(loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(input_ids=inputs, labels=labels)
                loss = outputs.loss
            token_count = inputs.numel()
            total_loss += loss.item() * token_count
            total_tokens += token_count

            if max_steps is not None and (step + 1) >= max_steps:
                break

    return {"loss_sum": total_loss, "token_count": float(total_tokens)}


def main() -> None:
    args = parse_args()
    init_distributed(backend=args.backend, allow_standalone=args.standalone)
    set_seed(args.seed)

    for path, desc in ((args.train_data, "training"), (args.val_data, "validation")):
        if not path.exists():
            raid_hint = Path("/raid") / os.environ.get("USER", "")
            raise FileNotFoundError(f"{desc.capitalize()} text file '{path}' not found. 例: {raid_hint}/datasets/wikitext103/*.txt に配置するか既存ファイルを指定してください。")

    tokenizer_name = args.tokenizer_name or args.model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    train_dataset = StreamingTokenDataset(args.train_data, tokenizer, args.seq_len)
    val_dataset = StreamingTokenDataset(args.val_data, tokenizer, args.seq_len)

    train_sampler = data.distributed.DistributedSampler(train_dataset) if dist.is_initialized() else None
    val_sampler = data.distributed.DistributedSampler(val_dataset, shuffle=False) if dist.is_initialized() else None

    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, shuffle=train_sampler is None, num_workers=args.workers, pin_memory=True)
    val_loader = data.DataLoader(val_dataset, batch_size=args.batch_size, sampler=val_sampler, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is not None:
        model.resize_token_embeddings(len(tokenizer))
    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    model.to(device)

    if dist.is_initialized():
        ddp_kwargs = {"device_ids": [torch.cuda.current_device()], "output_device": torch.cuda.current_device()} if torch.cuda.is_available() else {}
        model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
    elif args.rnq:
        raise RuntimeError("ReplicaNorm-Q は DDP 実行時のみ利用できます。torchrun を使用するか --rnq を外してください。")

    if args.rnq:
        config = ReplicaNormQConfig(bits=args.rnq_bits, tau=args.rnq_tau, mode=args.rnq_mode, use_error_feedback=args.rnq_error_feedback, ema_decay=args.rnq_ema, outlier_ratio=args.rnq_outlier, group_size=args.rnq_group_size)
        register_replica_norm_q(model, config)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=tuple(args.betas))
    total_steps = args.epochs * len(train_loader)
    scheduler = create_scheduler(optimizer, args.warmup_steps, max(total_steps, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    history = {"train": [], "val": []}

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_stats = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device, epoch, args)
        barrier()
        train_metrics = aggregate(train_stats)

        val_stats = evaluate(model, val_loader, device, max_steps=args.max_eval_steps)
        barrier()
        val_metrics = aggregate(val_stats)

        if is_main_process():
            print(f"Epoch {epoch}: train_ppl={train_metrics['ppl']:.2f} val_ppl={val_metrics['ppl']:.2f}")
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

    if is_main_process():
        save_metrics({"args": vars(args), "history": history}, args.output)

    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
