"""Skip-gram with negative sampling over unordered follow lists.

The paper maximises, over every user u and every pair of entities (a, b) that u follows,

    log s(v_a . c_b) + sum over N noise entities k of log s(-v_a . c_k)

The number of pairs grows with the square of the follow list, so listing them all is slow
(two weeks in the paper) and lets a few users who follow thousands of accounts outweigh
everybody else. Here every followed entity a draws a fixed number of partners b at random
from the same user's list in each epoch: the same objective, estimated by sampling, with each
user weighing in proportion to how many entities they follow.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrainConfig
from .corpus import Corpus


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def keep_probability(counts: torch.Tensor, subsample: float) -> torch.Tensor:
    """word2vec's down-sampling of frequent items."""
    if subsample <= 0:
        return torch.ones_like(counts, dtype=torch.float32)
    ratio = subsample * counts.sum() / counts.clamp(min=1).double()
    return (ratio.sqrt() + ratio).clamp(max=1).float()


def sample_partners(offsets: torch.Tensor, lengths: torch.Tensor, user: torch.Tensor,
                    position: torch.Tensor, contexts: int,
                    generator: torch.Generator) -> torch.Tensor:
    """For each position, ``contexts`` other positions in the same user's list, uniformly."""
    others = (lengths[user] - 1).unsqueeze(1)
    draw = torch.rand(len(position), contexts, device=position.device, generator=generator,
                      dtype=torch.float64)
    partner = offsets[user].unsqueeze(1) + (draw * others).long()
    return partner + (partner >= position.unsqueeze(1))


def train(corpus: Corpus, config: TrainConfig,
          on_epoch: Callable[[int, float, float], None] | None = None) -> np.ndarray:
    """Learn one vector per entity. ``on_epoch(epoch, mean loss, seconds)`` reports progress."""
    device = pick_device(config.device)
    generator = torch.Generator(device).manual_seed(config.seed)
    items = torch.from_numpy(corpus.items.astype(np.int32)).to(device)
    lengths = torch.from_numpy(np.diff(corpus.offsets)).to(device)
    token_user = torch.repeat_interleave(
        torch.arange(corpus.n_users, dtype=torch.int32, device=device), lengths)
    counts = torch.bincount(items, minlength=corpus.n_entities)
    keep = keep_probability(counts, config.subsample)
    noise = counts.double().pow(0.75).cumsum(0)
    noise /= noise[-1].clone()

    scale = 1.0 / config.dim
    entity = ((torch.rand(corpus.n_entities, config.dim, device=device, generator=generator) - 0.5)
              * scale).requires_grad_()
    context = torch.zeros(corpus.n_entities, config.dim, device=device).requires_grad_()
    optimizer = torch.optim.Adam([entity, context], lr=config.lr, fused=device.type == "cuda")
    # The learning rate falls linearly to almost nothing, as in word2vec.
    expected_steps = max(1.0, config.epochs * float((counts * keep).sum()) / config.batch_size)
    step = 0

    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        # A fresh down-sampled copy of every follow list; users left with one entity drop out.
        kept = torch.rand(len(items), device=device, generator=generator) < keep[items]
        users = token_user[kept]
        kept_lengths = torch.bincount(users, minlength=corpus.n_users)
        paired = kept_lengths[users] >= 2
        users = users[paired]
        epoch_items = items[kept][paired]
        kept_lengths = torch.where(kept_lengths >= 2, kept_lengths, 0)
        offsets = kept_lengths.cumsum(0) - kept_lengths

        total = torch.zeros((), device=device)
        batches = torch.randperm(len(epoch_items), device=device, generator=generator).split(
            config.batch_size)
        for position in batches:
            partner = sample_partners(offsets, kept_lengths, users[position], position,
                                      config.contexts, generator)
            negative = torch.searchsorted(noise, torch.rand(
                config.shared_negatives, device=device, generator=generator, dtype=torch.float64))
            negative.clamp_(max=corpus.n_entities - 1)

            v = F.embedding(epoch_items[position], entity)
            positive_score = (F.embedding(epoch_items[partner], context) @ v.unsqueeze(2)).squeeze(2)
            negative_score = v @ F.embedding(negative, context).T
            loss = (-F.logsigmoid(positive_score).mean()
                    - config.negatives * F.logsigmoid(-negative_score).mean())

            for group in optimizer.param_groups:
                group["lr"] = config.lr * max(0.01, 1 - step / expected_steps)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach()
            step += 1

        mean_loss = float(total) / max(1, len(batches))
        if not np.isfinite(mean_loss):
            raise RuntimeError(f"Training diverged in epoch {epoch}; try a lower train.lr")
        if on_epoch:
            on_epoch(epoch, mean_loss, time.perf_counter() - started)

    return entity.detach().cpu().numpy()
