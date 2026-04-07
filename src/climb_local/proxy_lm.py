from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from climb_local.tokenizer import get_gpt2_encoding


@dataclass(frozen=True)
class ProxyTrainConfig:
    train_token_budget: int = 10_000_000
    context_length: int = 512
    learning_rate: float = 3e-4
    batch_size: int = 8
    epochs: int = 1
    hidden_size: int = 512
    layers: int = 6
    heads: int = 8
    seed: int = 13
    early_stop_margin: float = 0.05
    early_stop_check_fraction: float = 0.2


def train_proxy_gpt2(
    train_texts: Sequence[str],
    val_texts: Sequence[str],
    config: ProxyTrainConfig,
    baseline_val_perplexity: float | None = None,
) -> dict:
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError as exc:
        raise RuntimeError(
            "torch and transformers are required for proxy-model search. "
            "Install optional dependencies with `pip install -e .[ml]`."
        ) from exc

    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoding = get_gpt2_encoding()
    eos_token = encoding.eot_token
    train_inputs, train_labels, train_tokens = _tensorize_texts(train_texts, config.context_length, eos_token, torch)
    val_inputs, val_labels, _ = _tensorize_texts(val_texts, config.context_length, eos_token, torch)
    if train_tokens == 0 or train_inputs.shape[0] == 0:
        raise ValueError("Not enough training data to run the proxy model.")
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=encoding.n_vocab,
            n_positions=config.context_length,
            n_ctx=config.context_length,
            n_embd=config.hidden_size,
            n_layer=config.layers,
            n_head=config.heads,
            bos_token_id=eos_token,
            eos_token_id=eos_token,
        )
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    train_loader = DataLoader(TensorDataset(train_inputs, train_labels), batch_size=config.batch_size, shuffle=True)

    target_stop_tokens = max(1, int(config.train_token_budget * config.early_stop_check_fraction))
    consumed_tokens = 0
    best_val_loss = math.inf
    early_stopped = False
    for _ in range(config.epochs):
        model.train()
        for input_batch, label_batch in train_loader:
            input_batch = input_batch.to(device)
            label_batch = label_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=input_batch, labels=label_batch).loss
            loss.backward()
            optimizer.step()
            consumed_tokens += int((label_batch != -100).sum().item())
            if consumed_tokens >= target_stop_tokens and baseline_val_perplexity is not None:
                val_loss = evaluate_proxy_model(model, val_inputs, val_labels, config.batch_size, device, torch)
                val_perplexity = float(math.exp(val_loss))
                best_val_loss = min(best_val_loss, val_loss)
                if val_perplexity > baseline_val_perplexity * (1.0 + config.early_stop_margin):
                    early_stopped = True
                    break
            if consumed_tokens >= config.train_token_budget:
                break
        if early_stopped or consumed_tokens >= config.train_token_budget:
            break

    val_loss = evaluate_proxy_model(model, val_inputs, val_labels, config.batch_size, device, torch)
    best_val_loss = min(best_val_loss, val_loss)
    return {
        "train_tokens_consumed": min(consumed_tokens, config.train_token_budget),
        "val_loss": float(val_loss),
        "val_perplexity": float(math.exp(val_loss)),
        "early_stopped": early_stopped,
        "device": str(device),
    }


def evaluate_proxy_model(model, val_inputs, val_labels, batch_size: int, device, torch) -> float:
    from torch.utils.data import DataLoader, TensorDataset

    model.eval()
    losses = []
    with torch.no_grad():
        loader = DataLoader(TensorDataset(val_inputs, val_labels), batch_size=batch_size)
        for input_batch, label_batch in loader:
            input_batch = input_batch.to(device)
            label_batch = label_batch.to(device)
            loss = model(input_ids=input_batch, labels=label_batch).loss
            losses.append(float(loss.detach().cpu().item()))
    if not losses:
        raise ValueError("Validation set was empty.")
    return float(sum(losses) / len(losses))


def _tensorize_texts(texts: Sequence[str], context_length: int, eos_token: int, torch):
    encoding = get_gpt2_encoding()
    inputs = []
    labels = []
    token_budget = 0
    for text in texts:
        token_ids = encoding.encode(text)
        if not token_ids:
            continue
        token_ids = token_ids[:context_length]
        token_ids = token_ids + [eos_token]
        if len(token_ids) < context_length + 1:
            token_ids = token_ids + [eos_token] * (context_length + 1 - len(token_ids))
        input_ids = token_ids[:context_length]
        label_ids = token_ids[1 : context_length + 1]
        token_budget += min(len(token_ids) - 1, context_length)
        inputs.append(input_ids)
        labels.append(label_ids)
    if not inputs:
        return torch.empty((0, context_length), dtype=torch.long), torch.empty(
            (0, context_length), dtype=torch.long
        ), token_budget
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        token_budget,
    )
