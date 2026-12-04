import copy
import math

import numpy as np
import torch
from torch import nn

ENCODER_CONFIG = {"width": 64, "heads": 4, "layers": 2, "dropout": 0.1, "mask_rate": 0.15, "batch_size": 64, "learning_rate": 1e-3, "weight_decay": 0.01, "max_epochs": 40, "patience": 5}
MAX_LENGTH = 512


class MaskedSpanEncoder(nn.Module):
    def __init__(self, n_features, width=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.mask_vector = nn.Parameter(torch.zeros(n_features))
        self.projection = nn.Linear(n_features, width)
        position = torch.arange(MAX_LENGTH).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        table = torch.zeros(MAX_LENGTH, width)
        table[:, 0::2], table[:, 1::2] = torch.sin(position * frequency), torch.cos(position * frequency)
        self.register_buffer("positions", table)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.reconstruction = nn.Linear(width, n_features)

    def forward(self, x, padding, masked=None):
        if masked is not None:
            x = torch.where(masked.unsqueeze(-1), self.mask_vector, x)
        hidden = self.encoder(self.projection(x) + self.positions[: x.shape[1]], src_key_padding_mask=padding)
        return self.reconstruction(hidden), hidden


def pad(sequences, device="cpu"):
    length = max(len(sequence) for sequence in sequences)
    if length > MAX_LENGTH:
        raise ValueError(f"Sequences longer than {MAX_LENGTH} spans are not supported.")
    x = torch.zeros(len(sequences), length, sequences[0].shape[1])
    padding = torch.ones(len(sequences), length, dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        x[row, : len(sequence)] = torch.as_tensor(sequence, dtype=torch.float32)
        padding[row, : len(sequence)] = False
    return x.to(device), padding.to(device)


def random_mask(padding, rate, generator):
    valid = ~padding.cpu()
    masked = (torch.rand(valid.shape, generator=generator) < rate) & valid
    for row in torch.nonzero(~masked.any(dim=1)).flatten():
        positions = torch.nonzero(valid[row]).flatten()
        masked[row, positions[torch.randint(len(positions), (1,), generator=generator)]] = True
    return masked.to(padding.device)


def masked_error(model, x, padding, masked):
    reconstruction, _ = model(x, padding, masked)
    squared = ((reconstruction - x) ** 2).mean(dim=-1)[masked]
    return squared.sum(), len(squared)


def length_batches(sequences, batch_size, rng=None):
    order = np.argsort([len(sequence) for sequence in sequences], kind="stable")
    batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"


def train_encoder(train_sequences, validation_sequences, seed=42, max_epochs=None, device=None):
    config = ENCODER_CONFIG | ({"max_epochs": max_epochs} if max_epochs else {})
    device = device or device_name()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    model = MaskedSpanEncoder(train_sequences[0].shape[1], config["width"], config["heads"], config["layers"], config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    validation_batches = []
    for indices in length_batches(validation_sequences, config["batch_size"]):
        x, padding = pad([validation_sequences[index] for index in indices], device)
        validation_batches.append((x, padding, random_mask(padding, config["mask_rate"], generator)))
    best_loss, best_state, stale, history = math.inf, None, 0, []
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        crops = [sequence[: rng.integers(1, len(sequence) + 1)] for sequence in train_sequences]
        train_sum, train_count = 0.0, 0
        for indices in length_batches(crops, config["batch_size"], rng):
            x, padding = pad([crops[index] for index in indices], device)
            error_sum, count = masked_error(model, x, padding, random_mask(padding, config["mask_rate"], generator))
            optimizer.zero_grad()
            (error_sum / count).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_sum, train_count = train_sum + float(error_sum.detach()), train_count + count
        model.eval()
        with torch.no_grad():
            totals = [masked_error(model, *batch) for batch in validation_batches]
        validation_loss = sum(float(total) for total, _ in totals) / sum(count for _, count in totals)
        history.append({"epoch": epoch, "train_loss": train_sum / train_count, "validation_loss": validation_loss})
        if validation_loss < best_loss - 1e-5:
            best_loss, best_state, stale = validation_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= config["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"config": config, "device": device, "best_epoch": min(history, key=lambda row: row["validation_loss"])["epoch"], "best_validation_loss": best_loss, "history": history}


def embed(model, sequences, batch_size=256):
    device = next(model.parameters()).device
    embeddings = np.zeros((len(sequences), model.projection.out_features))
    model.eval()
    with torch.no_grad():
        for indices in length_batches(sequences, batch_size):
            x, padding = pad([sequences[index] for index in indices], device)
            _, hidden = model(x, padding)
            valid = (~padding).unsqueeze(-1).float()
            embeddings[indices] = ((hidden * valid).sum(dim=1) / valid.sum(dim=1)).cpu().numpy()
    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite sequence embeddings.")
    return embeddings
