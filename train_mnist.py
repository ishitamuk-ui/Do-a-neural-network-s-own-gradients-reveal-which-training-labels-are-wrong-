"""MNIST MLP baseline with synthetic label noise.

- Hand-written training loop (forward -> loss -> backward -> step).
- Resumable: checkpoint saved every epoch; re-run the same command to continue.
- Logs metrics to CSV and saves per-sample loss/confidence/prediction each epoch.
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--noise", type=float, default=0.2, help="fraction of train labels to flip")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--run-name", type=str, default=None)
    return p.parse_args()


def load_mnist(root, device):
    tr = datasets.MNIST(root, train=True, download=True)
    te = datasets.MNIST(root, train=False, download=True)

    def prep(ds):
        x = ds.data.float().div(255).sub(0.1307).div(0.3081).view(-1, 784)
        return x.to(device), ds.targets.to(device)

    xtr, ytr = prep(tr)
    xte, yte = prep(te)
    return xtr, ytr, xte, yte


def flip_labels(y_clean, noise, seed):
    """Flip `noise` fraction of labels to a different, uniformly random class."""
    rng = np.random.RandomState(seed)
    y = y_clean.cpu().numpy().copy()
    n = len(y)
    flip_idx = rng.choice(n, size=int(round(noise * n)), replace=False)
    shift = rng.randint(1, 10, size=len(flip_idx))  # 1..9 -> never the same class
    y[flip_idx] = (y[flip_idx] + shift) % 10
    mask = np.zeros(n, dtype=bool)
    mask[flip_idx] = True
    return torch.from_numpy(y).to(y_clean.device), mask


class MLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


@torch.no_grad()
def per_sample_stats(model, x, y, bs=10000):
    """Per-sample loss, confidence (max prob) and prediction, w.r.t. labels y."""
    model.eval()
    losses, confs, preds = [], [], []
    for i in range(0, len(x), bs):
        logits = model(x[i:i + bs])
        losses.append(F.cross_entropy(logits, y[i:i + bs], reduction="none"))
        conf, pred = logits.softmax(1).max(1)
        confs.append(conf)
        preds.append(pred)
    return (torch.cat(losses).cpu().numpy(),
            torch.cat(confs).cpu().numpy(),
            torch.cat(preds).cpu().numpy())


def save_ckpt(path, model, opt, epoch):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the checkpoint


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    run_name = args.run_name or f"mlp_noise{args.noise}_seed{args.seed}"
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    xtr, ytr_clean, xte, yte = load_mnist(args.data_dir, device)
    ytr_noisy, noise_mask = flip_labels(ytr_clean, args.noise, args.seed)
    np.save(os.path.join(run_dir, "noise_mask.npy"), noise_mask)
    clean_mask = ~noise_mask

    model = MLP().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)

    start_epoch = 0
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"] + 1
        print(f"Resuming from epoch {start_epoch}")
    if start_epoch >= args.epochs:
        print("Run already complete.")
        return

    csv_path = os.path.join(run_dir, "metrics.csv")
    new_file = not os.path.exists(csv_path)
    fields = ["epoch", "train_loss", "train_acc_noisy_labels", "train_acc_clean_labels",
              "test_acc", "mean_loss_clean_samples", "mean_loss_flipped_samples"]
    n = len(xtr)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        g = torch.Generator().manual_seed(args.seed * 1000 + epoch)  # deterministic per epoch
        perm = torch.randperm(n, generator=g).to(device)
        running = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb, yb = xtr[idx], ytr_noisy[idx]
            loss = F.cross_entropy(model(xb), yb)   # forward + loss
            opt.zero_grad()
            loss.backward()                         # backward
            opt.step()                              # update
            running += loss.item() * len(idx)

        # end-of-epoch evaluation
        loss_s, conf_s, pred_s = per_sample_stats(model, xtr, ytr_noisy)
        _, _, pred_te = per_sample_stats(model, xte, yte)
        row = {
            "epoch": epoch,
            "train_loss": running / n,
            "train_acc_noisy_labels": float((pred_s == ytr_noisy.cpu().numpy()).mean()),
            "train_acc_clean_labels": float((pred_s == ytr_clean.cpu().numpy()).mean()),
            "test_acc": float((pred_te == yte.cpu().numpy()).mean()),
            "mean_loss_clean_samples": float(loss_s[clean_mask].mean()),
            "mean_loss_flipped_samples": float(loss_s[noise_mask].mean()) if noise_mask.any() else float("nan"),
        }
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
                new_file = False
            w.writerow(row)
        np.savez(os.path.join(run_dir, f"persample_epoch{epoch:03d}.npz"),
                 loss=loss_s, conf=conf_s, pred=pred_s.astype(np.int8))
        save_ckpt(ckpt_path, model, opt, epoch)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
