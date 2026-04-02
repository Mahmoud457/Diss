"""
Unified IOT-CL entropic training script with argparse for epsilon sweep.

Supports all three constraint sets (uab, ua, u1).
Mirrors sweep_train.py structure for direct comparability.

Usage:
    python sweep_train_entropic.py --constraint uab --eps 0.1 --epochs 150
    python sweep_train_entropic.py --constraint ua  --eps 0.5 --epochs 500
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.models import resnet50


# ============================================================================
# 1. Model
# ============================================================================

class EncoderWithProjection(nn.Module):
    def __init__(self, base_encoder, proj_dim=128, hidden_dim=2048):
        super().__init__()
        self.encoder = base_encoder
        feat_dim = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.feat_dim = feat_dim
        self.proj_dim = proj_dim

    def forward(self, x, return_features=False):
        h = self.encoder(x)
        z = self.projector(h)
        if return_features:
            return z, h
        return z


# ============================================================================
# 2. Loss functions
# ============================================================================

def iot_cl_uab_entropic_loss(z1, z2, eps=0.5, sinkhorn_iters=10,
                              diag_cost=1e6, normalize=True):
    """Entropic IOT-CL under U(a,b) via Sinkhorn iterations (Shi et al.)."""
    device = z1.device
    N = z1.size(0)
    M = 2 * N

    z = torch.cat([z1, z2], dim=0)
    if normalize:
        z = F.normalize(z, dim=1)
    cost = 1.0 - z @ z.t()

    eye = torch.eye(M, device=device, dtype=cost.dtype)
    cost = cost * (1.0 - eye) + diag_cost * eye

    probs = torch.exp(-cost / eps)
    tiny = 1e-12
    for _ in range(sinkhorn_iters):
        probs = probs / (probs.sum(dim=1, keepdim=True) + tiny)
        probs = probs / (probs.sum(dim=0, keepdim=True) + tiny)

    prob_pos = torch.cat([
        torch.diagonal(probs, offset=N),
        torch.diagonal(probs, offset=-N),
    ])
    return -torch.log(prob_pos + tiny).mean()


def iot_cl_ua_entropic_loss(z1, z2, eps=0.5, diag_cost=1e6, normalize=True):
    """Entropic IOT-CL under U(a): closed-form row normalisation."""
    device = z1.device
    N = z1.size(0)
    M = 2 * N

    z = torch.cat([z1, z2], dim=0)
    if normalize:
        z = F.normalize(z, dim=1)
    cost = 1.0 - z @ z.t()

    eye = torch.eye(M, device=device, dtype=cost.dtype)
    cost = cost * (1.0 - eye) + diag_cost * eye

    K = torch.exp(-cost / eps)
    P = K / (K.sum(dim=1, keepdim=True) + 1e-12) / M

    p_pos = torch.cat([
        torch.diagonal(P, offset=N),
        torch.diagonal(P, offset=-N),
    ])
    return -torch.log(p_pos + 1e-12).mean()


def iot_cl_u1_entropic_loss(z1, z2, eps=0.5, diag_cost=1e6, normalize=True):
    """Entropic IOT-CL under U(1): global normalisation."""
    device = z1.device
    N = z1.size(0)
    M = 2 * N

    z = torch.cat([z1, z2], dim=0)
    if normalize:
        z = F.normalize(z, dim=1)
    cost = 1.0 - z @ z.t()

    eye = torch.eye(M, device=device, dtype=cost.dtype)
    cost = cost * (1.0 - eye) + diag_cost * eye

    K = torch.exp(-cost / eps)
    P = K / (K.sum() + 1e-12)

    p_pos = torch.cat([
        torch.diagonal(P, offset=N),
        torch.diagonal(P, offset=-N),
    ])
    return -torch.log(p_pos + 1e-12).mean()


LOSS_FNS = {
    "uab": iot_cl_uab_entropic_loss,
    "ua":  iot_cl_ua_entropic_loss,
    "u1":  iot_cl_u1_entropic_loss,
}


# ============================================================================
# 3. Data
# ============================================================================

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])


class TwoCropTransform:
    def __init__(self, transform):
        self.transform = transform
    def __call__(self, x):
        return self.transform(x), self.transform(x)


# ============================================================================
# 4. Evaluation
# ============================================================================

@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    feats, labels = [], []
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        _, f = model(imgs, return_features=True)
        feats.append(f.cpu())
        labels.append(lbls)
    return torch.cat(feats), torch.cat(labels)


def linear_probe(model, device, data_dir, batch_size=256,
                 probe_epochs=100, probe_lr=0.01):
    train_set = CIFAR10(root=data_dir, train=True,  download=True, transform=eval_transform)
    test_set  = CIFAR10(root=data_dir, train=False, download=True, transform=eval_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print("Extracting features for linear probe...")
    train_feats, train_labels = extract_features(model, train_loader, device)
    test_feats,  test_labels  = extract_features(model, test_loader,  device)

    train_feats = F.normalize(train_feats, dim=1).to(device)
    test_feats  = F.normalize(test_feats,  dim=1).to(device)
    train_labels = train_labels.to(device)
    test_labels  = test_labels.to(device)

    classifier = nn.Linear(train_feats.size(1), 10).to(device)
    opt = torch.optim.SGD(classifier.parameters(), lr=probe_lr, momentum=0.9, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=probe_epochs)
    crit = nn.CrossEntropyLoss()

    n = train_feats.size(0)
    for _ in range(probe_epochs):
        classifier.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            loss = crit(classifier(train_feats[idx]), train_labels[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    classifier.eval()
    with torch.no_grad():
        preds = classifier(test_feats).argmax(dim=1)
        acc = (preds == test_labels).float().mean().item() * 100.0
    print(f"Linear probe accuracy: {acc:.2f}%")
    return acc


@torch.no_grad()
def knn_eval(model, device, data_dir, batch_size=256, k=20):
    train_set = CIFAR10(root=data_dir, train=True,  download=True, transform=eval_transform)
    test_set  = CIFAR10(root=data_dir, train=False, download=True, transform=eval_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    train_feats, train_labels = extract_features(model, train_loader, device)
    test_feats,  test_labels  = extract_features(model, test_loader,  device)

    train_feats  = F.normalize(train_feats,  dim=1).to(device)
    test_feats   = F.normalize(test_feats,   dim=1).to(device)
    train_labels = train_labels.to(device)
    test_labels  = test_labels.to(device)

    correct, total = 0, 0
    for i in range(0, test_feats.size(0), batch_size):
        chunk = test_feats[i:i+batch_size]
        sim = chunk @ train_feats.t()
        topk_sim, topk_idx = sim.topk(k, dim=1)
        topk_labels = train_labels[topk_idx]
        votes = torch.zeros(chunk.size(0), 10, device=device)
        votes.scatter_add_(1, topk_labels, topk_sim)
        preds = votes.argmax(dim=1)
        correct += (preds == test_labels[i:i+batch_size]).sum().item()
        total += chunk.size(0)

    acc = correct / total * 100.0
    print(f"k-NN (k={k}) accuracy: {acc:.2f}%")
    return acc


# ============================================================================
# 5. Training loop
# ============================================================================

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: constraint={args.constraint}  eps={args.eps}  "
          f"epochs={args.epochs}  seed={args.seed}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---- Data ----
    train_dataset = CIFAR10(
        root=args.data_dir, train=True, download=True,
        transform=TwoCropTransform(train_transform),
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )

    # ---- Model ----
    base = resnet50(weights=None)
    base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    base.maxpool = nn.Identity()
    model = EncoderWithProjection(base, proj_dim=args.proj_dim,
                                  hidden_dim=args.hidden_dim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    loss_fn = LOSS_FNS[args.constraint]

    # ---- Output dir and logging ----
    os.makedirs(args.output_dir, exist_ok=True)
    run_tag = f"entropic_{args.constraint}_eps{args.eps}_ep{args.epochs}_seed{args.seed}"
    log_path = os.path.join(args.output_dir, f"log_{run_tag}.jsonl")
    log_file = open(log_path, "w")

    # ---- Train ----
    model.train()
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        running_loss = 0.0

        for step, ((x1, x2), _) in enumerate(train_loader, start=1):
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            z1, z2 = model(x1), model(x2)
            loss = loss_fn(z1, z2, eps=args.eps)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  WARNING: bad loss at epoch {epoch} step {step}: {loss.item()}")
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        epoch_avg = running_loss / len(train_loader)
        epoch_time = time.time() - epoch_start

        log_entry = {
            "epoch": epoch,
            "avg_loss": round(epoch_avg, 6),
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_s": round(epoch_time, 2),
        }
        log_file.write(json.dumps(log_entry) + "\n")
        log_file.flush()

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{args.epochs}  avg_loss={epoch_avg:.4f}  "
                  f"lr={optimizer.param_groups[0]['lr']:.6f}  ({epoch_time:.1f}s)")

    total_time = time.time() - start_time
    print(f"\nTraining done in {total_time/60:.1f} min")

    # ---- Save checkpoint ----
    ckpt_path = os.path.join(args.output_dir, f"ckpt_{run_tag}.pth")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": vars(args),
    }, ckpt_path)
    print(f"Checkpoint: {ckpt_path}")

    # ---- Evaluate ----
    print("\n--- Linear Probe ---")
    lp_acc = linear_probe(model, device, data_dir=args.data_dir)

    print("\n--- k-NN ---")
    knn_acc = knn_eval(model, device, data_dir=args.data_dir)

    # ---- Save results ----
    results = {
        "regulariser": "entropic",
        "constraint": args.constraint,
        "eps": args.eps,
        "epochs": args.epochs,
        "seed": args.seed,
        "linear_probe_acc": round(lp_acc, 2),
        "knn_acc": round(knn_acc, 2),
        "total_train_time_min": round(total_time / 60, 2),
    }
    results_path = os.path.join(args.output_dir, f"results_{run_tag}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {results_path}")
    print(json.dumps(results, indent=2))

    log_file.close()
    return results


# ============================================================================
# 6. CLI
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="IOT-CL entropic epsilon sweep")

    p.add_argument("--constraint", type=str, required=True, choices=["uab", "ua", "u1"])
    p.add_argument("--eps", type=float, required=True,
                   help="Entropic regularisation coefficient epsilon")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--batch-size",    type=int,   default=128)
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--weight-decay",  type=float, default=1e-4)
    p.add_argument("--proj-dim",      type=int,   default=128)
    p.add_argument("--hidden-dim",    type=int,   default=2048)

    p.add_argument("--data-dir",    type=str, default="./data")
    p.add_argument("--output-dir",  type=str, default="/dcs/large/u5502794/entropic_sweep_results")
    p.add_argument("--num-workers", type=int, default=4)

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
