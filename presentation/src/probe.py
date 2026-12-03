"""Linear probe + kNN + 2-D PCA of learned latents, on a Trinity node, for every local checkpoint that matches.

usage: python probe.py <dataset: cifar|mnist> <out_dir> <id_regex>
Features = deterministic encoder output (VAE: posterior mean). Train on the training split, report test accuracy.
Linear probe: standardized features, multinomial logistic regression (full-batch L-BFGS, small L2).
kNN: k = 20, Euclidean on standardized features. PCA: top-2 principal components of 3000 test latents.
"""
import json, re, socket, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiments.stage_s.models import build_model

ROOT = Path("/dev/shm/jihop2_levae")
dataset, out, pat = sys.argv[1], Path(sys.argv[2]), re.compile(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
host = socket.gethostname().split(".")[0]

if dataset == "cifar":
    from experiments.cifar.data import load, to_float
    D = load(ROOT / "cifar", "cpu")
    Xtr, Ytr, Xte, Yte = D["train_x"], D["train_y"], D["test_x"], D["test_y"]
    prep = to_float
else:  # MNIST: 59k train (official train minus 5k val), official 10k test; images padded to 32x32 as in training
    from experiments.mnist_sweep.data import load_split, pixels
    Xtr, Ytr = load_split(ROOT / "data" / "mnist", "train", "cpu")
    Xte, Yte = load_split(ROOT / "data" / "mnist", "test", "cpu")
    prep = pixels


@torch.no_grad()
def encode(model, X):
    zs = []
    for i in range(0, X.shape[0], 1000):
        mu, _ = model.encode(prep(X[i:i + 1000]).to(dev))
        zs.append(mu.float())
    return torch.cat(zs)


def linear_probe(ztr, ytr, zte, yte, wd=1e-4):
    W = torch.zeros(ztr.shape[1], 10, device=dev, requires_grad=True)
    b = torch.zeros(10, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(ztr @ W + b, ytr) + wd * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return [float(((z @ W + b).argmax(1) == y).float().mean()) for z, y in ((ztr, ytr), (zte, yte))]


@torch.no_grad()
def knn(ztr, ytr, zte, yte, k=20):
    hits = 0
    for i in range(0, zte.shape[0], 1000):
        d2 = torch.cdist(zte[i:i + 1000], ztr)
        idx = d2.topk(k, largest=False).indices
        votes = F.one_hot(ytr[idx], 10).sum(1)
        hits += int((votes.argmax(1) == yte[i:i + 1000]).sum())
    return hits / zte.shape[0]


runs = sorted(p.parent for p in (ROOT / "results" / "runs").glob("*/model.pt") if pat.search(p.parent.name))
print(host, len(runs), "runs", flush=True)
ytr, yte = Ytr.to(dev), Yte.to(dev)
res, pca = [], {}
for r in runs:
    t0 = time.time()
    ck = torch.load(r / "model.pt", map_location="cpu", weights_only=False)
    spec = ck["spec"]
    model = build_model(spec)
    model.load_state_dict(ck["state_dict"])
    model.to(dev).eval()
    ztr, zte = encode(model, Xtr), encode(model, Xte)
    m, s = ztr.mean(0), ztr.std(0).clamp_min(1e-8)
    ntr, nte = (ztr - m) / s, (zte - m) / s
    acc_tr, acc_te = linear_probe(ntr, ytr, nte, yte)
    acc_knn = knn(ntr, ytr, nte, yte)
    zc = zte[:3000] - zte[:3000].mean(0)
    U, S, V = torch.linalg.svd(zc.double(), full_matrices=False)
    pca[r.name] = (zc.double() @ V[:2].T).float().cpu().numpy()
    pca[r.name + "__evr"] = ((S ** 2) / (S ** 2).sum()).float().cpu().numpy()
    row = dict(id=r.name, d=spec["d"], family=spec["family"], lam=float(spec.get("lam", 0)),
               k=spec.get("num_slices"), seed=spec.get("seed"), probe_train=acc_tr, probe_test=acc_te,
               knn20_test=acc_knn, sec=round(time.time() - t0, 1))
    res.append(row)
    print(json.dumps(row), flush=True)
    del model
    torch.cuda.empty_cache()
json.dump(res, open(out / f"probe_{dataset}_{host}.json", "w"), indent=1)
np.savez_compressed(out / f"pca_{dataset}_{host}.npz", labels=Yte[:3000].numpy(), **pca)
print("done", flush=True)
