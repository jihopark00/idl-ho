"""Run on a Trinity node (CPU only): for each run id with a checkpoint here, decode fixed prior z,
reconstruct a few val images, and summarize the aggregate latent (covariance spectrum, 1-D projections).
usage: python viz_export.py <out_dir> <id> [<id> ...]"""
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.cifar.data import load, to_float
from experiments.stage_s.models import build_model

ROOT = Path("/dev/shm/jihop2_levae")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)
data = load(ROOT / "cifar", "cpu")
val = data["val_x"][:10000]
np.save(out / "real_val16.npy", val[:16].permute(0, 2, 3, 1).numpy())
u8 = lambda x: (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
for jid in sys.argv[2:]:
    p = ROOT / "results" / "runs" / jid / "model.pt"
    if not p.exists():
        continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    spec = ck["spec"]
    model = build_model(spec)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    d = spec["d"]
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        zp = torch.randn(64, d, generator=torch.Generator().manual_seed(0))
        prior = model.decode(zp).float()
        mus, zs = [], []
        for i in range(0, val.shape[0], 500):
            mu, logvar = model.encode(to_float(val[i:i + 500]))
            mu = mu.float()
            z = mu if logvar is None else mu + (0.5 * logvar.float()).exp() * torch.randn(mu.shape, generator=g)
            mus.append(mu); zs.append(z)
        mu, z = torch.cat(mus), torch.cat(zs)
        rec = model.decode(mu[:16]).float()
        zc = (z - z.mean(0)).double()
        evals, evecs = torch.linalg.eigh(zc.T @ zc / (z.shape[0] - 1))
        dirs = torch.randn(d, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        dirs = dirs / dirs.norm(dim=0)
        zd = z.double()
        np.savez_compressed(out / f"{jid}.npz", prior=u8(prior), rec=u8(rec), evals=evals.numpy(),
                            proj_pc_first=(zd @ evecs[:, -1]).numpy(), proj_pc_last=(zd @ evecs[:, 0]).numpy(),
                            proj_rand=(zd @ dirs).numpy(), mean_norm=float(z.mean(0).norm()), d=d,
                            family=spec["family"], lam=float(spec.get("lam", 0)))
    print(jid, "ok", flush=True)
