"""Round J (frontier shape) + Round Q (query-ViT ablation) job specs."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_x"))
from experiments.cifar.make_jobs import cifar

K32 = {64: 2048, 128: 4096}
specs = []
# J2: overfitting pilot, conv AE d=128 (baseline 100ep hflip: train 27.04 / val 22.63 dB by MSE)
for extra in ({"epochs": 30}, {"crop": 4}, {"conv_width": 0.5}, {"weight_decay": 0.05},
              {"crop": 4, "conv_width": 0.5}):
    e = dict(extra); ep = e.pop("epochs", 100)
    specs.append(cifar("J", 128, "ae", epochs=ep, priority=0, **e))
# Q: query-ViT ablation, d=64, patch 4, 100 epochs: K queries x d/K dims, and the spatial layout
for fam, lam, kw in (("ae", 0.0, {}), ("sigreg", 100.0, {"num_slices": 2048})):
    for q in (1, 4, 16, 64):
        specs.append(cifar("Q", 64, fam, lam=lam, arch="vit", epochs=100, priority=1, vit_patch=4,
                           num_queries=q, **kw))
    specs.append(cifar("Q", 64, fam, lam=lam, arch="vit", epochs=100, priority=1, vit_patch=4,
                       latent_layout="spatial", **kw))
# J1: weak-regularization arm in the existing setup (100 ep, hflip only)
for d in (64, 128):
    for b in (0.03, 0.1, 0.3):
        specs.append(cifar("J", d, "vae", lam=b, epochs=100, priority=2))
    for l in (3.0, 10.0, 30.0):
        specs.append(cifar("J", d, "sigreg", lam=l, epochs=100, priority=2, num_slices=K32[d]))
    for l in (10.0, 30.0, 100.0):
        specs.append(cifar("J", d, "mmdrbf", lam=l, epochs=100, priority=2))
    for l in ((10.0, 30.0, 100.0) if d == 64 else (3.0, 10.0)):
        specs.append(cifar("J", d, "wae", lam=l, epochs=100, priority=2))
ids = [s["id"] for s in specs]
assert len(set(ids)) == len(ids)
out = Path(__file__).parent / "jobs"
out.mkdir(exist_ok=True)
for s in specs:
    (out / f"{s['id']}.json").write_text(json.dumps(s, indent=2))
print(len(specs)); print("\n".join(ids))
