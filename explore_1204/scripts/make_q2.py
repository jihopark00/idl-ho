import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_x"))
from experiments.cifar.make_jobs import cifar
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
R = {"beta2": 0.95, "warmup_steps": 2000}
S = []
for fam, lam, kw in (("ae", 0.0, {}), ("sigreg", 100.0, {"num_slices": 2048})):
    for lay in ({"num_queries": 4}, {"num_queries": 16}, {"num_queries": 1}, {"num_queries": 64}, {"latent_layout": "spatial"}):
        S.append(cifar("Q2", 64, fam, lam=lam, arch="vit", epochs=100, priority=1 if lay.get("num_queries") in (4, 16) else 2,
                       vit_patch=4, **lay, **kw, **R))
S.append(cifar("Q2", 64, "ae", arch="vit", epochs=100, priority=1, vit_patch=4, num_queries=4, lr=1.5e-4, **R))
for s in S: (out / f"{s['id']}.json").write_text(json.dumps(s, indent=2))
print("\n".join(s["id"] for s in S))
