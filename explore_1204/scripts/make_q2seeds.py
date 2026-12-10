import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_x"))
from experiments.cifar.make_jobs import cifar
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
R = {"beta2": 0.95, "warmup_steps": 2000}
S = []
for seed in (1, 2):
    for fam, lam, kw, lays in (("sigreg", 100.0, {"num_slices": 2048}, ({"num_queries": 1}, {"num_queries": 4}, {"num_queries": 16}, {"latent_layout": "spatial"})),
                               ("ae", 0.0, {}, ({"num_queries": 1}, {"num_queries": 4}, {"num_queries": 16}))):
        for lay in lays:
            S.append(cifar("Q2", 64, fam, lam=lam, arch="vit", epochs=100, seed=seed, priority=3, vit_patch=4, **lay, **kw, **R))
for s in S: (out / f"{s['id']}.json").write_text(json.dumps(s, indent=2))
print(len(S))
