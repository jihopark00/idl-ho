import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_x"))
from experiments.cifar.make_jobs import cifar
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
S = []
C = {"crop": 4}
for seed in (1, 2):
    S += [cifar("K", 128, "ae", epochs=100, seed=seed, priority=5, **C),
          cifar("K", 128, "vae", lam=1.0, epochs=100, seed=seed, priority=5, **C),
          cifar("K", 128, "vae", lam=2.5, epochs=100, seed=seed, priority=5, **C),
          cifar("K", 128, "sigreg", lam=30.0, epochs=100, seed=seed, priority=5, num_slices=4096, **C),
          cifar("K", 128, "sigreg", lam=100.0, epochs=100, seed=seed, priority=5, num_slices=4096, **C),
          cifar("K", 128, "mmdrbf", lam=100.0, epochs=100, seed=seed, priority=5, **C),
          cifar("K", 128, "mmdrbf", lam=300.0, epochs=100, seed=seed, priority=5, **C),
          cifar("K", 128, "klsigreg", lam=100.0, beta=0.3, epochs=100, seed=seed, priority=5, num_slices=4096, **C),
          cifar("J", 128, "mmdrbf", lam=100.0, epochs=100, seed=seed, priority=5),
          cifar("J", 128, "mmdrbf", lam=30.0, epochs=100, seed=seed, priority=5)]
for s in S: (out / f"{s['id']}.json").write_text(json.dumps(s, indent=2))
print(len(S))
