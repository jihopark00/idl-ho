"""Is the spatial-latent failure just a too-weak λ? Spatial SIGReg at λ=1000, 10000 (stabilized recipe, seed 0)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_x"))
from experiments.cifar.make_jobs import cifar
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
R = {"beta2": 0.95, "warmup_steps": 2000}
S = [cifar("Q2", 64, "sigreg", lam=lam, arch="vit", epochs=100, seed=0, priority=3, vit_patch=4,
           latent_layout="spatial", num_slices=2048, **R) for lam in (1000.0, 10000.0)]
for s in S: (out / f"{s['id']}.json").write_text(json.dumps(s, indent=2))
print([s["id"] for s in S])
