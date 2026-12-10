"""Phase 2 (stage K): full frontier + generalized KL+aggregate grid in one non-overfitting setup.
usage: python make_phase2.py '<setup json>' outdir"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_x"))
from experiments.cifar.make_jobs import cifar
setup = json.loads(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
d, K = 128, 4096
S = []
def add(fam, lam=0.0, pr=3, **kw): S.append(cifar("K", d, fam, lam=lam, epochs=100, priority=pr, **setup, **kw))
add("ae", pr=2)
for b in (0.1, 0.3, 1.0, 2.5, 7.12, 17.4): add("vae", b, pr=2)
for l in (3.0, 10.0, 30.0, 100.0, 500.0, 1960.0): add("sigreg", l, pr=2, num_slices=K)
for l in (10.0, 30.0, 100.0, 300.0, 1500.0): add("mmdrbf", l, pr=2)
for l in (10.0, 50.0, 150.0, 500.0): add("wae", l, pr=3)
# generalized objective: MSE + (2 sg(MSE) beta KL(q(z|x)||p) + lam D(q(z)||p)) / D_pix
for b in (0.1, 0.3, 1.0, 2.5):
    for l in (30.0, 100.0, 500.0): add("klsigreg", l, pr=3, beta=b, num_slices=K)
    for l in (30.0, 100.0, 300.0): add("klmmdrbf", l, pr=3, beta=b)
# d=64 frontier lines in the same setup (Ours = K 2048)
d, K = 64, 2048
add("ae", pr=4)
for b in (0.1, 0.3, 1.0, 2.5, 7.12, 17.4): add("vae", b, pr=4)
for l in (3.0, 10.0, 30.0, 100.0, 1960.0, 8010.0): add("sigreg", l, pr=4, num_slices=K)
for l in (10.0, 30.0, 100.0, 300.0, 1500.0): add("mmdrbf", l, pr=4)
ids = [s["id"] for s in S]; assert len(set(ids)) == len(ids)
for s in S: (out / f"{s['id']}.json").write_text(json.dumps(s, indent=2))
print(len(S)); print("\n".join(ids[:3] + ["..."] + ids[-3:]))
