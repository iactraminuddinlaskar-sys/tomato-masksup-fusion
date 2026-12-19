# Adds the two paired comparisons of Table 4 that the main script does not output
# (This study vs Fusion + CBAM, and Image + CBAM (mask-sup.) vs Image + CBAM),
# using the same image-level paired bootstrap and per-seed McNemar exact test as the main script.
import os, numpy as np, pandas as pd
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
N_BOOT, BOOT_SEED = 2000, 42      # same as the main script (first seed)

def load(v):
    d = pd.read_csv(os.path.join(RES, "predictions", f"oof_{v}.csv"))
    P = d.pivot(index="idx", columns="seed", values="y_pred").sort_index()
    y = d.groupby("idx").y_true.first().loc[P.index].values
    return y, P.values.T          # [seeds, images]

rows = []
for b, a in [("fusion_cbam_masksup", "fusion_cbam"), ("image_cbam_masksup", "image_cbam")]:
    y, B = load(b); y2, A = load(a); assert (y == y2).all()
    rng = np.random.default_rng(BOOT_SEED)
    stat = lambda ii: np.mean([(B[s, ii] == y[ii]).mean() - (A[s, ii] == y[ii]).mean() for s in range(len(A))])
    est = stat(np.arange(len(y)))
    draws = np.array([stat(rng.integers(0, len(y), len(y))) for _ in range(N_BOOT)])
    ps = []
    for s in range(len(A)):
        x = int(((B[s] == y) & (A[s] != y)).sum()); z = int(((B[s] != y) & (A[s] == y)).sum())
        ps.append(binomtest(x, x + z, 0.5).pvalue)
    rows.append(dict(model=b, reference=a, delta_accuracy_pp=round(100 * est, 2),
                     ci_low=round(100 * np.percentile(draws, 2.5), 2), ci_high=round(100 * np.percentile(draws, 97.5), 2),
                     mcnemar_p_seeds="/".join(f"{p:.3g}" for p in ps)))
out = pd.DataFrame(rows); print(out.to_string(index=False))
out.to_csv(os.path.join(RES, "tables", "B2_additional_paired_comparisons.csv"), index=False)
