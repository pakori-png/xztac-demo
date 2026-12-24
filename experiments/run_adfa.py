"""Host-level check on the real ADFA-LD system-call traces: 5-fold test, attack runs kept whole within a fold."""
import glob, os, sys
import numpy as np, pandas as pd
from common import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
root, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
docs, y, g, kind = [], [], [], []
for p in sorted(glob.glob(root + "/**/*.txt", recursive=True)):
    if "_Data_Master" not in p: continue
    a = "Attack_Data_Master" in p; docs.append(open(p).read().strip()); y.append(int(a)); run = os.path.basename(os.path.dirname(p)); g.append(run if a else p); kind.append(run.rsplit("_", 1)[0] if a else "normal")
y, g, kind = np.array(y), np.array(g), np.array(kind); print(len(y), "traces", y.sum(), "attack", {k: int((kind == k).sum()) for k in sorted(set(kind))}, "runs", len(set(g[y == 1])))
docs = np.array(docs, object)
def fit(tr, te, s):
    v = TfidfVectorizer(token_pattern=r"\d+", ngram_range=(1, 3), max_features=4000, sublinear_tf=True); A = v.fit_transform(docs[tr])
    return RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=2, random_state=s, n_jobs=2).fit(A, y[tr]).predict_proba(v.transform(docs[te]))[:, 1]
rows = []
for s in range(3):
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(docs, y, g)): p = fit(tr, te, s); rows.append(dict(repeat=s, fold=f, **metrics(y[te], p >= .5, p)))
pd.DataFrame(rows).to_csv(OUT + "/adfa_folds.csv", index=False); print(pd.DataFrame(rows).mean().round(3).to_dict())
rows = []; rng = np.random.default_rng(0); nt = np.flatnonzero(y == 0); rng.shuffle(nt); hold = nt[:1000]
for k in sorted(set(kind) - {"normal"}):
    te = np.r_[np.flatnonzero(kind == k), hold]; tr = np.setdiff1d(np.arange(len(y)), te); p = fit(tr, te, 0) >= .5; rows.append(dict(attack=k, n=int((kind == k).sum()), caught=int(p[y[te] == 1].sum()), fp=int(p[y[te] == 0].sum()), normal=1000)); print(rows[-1])
pd.DataFrame(rows).to_csv(OUT + "/adfa_unseen.csv", index=False)
