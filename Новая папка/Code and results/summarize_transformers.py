"""Aggregate Colab outputs (transformer_outputs.zip) into out/transformer_summary.json."""
import sys, os, json, zipfile, io, re
import numpy as np
from scipy import stats
from sklearn.metrics import f1_score
ZIP, OUT = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(ZIP)
recs = [json.loads(l) for l in z.read("transformer_results.jsonl").decode().splitlines() if l.strip()]
ok = [r for r in recs if "error" not in r]
errors = sorted({(r["model"], r["error"][:120]) for r in recs if "error" in r})
fert = json.loads(z.read("tokenizer_fertility.json")) if "tokenizer_fertility.json" in z.namelist() else {}
classic = json.load(open(os.path.join(OUT, "classic_results.json")))
y = np.load(os.path.join(OUT, "y.npy"))
S = {"protocolC": {}, "protocolA": {}, "ablation": {}, "fold_f1": {}, "errors": errors, "fertility": fert}
def agg(rs): 
    f = [r["f1"] for r in rs]; a = [r["acc"] for r in rs]
    return {"f1": [float(np.mean(f)), float(np.std(f))], "acc": [float(np.mean(a)), float(np.std(a))], "n": len(rs)}
models = sorted({r["model"] for r in ok})
for m in models:
    c = sorted([r for r in ok if r["model"] == m and r["protocol"] == "C_family" and r["input"] == "raw"], key=lambda r: (r["seed"], r["fold"]))
    if c:
        S["protocolC"][m] = agg(c); S["fold_f1"][m] = [r["f1"] for r in c]
    a = [r for r in ok if r["model"] == m and r["protocol"] == "A_random"]
    if a: S["protocolA"][m] = agg(a)
    for inp in ["P2", "P3", "P4"]:
        ab = [r for r in ok if r["model"] == m and r["protocol"] == "C_family" and r["input"] == inp and r["seed"] == 0]
        if ab:
            raw0 = [r for r in c if r["seed"] == 0]
            S["ablation"].setdefault(m, {"raw (seed 0)": agg(raw0)})[inp] = agg(ab)
# OOF predictions (seed 0) for McNemar / bootstrap vs best classic
pred = {}
for name in z.namelist():
    mm = re.match(r"transformer_preds/(.+)__raw__C_family__s0__f(\d)\.npy", name)
    if mm:
        arr = np.load(io.BytesIO(z.read(name))); m = mm.group(1).replace("_", " ")
        pred.setdefault(m, np.full(len(y), -1))[arr[0]] = arr[1]
best = classic["best_classic"]
bpred = np.load(os.path.join(OUT, "oof_" + best.replace(" ", "_").replace("+", "p") + ".npy"))[0]
groups = np.array(json.load(open(os.path.join(OUT, "templates.json")))) if os.path.exists(os.path.join(OUT, "templates.json")) else None
S["stats_vs_best_classic"] = {}
for m, p in pred.items():
    if (p < 0).any(): continue
    cb, cm_ = bpred == y, p == y
    b01, b10 = int(np.sum(cb & ~cm_)), int(np.sum(~cb & cm_))
    chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10) if b01 + b10 else 0.0
    key = next((k for k in S["fold_f1"] if k.replace("(", "").replace(")", "") == m.replace("(", "").replace(")", "")), m)
    fa = np.array(classic["protocolC_fold_f1"][best]); fb = np.array(S["fold_f1"].get(key, []))
    w = stats.wilcoxon(fb, fa).pvalue if len(fb) == len(fa) and np.any(fa != fb) else None
    S["stats_vs_best_classic"][key] = {"mcnemar_transformer_only_correct": b10, "mcnemar_classic_only_correct": b01,
                                       "mcnemar_p": float(stats.chi2.sf(chi, 1)), "wilcoxon_p": None if w is None else float(w),
                                       "pooled_f1_seed0": float(f1_score(y, p, average="macro"))}
import pandas as pd
fd = pd.read_csv(os.path.join(OUT, "folds_family_disjoint.csv"))
var = (fd.text.str.strip() != fd.template.str.strip()).values
S["robustness"] = {}
for m, p in pred.items():
    if (p < 0).any(): continue
    key = next((k for k in S["fold_f1"] if k.replace("(", "").replace(")", "") == m.replace("(", "").replace(")", "")), m)
    S["robustness"][key] = {"canonical": float(np.mean(p[~var] == y[~var])), "perturbed": float(np.mean(p[var] == y[var]))}
json.dump(S, open(os.path.join(OUT, "transformer_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: S[k] for k in ["protocolC", "protocolA", "errors"]}, indent=1, ensure_ascii=False))
