"""Classical experiments for the revised manuscript.

Usage: python run_classic.py data/appeals_with_templates.csv out/
Writes JSON/CSV results and the fold file used by the transformer script.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from scipy.sparse import hstack
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from uzprep import preprocess, notebook_clean, VARIANTS

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
df = pd.read_csv(SRC)
labels = sorted(df.label.unique())
y = df.label.map({l: i for i, l in enumerate(labels)}).values
groups = df.family.values
groups99 = df.template.values
df["is_variant"] = df.apply(lambda r: r.text.strip() != r.template.strip(), axis=1)
TOKEN_PATTERN = r"(?u)[^\s]+"   # texts are already tokenised by the pipeline


def word_vec():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                           token_pattern=TOKEN_PATTERN, lowercase=False)


def char_vec():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1,
                           sublinear_tf=True, lowercase=False)


MODELS = {
    "TF-IDF word + MNB": ("word", lambda: MultinomialNB(alpha=0.1)),
    "TF-IDF word + LR": ("word", lambda: LogisticRegression(C=10, max_iter=3000)),
    "TF-IDF word + SVM": ("word", lambda: LinearSVC(C=1.0)),
    "TF-IDF char + SVM": ("char", lambda: LinearSVC(C=1.0)),
    "TF-IDF word+char + SVM": ("both", lambda: LinearSVC(C=1.0)),
}


def fit_predict(kind, make, Xtr_txt, ytr, Xte_txt):
    if kind == "word":
        v = word_vec(); A = v.fit_transform(Xtr_txt); B = v.transform(Xte_txt)
    elif kind == "char":
        v = char_vec(); A = v.fit_transform(Xtr_txt); B = v.transform(Xte_txt)
    else:
        v1, v2 = word_vec(), char_vec()
        A = hstack([v1.fit_transform(Xtr_txt), v2.fit_transform(Xtr_txt)]).tocsr()
        B = hstack([v1.transform(Xte_txt), v2.transform(Xte_txt)]).tocsr()
    m = make(); m.fit(A, ytr)
    return m.predict(B)


def metrics(yt, yp):
    return dict(acc=accuracy_score(yt, yp), f1=f1_score(yt, yp, average="macro"))


# ---------------------------------------------------------------- folds
folds = {}
for s in SEEDS:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
    f = np.full(len(df), -1)
    for k, (_, te) in enumerate(sgkf.split(df.text, y, groups)):
        f[te] = k
    folds[s] = f
fold_df = pd.DataFrame({"text": df.text, "label": df.label, "template": df.template, "family": df.family,
                        **{f"fold_seed{s}": folds[s] for s in SEEDS}})
fold_df.to_csv(os.path.join(OUT, "folds_family_disjoint.csv"), index=False)

# sanity: no template shared between train and test
for s in SEEDS:
    for k in range(5):
        te = folds[s] == k
        assert not set(groups[te]) & set(groups[~te])

texts_full = df.text.map(lambda t: preprocess(t)).values
results = {"n_rows": len(df), "n_unique_texts": int(df.text.nunique()),
           "n_templates": int(df.template.nunique()), "n_families": int(df.family.nunique()),
           "families_per_class": df.groupby("label").family.nunique().to_dict(),
           "templates_per_class": df.groupby("label").template.nunique().to_dict(),
           "variant_share": float(df.is_variant.mean())}

# ---------------------------------------------------------------- protocol A: original random split
tr, tmp = train_test_split(np.arange(len(df)), test_size=0.30, random_state=42, stratify=y)
va, te = train_test_split(tmp, test_size=0.50, random_state=42, stratify=y[tmp])
clean_nb = df.text.map(notebook_clean).values
seen = set(clean_nb[tr])
results["protocolA_test_in_train"] = int(sum(t in seen for t in clean_nb[te]))
results["protocolA_test_templates_in_train"] = float(np.mean([g in set(groups99[tr]) for g in groups99[te]]))
A = {}
for name, (kind, make) in MODELS.items():
    yp = fit_predict(kind, make, texts_full[tr], y[tr], texts_full[te])
    A[name] = metrics(y[te], yp)
results["protocolA"] = A
np.save(os.path.join(OUT, "protocolA_split.npy"), np.stack([np.isin(np.arange(len(df)), tr),
                                                              np.isin(np.arange(len(df)), va),
                                                              np.isin(np.arange(len(df)), te)]))

# ---------------------------------------------------------------- protocol B: de-duplicated random 5-fold
uniq = df.assign(p=texts_full).drop_duplicates("p").reset_index(drop=True)
yu = uniq.label.map({l: i for i, l in enumerate(labels)}).values
B = {n: [] for n in MODELS}
for s in SEEDS:
    for trI, teI in StratifiedKFold(5, shuffle=True, random_state=s).split(uniq.p, yu):
        for name, (kind, make) in MODELS.items():
            yp = fit_predict(kind, make, uniq.p.values[trI], yu[trI], uniq.p.values[teI])
            B[name].append(metrics(yu[teI], yp))
results["protocolB_n"] = len(uniq)
results["protocolB"] = {n: {k: [float(np.mean([r[k] for r in v])), float(np.std([r[k] for r in v]))]
                            for k in ("acc", "f1")} for n, v in B.items()}
results["protocolB_templates_shared"] = "yes (random split of unique strings keeps template siblings across folds)"

# ---------------------------------------------------------------- protocol C: family-disjoint, model comparison
def run_C(text_arr, model_names, tag):
    fold_scores = {n: [] for n in model_names}
    oof = {n: {s: np.zeros(len(df), int) for s in SEEDS} for n in model_names}
    for s in SEEDS:
        for k in range(5):
            te = folds[s] == k; trm = ~te
            for n in model_names:
                kind, make = MODELS[n]
                yp = fit_predict(kind, make, text_arr[trm], y[trm], text_arr[te])
                oof[n][s][te] = yp
                fold_scores[n].append(metrics(y[te], yp))
    return fold_scores, oof

t0 = time.time()
C_scores, C_oof = run_C(texts_full, list(MODELS), "full")
results["protocolC"] = {n: {k: [float(np.mean([r[k] for r in v])), float(np.std([r[k] for r in v]))]
                            for k in ("acc", "f1")} for n, v in C_scores.items()}
results["protocolC_fold_f1"] = {n: [r["f1"] for r in v] for n, v in C_scores.items()}
print("protocol C done in %.0fs" % (time.time() - t0))
# sensitivity: grouping by the 99 surface templates instead of the 67 families
folds_fam = folds
folds = {}
for s_ in SEEDS:
    f = np.full(len(df), -1)
    for k, (_, te_) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s_).split(df.text, y, groups99)):
        f[te_] = k
    folds[s_] = f
sc99, _ = run_C(texts_full, list(MODELS), "t99")
results["protocolC_template99"] = {n: {k: [float(np.mean([r[k] for r in v])), float(np.std([r[k] for r in v]))] for k in ("acc", "f1")} for n, v in sc99.items()}
folds = folds_fam

# ---------------------------------------------------------------- preprocessing ablation (protocol C)
abl = {}
abl_models = ["TF-IDF word + SVM", "TF-IDF char + SVM"]
for vname, kw in VARIANTS.items():
    arr = df.text.map(lambda t: preprocess(t, **kw)).values
    sc, _ = run_C(arr, abl_models, vname)
    abl[vname] = {n: [float(np.mean([r["f1"] for r in v])), float(np.std([r["f1"] for r in v]))] for n, v in sc.items()}
arr = clean_nb
sc, _ = run_C(arr, abl_models, "nb")
abl["Original-submission cleaning"] = {n: [float(np.mean([r["f1"] for r in v])), float(np.std([r["f1"] for r in v]))] for n, v in sc.items()}
# leave-one-stage-out from full pipeline
for drop in ["apos", "stop", "do_stem"]:
    kw = dict(lower=True, apos=True, stop=True, do_stem=True); kw[drop] = False
    arr = df.text.map(lambda t: preprocess(t, **kw)).values
    sc, _ = run_C(arr, abl_models, drop)
    abl[f"Full pipeline without {drop}"] = {n: [float(np.mean([r['f1'] for r in v])), float(np.std([r['f1'] for r in v]))] for n, v in sc.items()}
results["ablation_protocolC_macroF1"] = abl

# vocabulary statistics
def vocab(arr): return len(set(" ".join(arr).split()))
results["vocab"] = {"raw_lower_tokens": vocab(df.text.map(lambda t: preprocess(t, lower=True, apos=True, stop=False, do_stem=False))),
                    "after_stop": vocab(df.text.map(lambda t: preprocess(t, lower=True, apos=True, stop=True, do_stem=False))),
                    "after_stem": vocab(texts_full),
                    "avg_words_raw": float(df.text.str.split().str.len().mean()),
                    "avg_tokens_processed": float(pd.Series(texts_full).str.split().str.len().mean())}

# ---------------------------------------------------------------- statistics (protocol C)
best = max(results["protocolC"], key=lambda n: results["protocolC"][n]["f1"][0])
results["best_classic"] = best
stat = {}
for n in MODELS:
    if n == best: continue
    a, b = np.array(results["protocolC_fold_f1"][best]), np.array(results["protocolC_fold_f1"][n])
    w = stats.wilcoxon(a, b) if np.any(a != b) else None
    # McNemar on pooled out-of-fold predictions (seed 0)
    cb = C_oof[best][0] == y; cn = C_oof[n][0] == y
    b01, b10 = int(np.sum(cb & ~cn)), int(np.sum(~cb & cn))
    chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10) if b01 + b10 > 0 else 0.0
    stat[n] = {"wilcoxon_p": float(w.pvalue) if w else 1.0, "mcnemar_b01": b01, "mcnemar_b10": b10,
               "mcnemar_chi2": float(chi), "mcnemar_p": float(stats.chi2.sf(chi, 1))}
results["stats_vs_best"] = stat

# template-level (cluster) bootstrap CI of macro-F1, seed 0 pooled OOF
rng = np.random.default_rng(0)
tmpl = np.unique(groups); idx_by_t = {t: np.where(groups == t)[0] for t in tmpl}
ci = {}
for n in MODELS:
    vals = []
    for _ in range(1000):
        pick = rng.choice(tmpl, len(tmpl), replace=True)
        ii = np.concatenate([idx_by_t[t] for t in pick])
        vals.append(f1_score(y[ii], C_oof[n][0][ii], average="macro"))
    ci[n] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
results["cluster_bootstrap_CI_macroF1_seed0"] = ci

# noise robustness: canonical vs perturbed variants (protocol C, all seeds pooled)
rob = {}
var = df.is_variant.values
for n in MODELS:
    acc_c = np.mean([np.mean(C_oof[n][s][~var] == y[~var]) for s in SEEDS])
    acc_v = np.mean([np.mean(C_oof[n][s][var] == y[var]) for s in SEEDS])
    rob[n] = {"canonical": float(acc_c), "perturbed": float(acc_v)}
results["robustness"] = rob
results["n_canonical"] = int((~var).sum()); results["n_perturbed"] = int(var.sum())

# per-class F1 + confusion for best model (seed 0)
yp = C_oof[best][0]
results["best_per_class_f1"] = dict(zip(labels, f1_score(y, yp, average=None).round(4).tolist()))
cm = confusion_matrix(y, yp)
np.save(os.path.join(OUT, "cm_best_seed0.npy"), cm)
off = [(labels[i], labels[j], int(cm[i, j])) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0]
results["top_confusions"] = sorted(off, key=lambda x: -x[2])[:8]
results["labels"] = labels
for n in MODELS:
    np.save(os.path.join(OUT, f"oof_{n.replace(' ', '_').replace('+', 'p')}.npy"), np.stack([C_oof[n][s] for s in SEEDS]))
np.save(os.path.join(OUT, "y.npy"), y)
json.dump(results, open(os.path.join(OUT, "classic_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: results[k] for k in ["protocolA", "protocolB", "protocolC", "best_classic"]}, indent=1))
