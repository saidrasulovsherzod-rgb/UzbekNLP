"""Figures for the revised manuscript (300 dpi PNG, print/light)."""
import sys, os, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]; FIG = sys.argv[2]; os.makedirs(FIG, exist_ok=True)
r = json.load(open(os.path.join(OUT, "classic_results.json")))
tr = json.load(open(os.path.join(OUT, "transformer_summary.json"))) if os.path.exists(os.path.join(OUT, "transformer_summary.json")) else None
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

# ---- Figure: evaluation protocols -------------------------------------------------
models = list(r["protocolC"].keys())
short = {"TF-IDF word + MNB": "Word\nMNB", "TF-IDF word + LR": "Word\nLR", "TF-IDF word + SVM": "Word\nSVM",
         "TF-IDF char + SVM": "Char\nSVM", "TF-IDF word+char + SVM": "Word+char\nSVM"}
names = [short[m] for m in models]
A = [r["protocolA"][m]["f1"] for m in models]
B = [r["protocolB"][m]["f1"][0] for m in models]
C = [r["protocolC"][m]["f1"][0] for m in models]; Ce = [r["protocolC"][m]["f1"][1] for m in models]
T = [r["protocolC_template99"][m]["f1"][0] for m in models]
if tr:
    for m, v in tr["protocolC"].items():
        names.append(m.replace(" (Uzbek)", "\n(Uzbek)").replace(" base", "\nbase")); A.append(np.nan); B.append(np.nan); T.append(np.nan)
        C.append(v["f1"][0]); Ce.append(v["f1"][1])
x = np.arange(len(names)); w = 0.2
YEL = "#f2a600"
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.bar(x - 1.5 * w, A, w - 0.02, color=BLUE, label="A: random split (original)")
ax.bar(x - 0.5 * w, B, w - 0.02, color=ORANGE, label="B: de-duplicated random")
ax.bar(x + 0.5 * w, T, w - 0.02, color=YEL, label="C99: template-disjoint")
ax.bar(x + 1.5 * w, C, w - 0.02, color=AQUA, label="C: family-disjoint (primary)")
ax.errorbar(x + 1.5 * w, C, yerr=Ce, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
for xi, v, e in zip(x + 1.5 * w, C, Ce):
    ax.text(xi, v + e + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
for xi, v in zip(x + 0.5 * w, T):
    if not np.isnan(v): ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax.text(x[0] - 1.5 * w, A[0] + 0.01, f"{A[0]:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.axhline(1 / 12, color=INK2, lw=0.8, ls=":", label="chance level (1/12)")
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(0, 1.08); ax.set_ylabel("Macro-F1")
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_protocols.png"), dpi=300); plt.close(fig)

# ---- Figure: preprocessing ablation --------------------------------------------------
abl = r["ablation_protocolC_macroF1"]
steps = ["P0 raw text", "P1 + lowercasing", "P2 + apostrophe normalisation", "P3 + stop/discourse-word removal", "P4 + suffix stripping (full)"]
lab = ["P0\nraw", "P1\n+lowercase", "P2\n+apostrophe", "P3\n+stop words", "P4\n+suffix strip."]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
w = 0.36
for k, (m, col) in enumerate([("TF-IDF word + SVM", BLUE), ("TF-IDF char + SVM", ORANGE)]):
    y = [abl[s_][m][0] for s_ in steps]; xs = np.arange(5) + (k - 0.5) * w
    ax.bar(xs, y, w - 0.03, color=col, label=m)
    for xi, v in zip(xs, y):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, color=INK)
ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=8)
ax.set_ylabel("Macro-F1 (family-disjoint)"); ax.set_ylim(0, 0.31)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ablation.png"), dpi=300); plt.close(fig)

# ---- Figure: confusion matrix (row-normalised) ---------------------------------------
cm = np.load(os.path.join(OUT, "cm_best_seed0.npy")).astype(float); cm = cm / cm.sum(1, keepdims=True)
abbr = ["ICT", "Banking", "Legal", "Social prot.", "Prod./cert./vet.", "Labour/empl.", "Tax/fines",
        "Educ./sci./cult.", "Entrepren.", "Transport", "Misc.", "Housing"]
fig, ax = plt.subplots(figsize=(6.0, 5.2))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(12):
    for j in range(12):
        if cm[i, j] >= 0.05:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if cm[i, j] > 0.55 else INK)
ax.set_xticks(range(12)); ax.set_yticks(range(12)); ax.set_xticklabels(abbr, rotation=45, ha="right", fontsize=7.5); ax.set_yticklabels(abbr, fontsize=7.5)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Share of true class", fontsize=8); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_confusion.png"), dpi=300); plt.close(fig)
print("figures written")
