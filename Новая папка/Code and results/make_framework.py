import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK, INK2 = "#191919", "#666666"
F1, F2, F3 = "#e8f1fc", "#fdeee6", "#e3f6f1"
fig, ax = plt.subplots(figsize=(7.4, 4.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Serif"
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=INK2, lw=0.8))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.6, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=6.6, color=INK, linespacing=1.35)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=1, shrinkB=1))
box(1, 45, 29, 13, "1. Corpus", "Synthetic Uzbek appeals\n6,000 rows · 12 classes\n2,073 unique strings", F1)
box(35.5, 45, 29, 13, "2. Template recovery", "markers & clauses stripped →\n99 surface templates →\n67 paraphrase families", F1)
box(70, 45, 29, 13, "3. Evaluation protocols", "A: random 70/15/15\nB: de-duplicated random 5-fold\nC99: template-disjoint\nC: family-disjoint 5-fold × 3", F1)
arrow(30.6, 51.5, 35, 51.5); arrow(65.1, 51.5, 69.5, 51.5)
box(1, 23.5, 47, 16.5, "4a. Statistical branch", "Uzbek preprocessing P0→P4: lowercasing,\napostrophe normalisation, stop/discourse-word\nremoval, light suffix stripping\nTF-IDF word 1–2-grams | char 2–5-grams\nMNB · LR · linear SVM", F2)
box(52, 23.5, 47, 16.5, "4b. Contextual branch", "raw text (and P2–P4 for ablation)\nsub-word tokenizer (WordPiece / SentencePiece)\nfine-tuned encoders:\nmBERT · XLM-R base · BERTbek · TahrirchiBERT\nsame folds, fixed hyper-parameters", F3)
arrow(84.5, 44.6, 75.5, 40.6); arrow(84.5, 44.6, 24.5, 40.6)
box(1, 1.5, 98, 16, "5. Analysis", "macro-F1 / accuracy (mean ± SD over 15 folds) · Wilcoxon signed-rank on paired folds · McNemar on pooled predictions\ntemplate-level bootstrap 95% CI · component ablation · robustness to typos and discourse markers\nconfusion / error analysis · tokenizer fertility", "#f2f2f2")
arrow(24.5, 23.1, 40, 17.9); arrow(75.5, 23.1, 60, 17.9)
fig.tight_layout(); fig.savefig("fig/fig_framework.png", dpi=300)
