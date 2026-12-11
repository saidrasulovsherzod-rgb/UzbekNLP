"""Build the revised manuscript from the original .docx and the experiment results.

python build_article.py orig.docx out/ fig/ revised.docx
Highlight: Y = yellow (Reviewer 1), G = green (Reviewer 2).
[[...]] = red placeholder (transformer results pending / author input needed).
"""
import sys, os, re, json, copy
import numpy as np
import docx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uzprep import SUFFIXES
NSUF = len(SUFFIXES)
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_COLOR_INDEX, WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ORIG, OUT, FIG, DST = sys.argv[1:5]
R = json.load(open(os.path.join(OUT, "classic_results.json")))
TS = os.path.join(OUT, "transformer_summary.json")
T = json.load(open(TS)) if os.path.exists(TS) else None
HL = {"Y": WD_COLOR_INDEX.YELLOW, "G": WD_COLOR_INDEX.BRIGHT_GREEN, None: None}
TR_MODELS = ["mBERT", "XLM-R base", "BERTbek (Uzbek)", "TahrirchiBERT (Uzbek)"]
CL = ["TF-IDF word + MNB", "TF-IDF word + LR", "TF-IDF word + SVM", "TF-IDF char + SVM", "TF-IDF word+char + SVM"]
BEST = R["best_classic"]


# ------------------------------------------------------------------ formatting helpers
def f3(x): return f"{x:.3f}"
def ms(v): return f"{v[0]:.3f} ± {v[1]:.3f}"
def pfmt(p):
    if p is None: return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"
def tv(path, fmt=ms):
    """transformer value or placeholder"""
    cur = T
    try:
        for k in path: cur = cur[k]
        return fmt(cur)
    except Exception:
        return "[[Colab]]"

tC = (T or {}).get("protocolC", {})
best_tr = max(tC, key=lambda m: tC[m]["f1"][0]) if tC else None
_ml = [v_.get("max_len") for v_ in (T or {}).get("fertility", {}).values() if isinstance(v_, dict) and v_.get("max_len")]
MAXLEN_NOTE = f"the longest text needs {max(_ml)} tokens, so no text was truncated" if _ml else "[[verify from Colab: longest tokenized text]]"


# ------------------------------------------------------------------ references (numbered by first citation)
REFS = {
 "guleria": "Guleria P, Frnda J, Srinivasu PN. NLP based text classification using TF-IDF enabled fine-tuned long short-term memory: an empirical analysis. <i>Array</i>. 2025;27:100467. doi:10.1016/j.array.2025.100467",
 "pmgov": "Virtual Reception of the President of the Republic of Uzbekistan. Available online: https://pm.gov.uz [[accessed on: date]]",
 "sentiuz": "Allanazarova S, Rabbimov I, Elova D. SentiUzNet: a domain-independent sentiment lexicon for Uzbek and its application in machine learning models. In: <i>2025 International Conference on Computer Science and Engineering (UBMK)</i>. IEEE; 2025:1622-1627. doi:10.1109/UBMK67458.2025.11206996",
 "roziyeva": "Ro‘ziyeva G, Otaxonova B, Shaazizova M. Text classification for social networks: solving short text and informal language problems. doi:10.1007/978-3-031-95296-8_11",
 "duridi": "Duridi T, Jaber A, Martínez P. Arabic hate speech detection based on BERT models variants. <i>Egypt Inform J</i>. 2025;32.",
 "mali": "Mali MK, Pawar RR, Shinde SA, et al. Automatic detection of cyberbullying behaviour on social media using stacked Bi-GRU attention with BERT model. <i>Expert Syst Appl</i>. 2025;262:125641. doi:10.1016/j.eswa.2024.125641",
 "fati": "Fati SM, Mahdi MA, Hazber MAG, et al. Enhancing multi-class cyberbullying classification with hybrid feature extraction and transformer-based models. <i>Comput Model Eng Sci</i>. 2025;143(2):2109-2131. doi:10.32604/cmes.2025.063092",
 "altawil": "Al Tawil A, Almazaydeh L, Qawasmeh D, Qawasmeh B, Alshinwan M, Elleithy K. Comparative analysis of machine learning algorithms for email phishing detection using TF-IDF, Word2Vec, and BERT. <i>Comput Mater Contin</i>. 2025;81(2):3395-3412. doi:10.32604/cmc.2024.057279",
 "gomes": "Gomes L, da Silva Torres R, Côrtes ML. BERT- and TF-IDF-based feature extraction for long-lived bug prediction in FLOSS: a comparative study. <i>Inf Softw Technol</i>. 2023;160:107217. doi:10.1016/j.infsof.2023.107217",
 "kobert": "Lee H, Hwang YS, Kim YJ, Park Y, Jo HS. Experience of cardiovascular and cerebrovascular disease surgery patients: sentiment analysis using the Korean bidirectional encoder representations from transformers (KoBERT). <i>JMIR Med Inform</i>. 2025;13:e65127. doi:10.2196/65127",
 "ddosbert": "Le TTH, Heo S, Cho J, Kim H. DDoSBERT: fine-tuning variant text classification bidirectional encoder representations from transformers for DDoS detection. <i>Comput Netw</i>. 2025;262:111150. doi:10.1016/j.comnet.2025.111150",
 "haq": "Haq I, Qiu W, Guo J, Tang P. Correction of whitespace and word segmentation in noisy Pashto text using CRF. <i>Speech Commun</i>. 2023;153:102970. doi:10.1016/j.specom.2023.102970",
 "banglalem": "Islam MF, Hasan J, Islam MA, Dewan P, Rahman MS. BanglaLem: a transformer-based Bangla lemmatizer with an enhanced dataset. <i>Syst Soft Comput</i>. 2025;7:200244. doi:10.1016/j.sasc.2025.200244",
 "devlin": "Devlin J, Chang MW, Lee K, Toutanova K. BERT: pre-training of deep bidirectional transformers for language understanding. In: <i>Proceedings of NAACL-HLT 2019</i>. Association for Computational Linguistics; 2019:4171-4186. doi:10.18653/v1/N19-1423",
 "xlmr": "Conneau A, Khandelwal K, Goyal N, et al. Unsupervised cross-lingual representation learning at scale. In: <i>Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics</i>. 2020:8440-8451. doi:10.18653/v1/2020.acl-main.747",
 "kuriyozov23": "Kuriyozov E, Salaev U, Matlatipov S, Matlatipov G. Text classification dataset and analysis for Uzbek language. arXiv:2302.14494. 2023. doi:10.48550/arXiv.2302.14494",
 "bertbek": "Kuriyozov E, Vilares D, Gómez-Rodríguez C. BERTbek: a pretrained language model for Uzbek. In: <i>Proceedings of the 3rd Annual Meeting of the Special Interest Group on Under-resourced Languages (SIGUL 2024)</i>. ELRA; 2024:33-44.",
 "uzbert": "Mansurov B, Mansurov A. UzBERT: pretraining a BERT model for Uzbek. arXiv:2108.09814. 2021. doi:10.48550/arXiv.2108.09814",
 "tahrirchi": "Mamasaidov M, Shopulatov A. TahrirchiBERT base. 2023. Available online: https://huggingface.co/tahrirchi/tahrirchi-bert-base",
 "bbpos": "Bobojonova L, Akhundjanova A, Ostheimer P, Fellenz S. BBPOS: BERT-based part-of-speech tagging for Uzbek. arXiv:2501.10107. 2025. doi:10.48550/arXiv.2501.10107",
 "gorman": "Gorman K, Bedrick S. We need to talk about standard splits. In: <i>Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics</i>. 2019:2786-2791. doi:10.18653/v1/P19-1267",
 "sogaard": "Søgaard A, Ebert S, Bastings J, Filippova K. We need to talk about random splits. In: <i>Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics</i>. 2021:1823-1832. doi:10.18653/v1/2021.eacl-main.156",
 "kapoor": "Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. <i>Patterns</i>. 2023;4(9):100804. doi:10.1016/j.patter.2023.100804",
 "rust": "Rust P, Pfeiffer J, Vulić I, Ruder S, Gurevych I. How good is your tokenizer? On the monolingual performance of multilingual language models. In: <i>Proceedings of ACL-IJCNLP 2021</i>. 2021:3118-3135. doi:10.18653/v1/2021.acl-long.243",
 "dietterich": "Dietterich TG. Approximate statistical tests for comparing supervised classification learning algorithms. <i>Neural Comput</i>. 1998;10(7):1895-1923. doi:10.1162/089976698300017197",
 "sklearn": "Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python. <i>J Mach Learn Res</i>. 2011;12:2825-2830.",
 "hf": "Wolf T, Debut L, Sanh V, et al. Transformers: state-of-the-art natural language processing. In: <i>Proceedings of EMNLP 2020: System Demonstrations</i>. 2020:38-45. doi:10.18653/v1/2020.emnlp-demos.6",
}
NEW_REFS = {"devlin", "xlmr", "kuriyozov23", "bertbek", "uzbert", "tahrirchi", "bbpos", "gorman", "sogaard", "kapoor", "rust", "dietterich", "sklearn", "hf"}
order = []
def cite(text):
    def rep(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        nums = []
        for k in keys:
            assert k in REFS, k
            if k not in order: order.append(k)
            nums.append(order.index(k) + 1)
        nums = sorted(nums); out = []; i = 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
            out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(str(n) for n in nums[i:j + 1]))
            i = j + 1
        return "[" + ",".join(out) + "]"
    return re.sub(r"\{c:([^}]+)\}", rep, text)


# ------------------------------------------------------------------ document
d = docx.Document(ORIG)
body = d.element.body
children = list(body.iterchildren())
ref_exemplar = copy.deepcopy(children[435])
for el in children[17:459]:
    body.remove(el)
for el in body.iter(qn("w:highlight")):   # remove highlights left from the previous round
    el.getparent().remove(el)
sectPr = body.find(qn("w:sectPr"))
TEXT_W = Cm(16)


def add_runs(p, text, hl=None, size=11, bold=False, italic=False):
    text = cite(text).replace("= < ", "< ")
    for tok in re.split(r"(<b>.*?</b>|<i>.*?</i>|\[\[.*?\]\]|<sub>.*?</sub>|<sup>.*?</sup>)", text):
        if not tok: continue
        b, it, red, sub, sup = bold, italic, False, False, False
        if tok.startswith("<b>"): tok, b = tok[3:-4], True
        elif tok.startswith("<i>"): tok, it = tok[3:-4], True
        elif tok.startswith("<sub>"): tok, sub = tok[5:-6], True
        elif tok.startswith("<sup>"): tok, sup = tok[5:-6], True
        elif tok.startswith("[["): red, b = True, True
        r = p.add_run(tok)
        r.font.name = "Times New Roman"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        r.font.size = Pt(size); r.font.bold = b; r.font.italic = it
        if sub: r.font.subscript = True
        if sup: r.font.superscript = True
        if red: r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
        if HL[hl] is not None: r.font.highlight_color = HL[hl]
    return p


def para(text, hl=None, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=11, space_after=0):
    p = d.add_paragraph()
    pf = p.paragraph_format; pf.first_line_indent = Cm(1.25) if indent else Cm(0)
    pf.space_after = Pt(space_after); pf.space_before = Pt(0); pf.alignment = align
    return add_runs(p, text, hl, size)


def heading(text, level=1, hl=None):
    p = d.add_paragraph()
    sid = "983" if level == 1 else "984"
    ps = p._p.get_or_add_pPr(); st_ = OxmlElement("w:pStyle"); st_.set(qn("w:val"), sid); ps.insert(0, st_)
    pf = p.paragraph_format; pf.space_before = Pt(12 if level == 1 else 6); pf.space_after = Pt(3); pf.first_line_indent = Cm(0)
    pf.keep_with_next = True
    add_runs(p, text, hl, 12 if level == 1 else 11, bold=(level == 1), italic=(level == 2))
    for r in p.runs: r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def caption(label, text, hl=None):
    p = d.add_paragraph(); pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER; pf.space_before = Pt(6); pf.space_after = Pt(4); pf.first_line_indent = Cm(0)
    pf.keep_with_next = label.startswith("Table")
    add_runs(p, label + " ", hl, 10, bold=True); add_runs(p, text, hl, 10)
    return p


def figure(path, label, text, hl=None, width=TEXT_W):
    p = d.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.first_line_indent = Cm(0)
    p.add_run().add_picture(path, width=width)
    caption(label, text, hl)


def table(rows, widths_cm, hl=None, note=None, first_left=True, bold_rows=()):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = 1
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths_cm[j])
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_left) else WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, str(val), hl, 9, bold=(i == 0 or i in bold_rows))
    def border(el, side, sz="8"):
        tcPr = el.get_or_add_tcPr(); bd = tcPr.find(qn("w:tcBorders"))
        if bd is None: bd = OxmlElement("w:tcBorders"); tcPr.append(bd)
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), sz); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); bd.append(e)
    for c in t.rows[0].cells: border(c._tc, "top", "12"); border(c._tc, "bottom")
    for c in t.rows[-1].cells: border(c._tc, "bottom", "12")
    trPr = t.rows[0]._tr.get_or_add_trPr(); h = OxmlElement("w:tblHeader"); h.set(qn("w:val"), "true"); trPr.append(h)
    if note:
        p = para(note, hl, indent=False, size=9, space_after=6)
    else:
        d.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def bullets(items, hl=None):
    for it in items:
        p = para(it, hl, indent=False); p.paragraph_format.left_indent = Cm(0.9); p.paragraph_format.first_line_indent = Cm(-0.5)


# ================================================================== CONTENT
pC = R["protocolC"]; pA = R["protocolA"]; pB = R["protocolB"]; pT = R["protocolC_template99"]
abl = R["ablation_protocolC_macroF1"]; rob = R["robustness"]; st = R["stats_vs_best"]; ci = R["cluster_bootstrap_CI_macroF1_seed0"]
wS, cS = "TF-IDF word + SVM", "TF-IDF char + SVM"
bf1 = pC[BEST]["f1"]; bacc = pC[BEST]["acc"]
lo_c = min(v["f1"][0] for v in pC.values()); hi_c = max(v["f1"][0] for v in pC.values())
lo_t = min(v["f1"][0] for v in pT.values()); hi_t = max(v["f1"][0] for v in pT.values())
lo_b = min(v["f1"][0] for v in pB.values()); hi_b = max(v["f1"][0] for v in pB.values())
lo_a = min(v["f1"] for v in pA.values())
v = R["vocab"]

if T and best_tr:
    btf = tC[best_tr]["f1"]; sbt = T["stats_vs_best_classic"].get(best_tr, {})
    wp = sbt.get("wilcoxon_p")
    sig = wp is not None and wp < 0.05
    better = btf[0] > bf1[0]
    if better and sig:
        tr_sentence = (f"The best fine-tuned encoder, {best_tr}, reached a macro-F1 of {ms(btf)} and significantly outperformed the best TF-IDF model "
                       f"(Wilcoxon p = {pfmt(wp)}), i.e., pre-trained contextual knowledge transfers to statements of unseen families.")
    elif better:
        tr_sentence = (f"The best fine-tuned encoder, {best_tr}, reached a macro-F1 of {ms(btf)}, numerically above the best TF-IDF model, "
                       f"but the difference was not statistically significant across the 15 folds (Wilcoxon p = {pfmt(wp)}).")
    else:
        tr_sentence = (f"None of the fine-tuned encoders outperformed the best TF-IDF model; the best encoder, {best_tr}, reached a macro-F1 of {ms(btf)} "
                       f"(Wilcoxon p = {pfmt(wp)} versus {BEST}).")
else:
    tr_sentence = "[[Transformer results (mBERT, XLM-R, BERTbek, TahrirchiBERT) to be inserted from the Colab run; the sentence is generated automatically.]]"

# ---------------- Abstract + keywords
para(f"Automatic thematic classification of citizen appeals can speed up their routing in e-government systems, but for Uzbek the evidence is limited and often obtained under evaluation settings that do not test generalisation. "
     f"This study revisits the thematic classification of Uzbek-language appeals across 12 categories using a 6,000-text synthetic corpus whose categories mirror the Virtual Reception portal of the President of Uzbekistan. "
     f"An audit of the corpus showed that it contains only {R['n_unique_texts']:,} distinct strings, generated from {R['n_templates']} surface templates belonging to {R['n_families']} paraphrase families, so that a conventional random split places {R['protocolA_test_in_train']} of 900 test texts verbatim in the training set. "
     f"Under such a split every model, including Naive Bayes, scored a macro-F1 of {lo_a:.3f} or higher. We therefore recover the templates, propose a family-disjoint cross-validation protocol (5 folds × 3 seeds), and compare TF-IDF word and character models with four fine-tuned Transformer encoders (mBERT, XLM-RoBERTa and the Uzbek-specific BERTbek and TahrirchiBERT) under identical folds, with Wilcoxon, McNemar and template-level bootstrap analyses. "
     f"When test statements come from unseen families, macro-F1 falls to {lo_c:.3f}–{hi_c:.3f} for TF-IDF models (best: word n-gram SVM, {ms(bf1)}). {tr_sentence} "
     f"An ablation of the Uzbek preprocessing pipeline shows that light suffix stripping is the only component with a substantial effect (+{abl['P4 + suffix stripping (full)'][wS][0]-abl['P3 + stop/discourse-word removal'][wS][0]:.3f} macro-F1 for the word model). "
     f"The results show that near-perfect scores on templated Uzbek corpora mainly reflect memorisation, and provide a reproducible protocol and baselines for evaluating Uzbek appeal classifiers.", "G", indent=False)
p = para("<b>Keywords:</b> Uzbek language; text classification; citizen appeals; data leakage; evaluation protocol; TF-IDF; BERT; low-resource NLP", "G", indent=False, space_after=6)

# ---------------- 1. Introduction
heading("1. Introduction")
orig_intro = [
 "With the rapid digitalization of public administration and the continuous growth of textual information, the automated processing and analysis of citizen inquiries have become increasingly important. Government portals and electronic public services generate and accumulate substantial volumes of textual data daily in the form of complaints, applications, proposals, and requests. Most of these data are available in unstructured textual formats, which makes their timely processing, thematic classification, and subsequent use in analytical and management decision-making considerably more challenging.",
 "Automated text analysis in Uzbek presents additional challenges due to the agglutinative morphological structure of the language, the considerable variability of word forms, and the limited availability of manually annotated linguistic resources. These characteristics can reduce the effectiveness of conventional text classification methods, particularly those relying on manually engineered features and surface-level linguistic representations. Consequently, there is a growing need for advanced natural language processing (NLP) approaches capable of capturing contextual and semantic relationships within Uzbek-language texts. Although research on NLP for low-resource languages has expanded considerably in recent years, Uzbek remains relatively underrepresented in studies involving advanced neural network architectures and domain-specific text classification.",
 "Automatic identification of the thematic domain of textual documents, commonly referred to as text domain classification, is an important task in natural language processing. It provides the foundation for intelligent decision support systems, information and analytical platforms, and electronic government services. Accurate classification of citizen inquiries enables their automated assignment to relevant government agencies, reduces manual processing requirements, shortens response times, and improves the efficiency of public service delivery. However, many existing NLP solutions have primarily been developed and evaluated for high-resource languages, such as English and Chinese, which limits their direct applicability to Uzbek-language administrative documents.",
]
for t_ in orig_intro: para(t_)
para("Transformer encoders such as BERT {c:devlin} and XLM-RoBERTa {c:xlmr} are the usual choice for such tasks, and Uzbek now has its own pre-trained encoders, including UzBERT {c:uzbert}, BERTbek {c:bertbek} and TahrirchiBERT {c:tahrirchi}. A fine-tuned encoder is a reasonable candidate for appeal classification for three reasons: its sub-word vocabulary can represent unseen inflected forms of agglutinative words; its pre-training gives it lexical-semantic knowledge that a model trained from a few thousand short texts cannot acquire; and it needs no hand-built feature engineering. Whether these advantages materialise, however, depends on how the model is evaluated. When the test set contains the same or nearly the same sentences as the training set, any classifier can reach almost perfect scores, and differences between models become uninformative {c:gorman,sogaard,kapoor}.", "G")
para("This problem is acute for synthetic or template-generated corpora, which are common when real administrative data cannot be shared. The corpus used in this study belongs to this category: a conventional random split places most test texts verbatim in the training data, and on such a split even a Naive Bayes classifier reaches 99.8% accuracy. Scores obtained in this way do not measure the ability of a model to classify new appeals and cannot show that one model is better than another. This study therefore builds its comparison on an evaluation protocol that excludes this form of leakage.", "Y")
para("The contributions of this study are the following:", "G")
bullets([
 f"(1) <b>A leakage audit and a family-disjoint evaluation protocol.</b> We recover the {R['n_templates']} surface templates and {R['n_families']} paraphrase families from which the 6,000 texts were generated and show how strongly random, de-duplicated random and family-disjoint splits disagree. Fold assignments are released so that later work on this corpus is comparable.",
 "(2) <b>A transparent Uzbek preprocessing pipeline with a component-wise ablation.</b> Each stage (lowercasing, apostrophe normalisation, stop- and discourse-word removal, light suffix stripping) is motivated by a property of Uzbek text and its contribution is measured separately, including a leave-one-stage-out analysis.",
 "(3) <b>A controlled comparison of statistical and contextual models.</b> Three TF-IDF classifiers, character n-gram models and four Transformer encoders, two of them Uzbek-specific, are trained on identical folds with fixed hyper-parameters and compared with paired statistical tests.",
 "(4) <b>An analysis of why models succeed or fail</b>, covering robustness to spelling errors and discourse markers, class confusions, and the sub-word fertility of the tokenizers on Uzbek appeals.",
], "G")
para("The proposed contribution is therefore methodological rather than architectural: no new network architecture is introduced. The fine-tuned encoders are standard models, and the study asks under which evaluation conditions they offer an advantage over simpler models for Uzbek appeals.", "G")

# ---------------- 2. Related work
heading("2. Related Work")
para("Recent studies in natural language processing have explored a wide range of statistical, machine learning, and deep learning approaches for text classification and linguistic analysis. These approaches differ in their ability to capture lexical, syntactic, and semantic information, particularly when applied to domain-specific and low-resource languages. The following review examines relevant studies on statistical text representation, Transformer-based architectures, language-specific preprocessing, and domain-oriented text classification, with particular emphasis on their relevance to Uzbek-language text analysis.")
para("TF-IDF representations combined with linear or recurrent models remain strong baselines in many domains {c:guleria,gomes,altawil}, while fine-tuned BERT variants dominate recent work on hate speech, cyberbullying, sentiment and security-related texts {c:duridi,mali,fati,kobert,ddosbert}. Several of these studies compare TF-IDF and BERT features directly and report that the advantage of contextual models depends on the size of the data and on the task {c:gomes,altawil}. Language-aware preprocessing, such as segmentation of noisy text or lemmatisation of morphologically rich languages, has also been shown to matter {c:haq,banglalem}. These findings come from other languages and domains, and their transfer to short Uzbek administrative texts has to be tested rather than assumed.", "G")
para("Several studies have addressed language-specific challenges in Uzbek natural language processing. Allanazarova et al. {c:sentiuz} developed SentiUzNet, a subjectivity-independent sentiment lexicon for the Uzbek language, contributing linguistic resources for sentiment analysis. Ro‘ziyeva et al. {c:roziyeva} investigated the classification of Uzbek social media texts, particularly considering the characteristics of short messages and informal language. Although these studies contribute to the development of Uzbek NLP resources and classification methods, their primary focus differs from the present research, which investigates the multiclass classification of formal administrative documents according to their thematic domains.")
para("Closest to this work, Kuriyozov et al. {c:kuriyozov23} released a news classification corpus of 512,750 Latin-script articles in 15 categories and compared logistic regression with word and character n-grams, RNN and CNN models, mBERT and BERTbek; the monolingual BERTbek obtained the best F1 (85.2%) ahead of mBERT (83.4%). BERTbek was later described in detail together with topic classification, sentiment and named-entity experiments {c:bertbek}. UzBERT {c:uzbert} was pre-trained on Cyrillic-script text, whereas TahrirchiBERT {c:tahrirchi} and BERTbek are Latin-script models; Bobojonova et al. {c:bbpos} found that monolingual Uzbek BERT models outperform mBERT on part-of-speech tagging. Rust et al. {c:rust} showed more generally that the quality of the tokenizer explains a large part of the gap between multilingual and monolingual models. None of these studies addresses citizen appeals, and none controls for near-duplicate texts across splits, which is the central issue for templated corpora {c:gorman,sogaard,kapoor}. Table 1 summarises the Uzbek-specific studies and their reported results.", "Y")
caption("Table 1.", "Uzbek text classification studies and pre-trained models relevant to this work (results as reported by the original authors).", "G")
table([
 ["Study", "Data / task", "Models", "Reported result", "Relation to this work"],
 ["Kuriyozov et al. {c:kuriyozov23}", "512,750 news articles, 15 classes; random 5:3:2 split", "LR (word/char n-grams), RNN, CNN, mBERT, BERTbek", "F1: LR word+char 75.6; mBERT 83.4; BERTbek 85.2", "News domain, long texts; no near-duplicate control"],
 ["Kuriyozov et al. {c:bertbek}", "Topic classification, sentiment, NER", "mBERT, BERTbek variants", "Topic F1: mBERT 70.72; BERTbek-News-Small 73.31", "Source of the BERTbek checkpoint used here"],
 ["Mansurov & Mansurov {c:uzbert}", "Masked-LM pre-training, Cyrillic Uzbek", "UzBERT", "Higher MLM accuracy than mBERT", "Cyrillic script; not applicable to the Latin-script corpus"],
 ["Bobojonova et al. {c:bbpos}", "POS tagging, 5-fold CV", "mBERT, TahrirchiBERT, UzBERT", "≈91% average accuracy for monolingual models", "Evidence for monolingual Latin-script encoders"],
 ["Ro‘ziyeva et al. {c:roziyeva}", "Short informal social-media texts", "Machine-learning classifiers", "–", "Short-text setting similar to appeals"],
 ["This study", "6,000 synthetic appeals, 12 classes; family-disjoint 5-fold × 3", "TF-IDF MNB/LR/SVM (word, char), mBERT, XLM-R, BERTbek, TahrirchiBERT", f"Macro-F1 (best TF-IDF) {ms(bf1)}; best encoder {tv(['protocolC', best_tr or 'x', 'f1'])}", "Leakage-controlled evaluation of appeal classification"],
], [2.6, 3.0, 3.3, 3.4, 3.4], "G", note="Scores from different corpora and protocols are not directly comparable; the table positions the studies rather than ranking them.")

# ---------------- 3. Materials and Methods
heading("3. Materials and Methods")
figure(os.path.join(FIG, "fig_framework.png"), "Figure 1.", "Overview of the study: corpus audit and template recovery, evaluation protocols, the statistical and contextual classification branches, and the analyses applied to both.", "G")
heading("3.1. Corpus", 2, "Y")
para(f"The corpus contains 6,000 short Uzbek (Latin script) texts in 12 thematic categories with exactly 500 texts per category. The category labels follow the thematic rubrics used by the Virtual Reception portal of the President of the Republic of Uzbekistan {{c:pmgov}}. The texts are <b>synthetic</b>: they imitate citizen appeals but were not collected from the portal. [[Authors: state how the base statements were written or generated (e.g., written by the authors, or produced with a language model and checked by a linguist), and by whom the perturbations were applied.]]", "Y")
para(f"Because the generation procedure determines what a classifier can learn, the corpus was analysed before any experiment (Table 2). Only {R['n_unique_texts']:,} of the 6,000 rows are distinct strings. Each text consists of a base statement, optionally preceded by one of four discourse markers (<i>ochig'i</i>, <i>rosti</i>, <i>umuman</i>, <i>to'g'risi</i>, roughly 'frankly', 'honestly', 'in general', 'to be honest'), optionally followed by a duration clause (e.g., <i>olti oydan bo'ldi</i>, 'it has been six months'), and in many cases altered by character-level typing errors such as transposed or dropped letters. Texts are very short ({v['avg_words_raw']:.1f} words on average). The corpus has {v['raw_lower_tokens']:,} distinct lowercased word forms.", "Y")
caption("Table 2.", "Corpus statistics obtained from the released file.", "Y")
fam = R["families_per_class"]
table([
 ["Property", "Value"],
 ["Texts / categories / texts per category", "6,000 / 12 / 500"],
 ["Distinct strings", f"{R['n_unique_texts']:,}"],
 ["Distinct strings after preprocessing (P4)", f"{R['protocolB_n']:,}"],
 ["Surface templates (base statements)", f"{R['n_templates']} ({min(R['templates_per_class'].values())}–{max(R['templates_per_class'].values())} per category)"],
 ["Paraphrase families (templates differing in one word merged)", f"{R['n_families']} ({min(fam.values())}–{max(fam.values())} per category)"],
 ["Rows that differ from their base statement (marker, clause or typo)", f"{R['n_perturbed']:,} ({100*R['variant_share']:.1f}%)"],
 ["Mean length (words), raw / after preprocessing", f"{v['avg_words_raw']:.2f} / {v['avg_tokens_processed']:.2f}"],
 ["Distinct word forms: lowercased / after stop-word removal / after suffix stripping", f"{v['raw_lower_tokens']:,} / {v['after_stop']:,} / {v['after_stem']:,}"],
], [10.5, 5.0], "Y")
para("Template recovery proceeded in three steps. First, the leading discourse marker and any trailing clause after the first comma were removed. Second, the remaining cores that occurred at least eight times within a category were taken as base statements, and every other core was assigned to the most similar base statement of the same category using the character-sequence similarity ratio (mean similarity 0.992; the 16 rows with similarity below 0.80 were lexical substitutions of the same statement). Third, templates of the same category that differ in a single word, such as <i>Litsenziya olishda muammo / masala / tashvish bor</i> ('there is a problem / an issue / a concern in obtaining a licence'), were merged into one paraphrase family. Table 3 shows one family and some of its variants.", "Y")
caption("Table 3.", "Example of a base statement and variants of it that occur in the corpus (category: Bank faoliyati, 'Banking').", "Y")
table([
 ["Text in the corpus", "Type of variation", "Count"],
 ["Kredit foizi kutilmaganda oshirib yuborilgan ('the loan interest was unexpectedly raised')", "base statement", "63"],
 ["umuman, Kredit foizi kutilmaganda oshirib yuborilgan", "discourse marker", "8"],
 ["Kredit foizi kutlimaganda oshirib yuborilgan", "letter transposition", "2"],
 ["Kreditf oizi kutilmaganda oshirib yuborilgan", "shifted word boundary", "2"],
 ["ochig'i, Kredit foizi kutilmaagnda oshirib yuborilgan", "marker + transposition", "1"],
], [9.0, 4.2, 1.6], "Y", note="In total this base statement occurs 111 times in 27 distinct spellings.")
heading("3.2. Evaluation protocols", 2, "Y")
para("Three protocols were compared, all stratified by category:", "Y")
bullets([
 f"<b>Protocol A (random split)</b> is the conventional setting: 70% training, 15% validation and 15% test (900 texts), random seed 42. After lowercasing and punctuation removal, {R['protocolA_test_in_train']} of the 900 test texts ({100*R['protocolA_test_in_train']/900:.1f}%) also occur in the training set, and all test texts belong to templates seen in training.",
 f"<b>Protocol B (de-duplicated random 5-fold)</b> removes exact duplicates after preprocessing ({R['protocolB_n']:,} unique texts remain) and applies stratified 5-fold cross-validation with three seeds. It removes exact copies but not typo variants of the same statement.",
 "<b>Protocol C (family-disjoint 5-fold, primary)</b> uses stratified group 5-fold cross-validation with the paraphrase family as the group, repeated with three seeds (15 test folds). No family, and therefore no base statement or variant of it, occurs in both the training and the test part of a fold; this was verified programmatically for every fold. The test question is thus whether a model can assign the correct category to a type of complaint it has never seen. A variant grouped by the 99 surface templates (Protocol C99) is reported as a sensitivity analysis.",
], "Y")
para("Protocol C is deliberately strict. With five to eight families per category, each training fold contains only four to seven distinct complaint types per category, so absolute scores are expected to be low. Its purpose is to rank methods by their ability to generalise, which is the property that matters when new appeals are routed, rather than to produce a headline accuracy.", "G")
heading("3.3. Uzbek preprocessing pipeline", 2, "G")
para("The pipeline is applied cumulatively, so that each stage can be evaluated by adding it to the previous one (P0–P4), and also by removing it from the full pipeline. Each stage addresses a specific property of Uzbek text:", "G")
bullets([
 "<b>P0, raw text.</b> Tokens are sequences of word characters, with no normalisation.",
 "<b>P1, lowercasing.</b> Sentence-initial capitals and inconsistent capitalisation in typed appeals create spurious variants of the same word. As in common Latin-only cleaning, words are split at apostrophes at this stage.",
 "<b>P2, apostrophe normalisation.</b> In Uzbek Latin script the letters o‘ and g‘ and the glottal stop (tutuq belgisi) are written with apostrophe-like characters (ʻ ʼ ’ ‘ `). All variants are mapped to ASCII ' and kept inside the token, so that <i>o'qish</i> ('studying') remains one token instead of being split into <i>o</i> and <i>qish</i> ('winter').",
 "<b>P3, stop- and discourse-word removal.</b> Function words (<i>va</i>, <i>bilan</i>, <i>uchun</i>, pronouns) and the opening discourse markers (<i>ochig'i</i>, <i>rosti</i>, <i>umuman</i>, <i>to'g'risi</i>) carry no information about the topic of an appeal.",
 f"<b>P4, light suffix stripping.</b> Uzbek words carry chains of plural, possessive, case and verbal suffixes (e.g., <i>kitob-lar-imiz-dan</i>, 'from our books'). A rule-based stripper removes up to three suffixes from a list of {NSUF} frequent inflectional endings, longest match first, while keeping a stem of at least three characters. It is not a full lemmatiser: it has no dictionary validation and can over- or under-strip, but it maps inflected forms such as <i>hisobimdagi</i> and <i>hisob</i> to the same stem.",
], "G")
para("The stages are motivated separately because they act on different sources of sparsity: P1 and P2 remove orthographic variation, P3 removes frequent tokens that are uninformative about the topic, and P4 reduces morphological variation. For the TF-IDF models the full pipeline (P4) is the default. Transformer encoders were fine-tuned on raw text by default, because their sub-word tokenizers were trained on unnormalised text; the effect of feeding them P2–P4 text was measured separately.", "G")
heading("3.4. Classification models", 2, "G")
para("<b>Statistical models.</b> Word unigram and bigram TF-IDF features (sublinear term frequency, L2 normalisation) were combined with multinomial Naive Bayes (α = 0.1), logistic regression (C = 10) and a linear support vector machine (C = 1). Character n-grams (2–5, within word boundaries) were used with the linear SVM, alone and concatenated with word n-grams, because character features are known to be robust to spelling errors and to unseen inflected forms. Hyper-parameters were fixed in advance and not tuned on the test folds {c:sklearn}.", "G")
para("<b>Transformer encoders.</b> Four pre-trained encoders were fine-tuned with a linear classification head on the [CLS] representation: multilingual BERT (bert-base-multilingual-cased) {c:devlin}, XLM-RoBERTa base {c:xlmr}, the Uzbek BERTbek (elmurod1202/bertbek-news-big-cased) {c:bertbek} and the Uzbek TahrirchiBERT (tahrirchi/tahrirchi-bert-base) {c:tahrirchi}. UzBERT {c:uzbert} was not included because it was pre-trained on Cyrillic script, whereas the corpus is in Latin script. The two monolingual models test whether Uzbek-specific pre-training and vocabularies help on Uzbek appeals, as reported for news classification and POS tagging {c:kuriyozov23,bbpos}.", "Y")
para(f"All encoders were trained with identical settings: AdamW (learning rate 3 × 10<sup>−5</sup>, weight decay 0.01), linear schedule with 10% warm-up, batch size 32, 4 epochs, maximum sequence length 48 sub-word tokens ({MAXLEN_NOTE}), mixed precision, and gradient clipping at 1.0. The model after the last epoch was evaluated; no checkpoint was selected on the test fold. Experiments used the Hugging Face Transformers library {{c:hf}} on an NVIDIA T4 GPU [[confirm hardware]].", "Y")
heading("3.5. Metrics and statistical analysis", 2, "Y")
para("Macro-averaged F1 is the primary metric because it weights all 12 categories equally; accuracy is also reported. Under Protocol C, results are given as mean ± standard deviation over the 15 test folds. Paired comparisons with the best TF-IDF model use (i) the two-sided Wilcoxon signed-rank test on the 15 paired fold scores, and (ii) McNemar's test with continuity correction on the pooled out-of-fold predictions of seed 0, in which each of the 6,000 texts is predicted once {c:dietterich}. Because texts of the same family are not independent, McNemar's test is anti-conservative here, and the fold-level Wilcoxon test is treated as primary. A 95% confidence interval for macro-F1 was obtained with a template-level (cluster) bootstrap: the 99 templates were resampled with replacement 1,000 times. The significance level is α = 0.05.", "Y")
heading("3.6. Reproducibility", 2, "Y")
para("Classical experiments were run with scikit-learn 1.9.1 on a CPU; all random seeds (0, 1, 2 for cross-validation, 42 for Protocol A) are fixed. The code, the template and family assignments of every text, and the fold indices of Protocol C are released together with the corpus [[repository URL]].", "Y")

# ---------------- 4. Results
heading("4. Results")
heading("4.1. Effect of the evaluation protocol", 2, "Y")
rowsP = [["Model", "A: random split", "B: de-duplicated random", "C99: template-disjoint", "C: family-disjoint"]]
for m in CL:
    rowsP.append([m, f3(pA[m]["f1"]), ms(pB[m]["f1"]), ms(pT[m]["f1"]), ms(pC[m]["f1"])])
rowsP.append(["mBERT (fine-tuned)", tv(["protocolA", "mBERT", "f1"], lambda x: f3(x[0])), "–", "–", tv(["protocolC", "mBERT", "f1"])])
caption("Table 4.", "Macro-F1 of the same models under the three evaluation protocols.", "Y")
table(rowsP, [4.4, 2.4, 3.2, 3.2, 3.0], "Y", note="A: single 900-text test set. B, C99, C: mean ± SD over 15 folds (5 folds × 3 seeds). Chance level is 0.083.")
para(f"Table 4 and Figure 2 show that the protocol, not the model, determines the score. Under the random split of the first submission every TF-IDF model reaches a macro-F1 of at least {lo_a:.3f}, and removing exact duplicates (Protocol B) changes little ({lo_b:.3f}–{hi_b:.3f}), because typo variants of the same statement remain on both sides of the split. When whole templates are held out, macro-F1 drops to {lo_t:.3f}–{hi_t:.3f}, and when whole paraphrase families are held out it drops further to {lo_c:.3f}–{hi_c:.3f}, still well above the chance level of 0.083. High accuracy obtained with a random split on this corpus is therefore a property of the split rather than of the model.", "Y")
figure(os.path.join(FIG, "fig_protocols.png"), "Figure 2.", "Macro-F1 of the TF-IDF models under the four evaluation settings. Error bars: SD over 15 folds of Protocol C.", "Y")
heading("4.2. Comparison of statistical and contextual models", 2, "G")
rowsM = [["Model", "Accuracy", "Macro-F1", "95% CI of macro-F1 (seed 0)"]]
for m in CL:
    rowsM.append([m, ms(pC[m]["acc"]), ms(pC[m]["f1"]), f"[{ci[m][0]:.3f}, {ci[m][1]:.3f}]"])
for m in TR_MODELS:
    rowsM.append([m, tv(["protocolC", m, "acc"]), tv(["protocolC", m, "f1"]), "[[Colab]]" if not T else "–"])
caption("Table 5.", "Model comparison under the family-disjoint protocol (Protocol C).", "G")
table(rowsM, [5.2, 3.2, 3.2, 4.0], "G", note="Mean ± SD over 15 folds; inputs: P4 text for TF-IDF models, raw text for Transformer encoders. CI: template-level bootstrap on the pooled seed-0 predictions.")
para(f"Among the TF-IDF models (Table 5), the word n-gram SVM obtained the highest mean macro-F1 ({ms(bf1)}; accuracy {ms(bacc)}), followed by the character n-gram SVM ({ms(pC[cS]['f1'])}) and the combined word and character SVM ({ms(pC['TF-IDF word+char + SVM']['f1'])}). Naive Bayes was the weakest model ({ms(pC['TF-IDF word + MNB']['f1'])}). The fold-to-fold standard deviation is large (about 0.10), because each test fold contains only one or two complaint types per category, and the bootstrap intervals of all SVM variants overlap. {tr_sentence}", "G")
rowsS = [["Comparison with " + BEST, "Wilcoxon p (15 folds)", "McNemar: only best correct", "McNemar: only other correct", "McNemar p"]]
for m in CL:
    if m == BEST: continue
    s_ = st[m]; rowsS.append([m, pfmt(s_["wilcoxon_p"]), str(s_["mcnemar_b01"]), str(s_["mcnemar_b10"]), pfmt(s_["mcnemar_p"])])
for m in TR_MODELS:
    s_ = (T or {}).get("stats_vs_best_classic", {}).get(m)
    rowsS.append([m] + ([pfmt(s_["wilcoxon_p"]), str(s_["mcnemar_classic_only_correct"]), str(s_["mcnemar_transformer_only_correct"]), pfmt(s_["mcnemar_p"])] if s_ else ["[[Colab]]"] * 4))
caption("Table 6.", f"Paired statistical tests against the best TF-IDF model ({BEST}) under Protocol C.", "Y")
table(rowsS, [5.0, 2.8, 2.8, 2.8, 2.2], "Y", note="McNemar counts refer to the 6,000 pooled out-of-fold predictions of seed 0.")
para(f"The paired tests (Table 6) show that the word SVM is significantly better than Naive Bayes (Wilcoxon p = {pfmt(st['TF-IDF word + MNB']['wilcoxon_p'])}) and logistic regression (p = {pfmt(st['TF-IDF word + LR']['wilcoxon_p'])}), but not than the character SVM (p = {pfmt(st[cS]['wilcoxon_p'])}; McNemar p = {pfmt(st[cS]['mcnemar_p'])}) or the combined SVM (Wilcoxon p = {pfmt(st['TF-IDF word+char + SVM']['wilcoxon_p'])}). For the combined model McNemar's test is significant (p = {pfmt(st['TF-IDF word+char + SVM']['mcnemar_p'])}) while the fold-level test is not; as explained in Section 3.5, this discrepancy reflects the dependence between texts of the same family, and we do not regard the difference as established.", "Y")
heading("4.3. Contribution of the preprocessing components", 2, "G")
rowsA = [["Configuration", "Word SVM", "Char SVM", "mBERT", "TahrirchiBERT"]]
def tab(m, inp):
    return tv(["ablation", m, inp, "f1"]) if inp else tv(["ablation", m, "raw (seed 0)", "f1"])
for lab_, key, inp in [("P0 raw text", "P0 raw text", None), ("P1 + lowercasing", "P1 + lowercasing", None),
                       ("P2 + apostrophe normalisation", "P2 + apostrophe normalisation", "P2"),
                       ("P3 + stop/discourse-word removal", "P3 + stop/discourse-word removal", "P3"),
                       ("P4 + suffix stripping (full)", "P4 + suffix stripping (full)", "P4")]:
    rowsA.append([lab_, ms(abl[key][wS]), ms(abl[key][cS]),
                  tab("mBERT", inp) if inp or lab_.startswith("P0") else "–", tab("TahrirchiBERT (Uzbek)", inp) if inp or lab_.startswith("P0") else "–"])
for lab_, key in [("Full pipeline without apostrophe normalisation", "Full pipeline without apos"),
                  ("Full pipeline without stop-word removal", "Full pipeline without stop"),
                  ("Full pipeline without suffix stripping", "Full pipeline without do_stem")]:
    rowsA.append([lab_, ms(abl[key][wS]), ms(abl[key][cS]), "–", "–"])
caption("Table 7.", "Ablation of the preprocessing pipeline under Protocol C (macro-F1).", "G")
table(rowsA, [6.0, 2.6, 2.6, 2.4, 2.6], "G", note="TF-IDF models: mean ± SD over 15 folds. Transformer encoders: seed 0 only (5 folds); their P0 row is raw text.")
gain = abl['P4 + suffix stripping (full)'][wS][0] - abl['P3 + stop/discourse-word removal'][wS][0]
para(f"Table 7 and Figure 3 show the contribution of each stage. Lowercasing improved both SVMs (word: {f3(abl['P0 raw text'][wS][0])} → {f3(abl['P1 + lowercasing'][wS][0])}). Apostrophe normalisation had no measurable effect on its own, because the corpus uses only the ASCII apostrophe; the stage is kept for real input, in which several apostrophe characters occur. Stop- and discourse-word removal gave a small gain for the character model. Suffix stripping produced the largest improvement: +{gain:.3f} macro-F1 for the word model and +{abl['P4 + suffix stripping (full)'][cS][0]-abl['P3 + stop/discourse-word removal'][cS][0]:.3f} for the character model, and removing it from the full pipeline caused the largest loss ({f3(abl['Full pipeline without do_stem'][wS][0])} versus {f3(bf1[0])}). Suffix stripping reduced the number of distinct word forms by only {100*(1-v['after_stem']/v['after_stop']):.1f}%, but it maps inflected forms in unseen families onto stems seen in training, which is precisely what family-disjoint evaluation rewards.", "G")
figure(os.path.join(FIG, "fig_ablation.png"), "Figure 3.", "Cumulative ablation of the preprocessing pipeline (Protocol C, mean over 15 folds).", "G")
heading("4.4. Robustness to discourse markers and spelling errors", 2, "G")
rowsR = [["Model", "Base statements", "Perturbed variants", "Difference"]]
for m in CL:
    rowsR.append([m, f3(rob[m]["canonical"]), f3(rob[m]["perturbed"]), f"{rob[m]['perturbed']-rob[m]['canonical']:+.3f}"])
for m in TR_MODELS:
    rr = (T or {}).get("robustness", {}).get(m)
    rowsR.append([m] + ([f3(rr["canonical"]), f3(rr["perturbed"]), f"{rr['perturbed']-rr['canonical']:+.3f}"] if rr else ["[[Colab]]"] * 3))
caption("Table 8.", f"Accuracy on texts identical to their base statement (n = {R['n_canonical']:,}) and on variants with a discourse marker, clause or typo (n = {R['n_perturbed']:,}), Protocol C.", "G")
table(rowsR, [5.6, 3.0, 3.2, 2.6], "G", note="TF-IDF: pooled over 3 seeds; Transformer encoders: seed 0.")
para(f"All TF-IDF models were less accurate on perturbed variants than on the base statements (Table 8). The character SVM lost the most ({rob[cS]['perturbed']-rob[cS]['canonical']:+.3f}), the word SVM less ({rob[wS]['perturbed']-rob[wS]['canonical']:+.3f}), and the combined model was the only one with no loss. The perturbations are thus not the main source of error under Protocol C: even unperturbed base statements of unseen families are classified correctly only about a third of the time.", "G")
heading("4.5. Error analysis", 2, "G")
pc = R["best_per_class_f1"]
eng = {"Axborot texnologiyalari va kommunikatsiyalari": "ICT", "Bank faoliyati": "Banking", "Huquqiy masalalar": "Legal", "Ijtimoiy himoya": "Social protection",
       "Ishlab chiqarish, sertifikatlash va veterinariya xizmatlari": "Production/certification/veterinary", "Mehnat va aholi bandligi": "Labour and employment",
       "Soliqlar va jarimalar": "Taxes and fines", "Ta'lim, fan va madaniyat": "Education, science and culture", "Tadbirkorlik faoliyati": "Entrepreneurship",
       "Transport masalalari": "Transport", "Turli masalalar": "Miscellaneous", "Uy-joy masalalari": "Housing"}
srt = sorted(pc.items(), key=lambda kv: -kv[1])
tc = R["top_confusions"]
figure(os.path.join(FIG, "fig_confusion.png"), "Figure 4.", f"Row-normalised confusion matrix of {BEST} under Protocol C (pooled out-of-fold predictions, seed 0).", "G", width=Cm(13))
para(f"Per-category F1 of the word SVM ranged from {srt[0][1]:.2f} ({eng[srt[0][0]]}) and {srt[1][1]:.2f} ({eng[srt[1][0]]}) to {srt[-1][1]:.2f} for {eng[srt[-1][0]]} and {eng[srt[-2][0]]} (Figure 4). Categories with a distinctive vocabulary shared by all their families (<i>nafaqa</i> 'pension, allowance' for social protection; <i>bank</i>, <i>kredit</i> for banking; <i>soliq</i> 'tax') are recognised even in unseen families. The most frequent confusions were {eng[tc[0][0]]} → {eng[tc[0][1]]} ({tc[0][2]} texts), {eng[tc[1][0]]} → {eng[tc[1][1]]} ({tc[1][2]}) and {eng[tc[2][0]]} → {eng[tc[2][1]]} ({tc[2][2]}). Some of them reflect genuine overlap between categories in the corpus: for example, <i>Ma'muriy jarima asossiz qo'yilgan</i> ('an administrative fine was imposed unjustly') is labelled as a legal matter, whereas <i>Jarima asossiz qo'yilgan deb hisoblayman</i> ('I believe the fine was imposed unjustly') is labelled as taxes and fines. Others, such as ICT appeals predicted as housing, arise because a held-out family shares no content word with the training families of its category, so the decision rests on generic words such as <i>muammo</i> ('problem') or <i>sifati</i> ('quality').", "G")
heading("4.6. Tokenization of Uzbek appeals", 2, "G")
rowsF = [["Encoder", "Sub-word tokens per word", "Words kept as one token", "Unknown-token rate"]]
for m in TR_MODELS:
    fz = (T or {}).get("fertility", {}).get(m)
    rowsF.append([m] + ([f"{fz['fertility']:.2f}", f"{100*fz['single_piece_share']:.1f}%", f"{100*fz['unk_share']:.2f}%"] if fz and "fertility" in fz else ["[[Colab]]"] * 3))
caption("Table 9.", "Tokenizer statistics on the distinct texts of the corpus.", "G")
table(rowsF, [5.0, 3.6, 3.6, 3.2], "G")
para("Table 9 relates the behaviour of the encoders to their vocabularies. A lower number of sub-word pieces per word indicates that the tokenizer represents Uzbek stems and suffixes as units rather than as arbitrary fragments, which has been linked to better downstream performance of monolingual models {c:rust}. [[Interpretation to be completed with the Colab results: compare the fertility of mBERT/XLM-R with that of BERTbek/TahrirchiBERT and relate it to Tables 5 and 8.]]", "G")

# ---------------- 5. Discussion
heading("5. Discussion")
para("The main finding is that the evaluation protocol matters more than the choice of model for this corpus. With 6,000 rows but only 67 independent complaint types, a random split measures whether a model recognises a sentence it has already seen, possibly with a typo. All models do this almost perfectly, so such a split cannot separate good models from poor ones. The family-disjoint protocol asks the question that matters for deployment, namely whether an appeal of a kind that is absent from the training data is routed to the correct category, and under this protocol the task is far from solved. This agrees with earlier warnings that random splits overestimate performance {c:gorman,sogaard} and that leakage can make complex models appear better than simple ones {c:kapoor}.", "Y")
if T and best_tr:
    disc_tr = (f"Under the family-disjoint protocol the best encoder, {best_tr}, reached {ms(tC[best_tr]['f1'])} macro-F1 against {ms(bf1)} for the word SVM. " + tr_sentence +
               " [[Authors: interpret the ranking of the multilingual and Uzbek-specific encoders with reference to Tables 5, 8 and 9.]]")
else:
    disc_tr = "[[To be completed with the Colab results: whether the fine-tuned encoders generalise better than TF-IDF models to unseen families, whether the Uzbek-specific encoders (BERTbek, TahrirchiBERT) outperform mBERT and XLM-R, and how this relates to tokenizer fertility (Table 9).]]"
para("The question of why a fine-tuned encoder should be used for this task can now be answered empirically. Its potential advantage lies in transferring knowledge from pre-training to unseen phrasings; this cannot be observed under a random split, in which TF-IDF models already score 0.998–1.000. " + disc_tr, "G")
para(f"The preprocessing pipeline contributes mainly through suffix stripping. For an agglutinative language the same stem appears with many endings, and a training set of a few hundred short texts per category covers only a small part of them; reducing words to stems raised the macro-F1 of the word model by {gain:.3f}. Lowercasing was also useful, whereas apostrophe normalisation and stop-word removal had small or no effects on this corpus. The individual components were thus not all equally necessary, and the ablation makes this visible instead of attributing the result to the framework as a whole.", "G")
para("The study has several limitations. First, the corpus is synthetic and small in terms of independent content: 67 paraphrase families of five to eleven words each. Real appeals are longer, combine several topics and are more varied, and the absolute scores reported here should not be read as estimates of performance on the portal. Second, because Protocol C holds out one or two families per category in each fold, fold-to-fold variance is high and differences of a few points between models cannot be resolved. Third, the suffix stripper is rule-based and does not validate stems against a dictionary. Finally, the category boundaries of the corpus overlap in places (unjust fines appear under legal matters, under taxes and fines, and under transport), which limits the attainable accuracy.", "Y")
para("For practitioners the results suggest two recommendations. Corpora used to train appeal classifiers should be checked for duplicates and templates before reporting results, and evaluation should hold out whole complaint types. A system intended for real use should be trained and validated on real, de-identified appeals from the portal, which is the next step of this work.", "G")

# ---------------- 6. Conclusions
heading("6. Conclusions")
para(f"This study re-evaluated the thematic classification of Uzbek-language citizen appeals on a 6,000-text synthetic corpus. An audit showed that the corpus is generated from {R['n_families']} paraphrase families and that a random split leaks most test texts into training, which yields macro-F1 of {lo_a:.3f}–1.000 for every model, including Naive Bayes. Under a family-disjoint protocol with three seeds and paired statistical tests, the best TF-IDF model, a word n-gram SVM with Uzbek suffix stripping, reached a macro-F1 of {ms(bf1)}. {tr_sentence} The component-wise ablation identified suffix stripping as the most useful preprocessing step.", "Y")
para("The contribution of the work is a leakage-controlled evaluation protocol, a measured Uzbek preprocessing pipeline and reproducible baselines for statistical and contextual classifiers. Future work will apply the same protocol to real appeals collected from the portal, extend the suffix stripper with dictionary validation, and examine longer, multi-topic appeals.", "G")

# ---------------- back matter
heading("Data Availability Statement")
para("The corpus, the template and family assignment of each text, the fold indices of all protocols and the code for all experiments are available at [[repository URL]].", "Y", indent=False)

# ---------------- references
heading("References")
for i, k in enumerate(order):
    el = copy.deepcopy(ref_exemplar)
    for r in el.findall(qn("w:r")): el.remove(r)
    sectPr.addprevious(el)
    p = docx.text.paragraph.Paragraph(el, d._body)
    add_runs(p, REFS[k], "Y" if k in NEW_REFS else None, 11)
# verify every reference was cited
unused = [k for k in REFS if k not in order]
print("references:", len(order), "unused:", unused)
d.save(DST)
print("saved", DST)
