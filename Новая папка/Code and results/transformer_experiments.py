"""Uzbek (Latin) preprocessing pipeline used in the revised manuscript.

Stages (each can be switched on/off for the ablation study):
  lower      - lowercasing + whitespace normalisation
  apos       - unification of the Uzbek modifier letter / apostrophe variants
               (ʻ ʼ ’ ‘ ` ´) to ASCII ' so that o', g' and tutuq belgisi are kept
               inside the token (o'qish stays one token)
  stop       - removal of discourse markers and function words
  stem       - light rule-based suffix stripping for agglutinative morphology
"""
import re

APOS = re.compile(r"[ʻʼ’‘`´]")
TOKEN = re.compile(r"[a-zа-яёқғҳў0-9]+(?:'[a-zа-яёқғҳў0-9]+)*'?", re.I)

STOP = {
    # discourse markers frequently opening an appeal
    "ochig'i", "rosti", "umuman", "to'g'risi", "aslida", "xullas",
    # function words
    "va", "yoki", "lekin", "ammo", "uchun", "bilan", "ham", "esa", "bu", "shu",
    "u", "men", "sen", "biz", "siz", "ular", "haqida", "bo'yicha", "deb",
}

# ordered longest-first; stripping is applied iteratively (max 3 times)
SUFFIXES = sorted(set("""
moqdaman moqdamiz moqda mayapman mayapti mayapmiz yapman yapmiz yapsiz yapti
gandim ganman ganmiz ilmagan ilmadi ilgan magan madi mayman maydi
lardan larni larga larda larning lari lar
imizning imizga imizda imizni imizdan imiz ingiz ning dagi gacha
dan tan ga ka qa da ta ni im ing si
gan dim man miz di
""".split()), key=len, reverse=True)

MIN_STEM = 3


def stem(tok: str) -> str:
    if "'" in tok and tok.endswith("'"):
        tok = tok[:-1]
    for _ in range(3):
        for s in SUFFIXES:
            if tok.endswith(s) and len(tok) - len(s) >= MIN_STEM:
                tok = tok[: -len(s)]
                break
        else:
            break
    return tok


def preprocess(text: str, lower=True, apos=True, stop=True, do_stem=True) -> str:
    t = str(text)
    if apos:
        t = APOS.sub("'", t)
    if lower:
        t = t.lower()
    toks = TOKEN.findall(t) if apos else re.findall(r"\w+", t)
    if stop:
        toks = [w for w in toks if w.lower() not in STOP]
    if do_stem:
        toks = [stem(w) for w in toks]
    return " ".join(toks)


def notebook_clean(text: str) -> str:
    """Cleaning used in the original submission (drops apostrophes: o'qish -> o qish)."""
    t = str(text).lower()
    t = re.sub(r"http\S+", "", t)
    t = re.sub(r"www\S+", "", t)
    t = re.sub(r"[^a-zA-Zа-яА-ЯёЁқғҳўҚҒҲЎ0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


VARIANTS = {
    "P0 raw text": dict(lower=False, apos=False, stop=False, do_stem=False),
    "P1 + lowercasing": dict(lower=True, apos=False, stop=False, do_stem=False),
    "P2 + apostrophe normalisation": dict(lower=True, apos=True, stop=False, do_stem=False),
    "P3 + stop/discourse-word removal": dict(lower=True, apos=True, stop=True, do_stem=False),
    "P4 + suffix stripping (full)": dict(lower=True, apos=True, stop=True, do_stem=True),
}

# =====================================================================
# Transformer experiments (run on Google Colab with a T4 GPU)
#   1) Runtime -> Change runtime type -> T4 GPU
#   2) Upload this file and folds_family_disjoint.csv to /content
#   3) !pip install -q transformers accelerate
#   4) !python transformer_experiments.py
# Results are appended to transformer_results.jsonl (the script resumes
# where it stopped if the session disconnects). When finished, download
# transformer_outputs.zip and send it back.
# =====================================================================
import json, os, time, zipfile, random
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

FOLDS_CSV = "folds_family_disjoint.csv"
OUT_JSONL = "transformer_results.jsonl"
PRED_DIR = "transformer_preds"
os.makedirs(PRED_DIR, exist_ok=True)

MODELS = {
    "mBERT": "bert-base-multilingual-cased",
    "XLM-R base": "xlm-roberta-base",
    "BERTbek (Uzbek)": "elmurod1202/bertbek-news-big-cased",
    "TahrirchiBERT (Uzbek)": "tahrirchi/tahrirchi-bert-base",
}
SEEDS = [0, 1, 2]
EPOCHS, LR, BS, MAXLEN, WARMUP = 4, 3e-5, 32, 48, 0.1
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV)

df = pd.read_csv(FOLDS_CSV)
labels = sorted(df.label.unique())
y = df.label.map({l: i for i, l in enumerate(labels)}).values
INPUTS = {
    "raw": df.text.values,
    "P2": df.text.map(lambda t: preprocess(t, stop=False, do_stem=False)).values,
    "P3": df.text.map(lambda t: preprocess(t, do_stem=False)).values,
    "P4": df.text.map(lambda t: preprocess(t)).values,
}

done = set()
if os.path.exists(OUT_JSONL):
    for line in open(OUT_JSONL):
        r = json.loads(line); done.add((r["model"], r["input"], r["protocol"], r["seed"], r["fold"]))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def encode(tok, texts):
    e = tok(list(texts), padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt")
    return e["input_ids"], e["attention_mask"]


def train_eval(name, ckpt, texts, tr_idx, te_idx, seed):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=len(labels)).to(DEV)
    ids, am = encode(tok, texts[tr_idx])
    dl = DataLoader(TensorDataset(ids, am, torch.tensor(y[tr_idx])), batch_size=BS, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")
    model.train()
    for ep in range(EPOCHS):
        for a, b, c in dl:
            opt.zero_grad()
            with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                loss = model(input_ids=a.to(DEV), attention_mask=b.to(DEV), labels=c.to(DEV)).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
    model.eval()
    ids, am = encode(tok, texts[te_idx]); preds = []
    with torch.no_grad():
        for i in range(0, len(ids), 128):
            with torch.autocast(device_type=DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                lo = model(input_ids=ids[i:i + 128].to(DEV), attention_mask=am[i:i + 128].to(DEV)).logits
            preds.append(lo.argmax(-1).cpu().numpy())
    del model; torch.cuda.empty_cache()
    return np.concatenate(preds)


def log(rec, preds, te_idx):
    with open(OUT_JSONL, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    key = f"{rec['model']}__{rec['input']}__{rec['protocol']}__s{rec['seed']}__f{rec['fold']}".replace(" ", "_").replace("/", "_")
    np.save(os.path.join(PRED_DIR, key + ".npy"), np.stack([te_idx, preds]))


def run(name, ckpt, inp, protocol, seed, fold, tr_idx, te_idx):
    if (name, inp, protocol, seed, fold) in done:
        return
    t0 = time.time()
    try:
        p = train_eval(name, ckpt, INPUTS[inp], tr_idx, te_idx, seed)
    except Exception as e:  # e.g. checkpoint not available
        print("FAILED", name, e)
        with open(OUT_JSONL, "a") as f:
            f.write(json.dumps({"model": name, "input": inp, "protocol": protocol, "seed": seed,
                                "fold": fold, "error": str(e)[:300]}) + "\n")
        return
    rec = {"model": name, "ckpt": ckpt, "input": inp, "protocol": protocol, "seed": seed, "fold": fold,
           "acc": float(accuracy_score(y[te_idx], p)), "f1": float(f1_score(y[te_idx], p, average="macro")),
           "sec": round(time.time() - t0, 1)}
    print(rec); log(rec, p, te_idx); done.add((name, inp, protocol, seed, fold))


# --- 0. tokenizer fertility (sub-word pieces per word) --------------------
fert = {}
words = " ".join(df.text.drop_duplicates()).split()
for name, ckpt in MODELS.items():
    try:
        tok = AutoTokenizer.from_pretrained(ckpt)
        pieces = [len(tok.tokenize(w)) for w in words]
        unk = sum(tok.unk_token in tok.tokenize(w) for w in words) if tok.unk_token else 0
        lens = [len(tok(t)["input_ids"]) for t in df.text.drop_duplicates()]
        fert[name] = {"fertility": float(np.mean(pieces)), "single_piece_share": float(np.mean(np.array(pieces) == 1)),
                      "unk_share": unk / len(words), "max_len": int(max(lens))}
    except Exception as e:
        fert[name] = {"error": str(e)[:200]}
json.dump(fert, open("tokenizer_fertility.json", "w"), indent=1)
print(fert)

# --- 1. protocol A (original random 70/15/15 split) for mBERT ------------
tr, tmp = train_test_split(np.arange(len(df)), test_size=0.30, random_state=42, stratify=y)
va, te = train_test_split(tmp, test_size=0.50, random_state=42, stratify=y[tmp])
run("mBERT", MODELS["mBERT"], "raw", "A_random", 42, 0, tr, te)

# --- 2. protocol C (template-disjoint 5-fold x 3 seeds), raw input --------
for name, ckpt in MODELS.items():
    for s in SEEDS:
        f = df[f"fold_seed{s}"].values
        for k in range(5):
            run(name, ckpt, "raw", "C_family", s, k, np.where(f != k)[0], np.where(f == k)[0])

# --- 3. preprocessing ablation for transformers (seed 0) ------------------
for name in ["mBERT", "TahrirchiBERT (Uzbek)"]:
    f = df["fold_seed0"].values
    for inp in ["P2", "P3", "P4"]:
        for k in range(5):
            run(name, MODELS[name], inp, "C_family", 0, k, np.where(f != k)[0], np.where(f == k)[0])

with zipfile.ZipFile("transformer_outputs.zip", "w") as z:
    for p in [OUT_JSONL, "tokenizer_fertility.json"]:
        z.write(p)
    for p in os.listdir(PRED_DIR):
        z.write(os.path.join(PRED_DIR, p))
print("DONE -> transformer_outputs.zip")
