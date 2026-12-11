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
