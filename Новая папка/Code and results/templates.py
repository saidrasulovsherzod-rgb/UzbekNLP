import sys,re,difflib,collections,pandas as pd
df=pd.read_csv(sys.argv[1])
PREF=r"^(ochig'i|rosti|umuman|to'g'risi),\s*"
def core(t):
    t=t.strip(); t=re.sub(PREF,"",t,flags=re.I)
    t=re.split(r",\s*",t)[0]     # drop trailing duration clause
    return t[0].upper()+t[1:] if t else t
df["core"]=df.text.map(core)
cnt=df.core.value_counts()
print("distinct cores:",len(cnt))
print(cnt.describe())
print(cnt[cnt>=8].shape, cnt[cnt<8].shape)
# suffixes
suf=df.text.str.extract(r",\s*([^,]+)$")[0].dropna()
print(suf.value_counts().head(15))
