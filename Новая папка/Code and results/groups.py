import sys,re,difflib,pandas as pd,numpy as np
df=pd.read_csv(sys.argv[1])
PREF=r"^(ochig'i|rosti|umuman|to'g'risi),\s*"
def core(t):
    t=re.sub(PREF,"",t.strip(),flags=re.I); t=re.split(r",\s*",t)[0]
    return t[:1].upper()+t[1:]
df["core"]=df.text.map(core)
base={}
for lab,g in df.groupby("label"):
    c=g.core.value_counts(); base[lab]=list(c[c>=8].index)
def nearest(row):
    best=max(base[row.label],key=lambda b:difflib.SequenceMatcher(None,row.core.lower(),b.lower()).ratio())
    return best, difflib.SequenceMatcher(None,row.core.lower(),best.lower()).ratio()
r=df.apply(nearest,axis=1,result_type="expand"); df["template"]=r[0]; df["sim"]=r[1]
print(df.sim.describe()); print((df.sim<0.8).sum())
print(df[df.sim<0.8][["text","template","sim"]].head(20).to_string())
print(df.groupby("label").template.nunique())
df[["text","label","template"]].to_csv("data/appeals_with_templates.csv",index=False)
