import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
tm = d[["template", "label"]].drop_duplicates().reset_index(drop=True)
par = list(range(len(tm)))
def find(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
toks = [t.lower().split() for t in tm.template]
for i in range(len(tm)):
    for j in range(i + 1, len(tm)):
        if tm.label[i] != tm.label[j]: continue
        a, b = toks[i], toks[j]
        diff = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
        if diff <= 1: par[find(i)] = find(j)
tm["family"] = [tm.template[find(i)] for i in range(len(tm))]
print("families:", tm.family.nunique())
print(tm.groupby("label").family.nunique().to_string())
for f, g in tm.groupby("family"):
    if len(g) > 1: print(" |", " / ".join(g.template))
d = d.merge(tm[["template", "family"]], on="template")
d.to_csv(sys.argv[2], index=False)
