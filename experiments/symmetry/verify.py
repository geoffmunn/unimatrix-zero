import sys
from itertools import combinations
for path in sys.argv[1:]:
    rows=[[int(x) for x in l.split()] for l in open(path) if l.strip()]
    ok=all(len(r)==10 and len(set(r))==10 and 1<=min(r) and max(r)<=20 for r in rows)
    masks=[sum(1<<(x-1) for x in r) for r in rows]
    cov=bytearray(1<<20)
    for m in masks:
        cov[m]=1
        ins=[b for b in range(20) if m>>b&1]; outs=[b for b in range(20) if not m>>b&1]
        for a in ins:
            for b in outs: cov[m^(1<<a)|(1<<b)]=1
    miss=sum(1 for c in combinations(range(20),10) if not cov[sum(1<<b for b in c)])
    print(path,"lines",len(masks),"distinct",len(set(masks)),"well-formed",ok,"uncovered draws",miss)
