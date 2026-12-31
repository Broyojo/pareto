"""For each board reported by 2+ papers: does one paper sit well above the other once model capability is allowed for?"""
import csv,json,collections,statistics as st,numpy as np
from pareto import wide,data
caps=json.load(open('data/caps.json')); K={}
for n,v in caps.items(): K.setdefault(wide.key(n),v if isinstance(v,(int,float)) else v[0])
lg=lambda p:np.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99)))
B=collections.defaultdict(lambda:collections.defaultdict(list))
for r in csv.DictReader(open('data/collected/results.csv')):
    if not r['score']: continue
    k=wide.key(r['model'])
    if k in K: B[r['benchmark']][r['source']].append((K[k],lg(float(r['score'])),r['model'],r['score']))
out=[]
for b,P in B.items():
    P={s:v for s,v in P.items() if len(v)>=3}
    if len(P)<2: continue
    x=np.array([a for v in P.values() for a,*_ in v]);src=[s for s,v in P.items() for _ in v];y=np.array([z[1] for v in P.values() for z in v])
    # common slope within papers
    xm={s:np.mean([a[0] for a in v]) for s,v in P.items()};ym={s:np.mean([a[1] for a in v]) for s,v in P.items()}
    dx=np.array([a-xm[s] for a,s in zip(x,src)]);dy=np.array([a-ym[s] for a,s in zip(y,src)])
    sl=max(0,(dx@dy)/(dx@dx+1e-9)); sl=min(sl,.25); sd=np.sqrt(np.mean((dy-sl*dx)**2))+.15
    off={s:ym[s]-sl*xm[s] for s in P};m=st.median(off.values())
    lo,hi=min(off,key=off.get),max(off,key=off.get);d=off[hi]-off[lo]
    out.append((d,d/sd,b,lo,len(P[lo]),hi,len(P[hi]),len(P)))
out.sort(reverse=True);print(len(out),'boards with 2+ papers')
for d,z,b,lo,nl,hi,nh,n in out[:70]:
    f=lambda s:' '.join(f'{m}:{y}' for _,_,m,y in B[b][s][:3])
    if d>1: print(f'{d:.1f} z{z:.1f} {b} [{n}] LOW {lo}({nl}) {f(lo)} | HIGH {hi}({nh}) {f(hi)}')
