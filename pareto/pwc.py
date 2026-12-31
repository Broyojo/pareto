"""Papers with Code, from the copy in Every Eval Ever -> data/pwc.json. Drops results copied from Artificial Analysis or ARC Prize.
usage: pwc CHECKOUT/data/paperswithcode data/pwc.json
"""
import json,pathlib,re,sys,collections
from concurrent.futures import ProcessPoolExecutor
def one(p):
    d=json.loads(pathlib.Path(p).read_text());m=d['model_info'];a=m.get('additional_details') or {};out=[]
    for e in d.get('evaluation_results') or []:
        c=e.get('metric_config') or {};s=e.get('source_data') or {};u=s.get('url') or [];x=s.get('additional_details') or {}
        out.append((e.get('evaluation_name'),c.get('metric_name') or c.get('evaluation_description'),a.get('raw_model_name') or m.get('name'),m.get('id'),(e.get('score_details') or {}).get('score'),c.get('lower_is_better'),e.get('evaluation_timestamp'),' '.join(u) if isinstance(u,list) else str(u),s.get('dataset_name')))
    return out
if __name__=='__main__':
    fs=[str(p) for p in pathlib.Path(sys.argv[1]).rglob('*.json')]
    with ProcessPoolExecutor(6) as ex: R=[r for x in ex.map(one,fs,chunksize=400) for r in x]
    bad=re.compile(r'artificial.?analysis|arcprize|arc-?agi|arc_agi|[._]aa-|aa-briefcase|gdpval-aa',re.I)
    keep=[r for r in R if not any(bad.search(str(z)) for z in r)]
    print('results',len(R),'dropped AA/ARC',len(R)-len(keep));json.dump(keep,open(sys.argv[2],'w'))
    g=collections.Counter(r[0] for r in keep);M=collections.defaultdict(set)
    for r in keep:M[r[0]].add(r[2])
    print('benchmarks',len(g),'with 5+ models',sum(len(v)>=5 for v in M.values()),'models',len({r[2] for r in keep}))
