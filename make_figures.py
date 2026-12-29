from __future__ import annotations
import json,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def main():
 root=Path('.');res=root/'results';out=root/'figures';out.mkdir(exist_ok=True);rows=json.loads((res/'metrics.json').read_text());methods=sorted({r['method'] for r in rows});
 plt.figure(figsize=(10,6),dpi=300)
 for m in methods:
  traces=[]
  for r in [x for x in rows if x['method']==m]:
   vals=[float(z.get('val_utility',z.get('current_score',0))) for z in r.get('trajectory',[])]
   if vals:traces.append(vals)
  if traces:
   n=min(map(len,traces));a=np.array([v[:n] for v in traces]);a=np.maximum.accumulate(a,axis=1);x=np.arange(1,n+1);mu=a.mean(0);sd=a.std(0);plt.plot(x,mu,label=m);plt.fill_between(x,mu-sd,mu+sd,alpha=.15)
 plt.xlabel('Evaluation step');plt.ylabel('Best-so-far validation utility');plt.title('Learning curves (best-so-far validation utility, mean +/- SD)');plt.legend(fontsize=7);plt.tight_layout();plt.savefig(out/'learning_curves.png',dpi=300);plt.close()
 x=np.arange(len(methods));w=.36;idv=[np.mean([r['test_id']['utility'] for r in rows if r['method']==m]) for m in methods];ood=[np.mean([r['test_ood']['utility'] for r in rows if r['method']==m]) for m in methods];plt.figure(figsize=(11,6),dpi=300);plt.bar(x-w/2,idv,w,label='test_id utility');plt.bar(x+w/2,ood,w,label='test_ood utility');plt.xticks(x,methods,rotation=35,ha='right');plt.ylabel('Utility');plt.legend();plt.tight_layout();plt.savefig(out/'final_comparison.png',dpi=300);plt.close()
 drift=json.loads((res/'drift_summary.json').read_text());plt.figure(figsize=(10,6),dpi=300)
 for m,color in [('RSI_Heuristic','tab:blue'),('RSI_Meta','tab:orange')]:
  ts=[[z['val_utility'] for z in d['trajectory']] for d in drift if d['method']==m];a=np.array(ts);x=np.arange(1,a.shape[1]+1);mu=a.mean(0);sd=a.std(0);plt.plot(x,mu,label=m,color=color);plt.fill_between(x,mu-sd,mu+sd,color=color,alpha=.2)
 plt.axvline(80,color='black',ls='--');plt.xlabel('Evaluation step');plt.ylabel('Validation utility');plt.title('Drift adaptation');plt.legend();plt.tight_layout();plt.savefig(out/'drift_adaptation.png',dpi=300);plt.close()
 plt.figure(figsize=(10,6),dpi=300);qs=[]
 for p in res.glob('q_history_meta_*.jsonl'):
  for line in p.read_text(encoding='utf-8').splitlines():
   try:qs.append(json.loads(line).get('q_after',0) or 0)
   except:pass
 plt.plot(np.arange(len(qs)),qs);plt.xlabel('Meta update');plt.ylabel('Q credit');plt.title('RSI Meta Q evolution');plt.tight_layout();plt.savefig(out/'q_evolution.png',dpi=300);plt.close()
if __name__=='__main__':main()
