"""Run complete 160-budget experiments with full split metrics and drift logs."""
from __future__ import annotations
import argparse, json, statistics
from pathlib import Path
from baselines import baseline_zero, random_walk, random_search
from evo import run, evaluate

def all_split_metrics(source,root,seed):
    out={}
    for name,reg in [('train','normal'),('val','normal'),('test_id','normal'),('test_ood','shifted')]: out[name]=evaluate(source,root/f'{name}_tasks.json',root,seed,regime=reg)
    return out

def row(method,seed,source,root,evaluations,train_score,val_score,candidate_id=None,trajectory=None):
    metrics=all_split_metrics(source,root,seed)
    return {'method':method,'seed':seed,'evaluations':evaluations,'candidate_id':candidate_id,'train':metrics['train'],'val':metrics['val'],'test_id':metrics['test_id'],'test_ood':metrics['test_ood'],'trajectory':trajectory or []}

def auc_and_slices(trajectory):
    vals=[float(x.get('val_utility',x.get('current_score',0))) for x in trajectory]
    if not vals:return {'auc':None,'budget_slices':{}}
    best=[];current=-float('inf')
    for value in vals: current=max(current,value);best.append(current)
    area=lambda x:sum((x[i-1]+x[i])/2 for i in range(1,len(x)))/max(1,len(x)-1)
    return {'online_auc':area(vals),'best_so_far_auc':area(best),'auc':area(best),'online_budget_slices':{str(k):vals[min(k-1,len(vals)-1)] for k in (20,60,120,160)},'best_so_far_budget_slices':{str(k):best[min(k-1,len(best)-1)] for k in (20,60,120,160)}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--seeds',default='7,17,27,37,47');p.add_argument('--budget',type=int,default=160);a=p.parse_args();root=Path(a.root).resolve();results=root/'results';results.mkdir(exist_ok=True);seeds=[int(x) for x in a.seeds.split(',') if x.strip()];rows=[]
    for seed in seeds:
        b0=baseline_zero(root,seed); rows.append(row('B0_initial',seed,b0['source'],root,1,b0['train_score'],b0['val_score'],trajectory=b0['trajectory']))
        b1=random_walk(root,seed,a.budget,results/f'mutation_log_B1_random_walk_{seed}.jsonl'); rows.append(row('B1_random_walk',seed,b1['source'],root,a.budget,b1['train_score'],b1['val_score'],trajectory=b1['trajectory']))
        b2=random_search(root,seed,a.budget,results/f'mutation_log_B2_random_search_{seed}.jsonl'); rows.append(row('B2_random_search',seed,b2['source'],root,a.budget,b2['train_score'],b2['val_score'],trajectory=b2['trajectory']))
        for method,guided,elite,strategy,final_mode in [('A1_no_feedback',False,1,'heuristic','best'),('A2_no_elitism',True,0,'heuristic','last'),('RSI_Heuristic',True,1,'heuristic','best'),('RSI_Meta',True,1,'meta','best')]:
            rr=run(seed,root,a.budget,guided,elite,strategy,results/f'mutation_log_{method}_{seed}.jsonl',final_mode=final_mode); (results/f'best_{method}_{seed}.py').write_text(rr['best_source'],encoding='utf-8'); rows.append(row(method,seed,rr['best_source'],root,a.budget,rr['best_train_score'],rr['best_val_score'],rr['best_candidate_id'],rr['trajectory']))
    drift=[]
    for seed in seeds:
        for method,strategy in [('RSI_Heuristic','heuristic'),('RSI_Meta','meta')]:
            rr=run(seed,root,a.budget,True,1,strategy,results/f'mutation_log_drift_{method}_{seed}.jsonl',regime_schedule=lambda step:'normal' if step<=80 else 'shifted',final_mode='last'); traj=rr['trajectory']; vals=[x['val_utility'] for x in traj]; stage2=vals[80:]; drift.append({'method':method,'seed':seed,'evaluations':a.budget,'trajectory':traj,'stage2_min_val_utility':min(stage2),'stage2_recovery_final_val_utility':stage2[-1],'final_test_ood':evaluate(rr['last_source'],root/'test_ood_tasks.json',root,seed,'shifted'),'final_test_id':evaluate(rr['last_source'],root/'test_id_tasks.json',root,seed,'normal')})
    for r in rows:r['curve']=auc_and_slices(r['trajectory'])
    (results/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');(results/'drift_summary.json').write_text(json.dumps(drift,indent=2),encoding='utf-8')
    summary={}
    for method in sorted({r['method'] for r in rows}):
        rs=[r for r in rows if r['method']==method]; summary[method]={'n':len(rs),'evaluations':[r['evaluations'] for r in rs],'train':{k:statistics.mean(r['train'][k] for r in rs) for k in ('utility','success_rate','verified_rate','avg_steps','retry_rate','budget_exceeded_rate')},'val':{k:statistics.mean(r['val'][k] for r in rs) for k in ('utility','success_rate','verified_rate','avg_steps','retry_rate','budget_exceeded_rate')},'test_id':{k:statistics.mean(r['test_id'][k] for r in rs) for k in ('utility','success_rate','verified_rate','avg_steps','retry_rate','budget_exceeded_rate')},'test_ood':{k:statistics.mean(r['test_ood'][k] for r in rs) for k in ('utility','success_rate','verified_rate','avg_steps','retry_rate','budget_exceeded_rate')},'online_auc_mean':statistics.mean(r['curve']['online_auc'] for r in rs if r['curve']['online_auc'] is not None),'online_auc_sd':statistics.stdev([r['curve']['online_auc'] for r in rs]) if len(rs)>1 else 0.0,'best_so_far_auc_mean':statistics.mean(r['curve']['best_so_far_auc'] for r in rs if r['curve']['best_so_far_auc'] is not None),'best_so_far_auc_sd':statistics.stdev([r['curve']['best_so_far_auc'] for r in rs]) if len(rs)>1 else 0.0,'budget_slices':{k:statistics.mean(r['curve']['best_so_far_budget_slices'][k] for r in rs) for k in ('20','60','120','160')}}
    (results/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps({'rows':len(rows),'methods':list(summary)},indent=2))
if __name__=='__main__':main()
