"""Deterministic equal-budget evolution with validation traces and drift gating."""
from __future__ import annotations
import argparse, json, random, tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from mutator import Edit, FeedbackGuidedMutator, write_log
from meta_mutator import MetaMutator

def evaluate(source:str,tasks:Path,root:Path,env_seed:int=0,regime:str='normal'):
    with tempfile.TemporaryDirectory(prefix='harness-rsi-') as tmp:
        path=Path(tmp)/'agent_harness.py'; path.write_text(source,encoding='utf-8')
        from evaluate import evaluate as evaluate_file
        return evaluate_file(path,tasks,env_seed=env_seed,regime=regime)
@dataclass
class Candidate:
    cid:str; source:str; score:float; train_metrics:dict[str,Any]; val_metrics:dict[str,Any]; gen:int; parent:str|None=None; edit:Edit|None=None

def run(seed:int,root:Path,budget:int=160,guided:bool=True,elite:int=1,strategy='heuristic',log_path:Path|None=None,regime_schedule=None,final_mode='best'):
    rng=random.Random(seed); source=(root/'agent_harness.py').read_text(encoding='utf-8'); train_path=root/'train_tasks.json'; val_path=root/'val_tasks.json'; mut=MetaMutator() if strategy=='meta' else FeedbackGuidedMutator(); random_mut=FeedbackGuidedMutator(); archive=[];current=None;best_val=-1.0;last_regime=None;trajectory=[]
    log_path=log_path or root/'results'/f'mutation_log_{strategy}_{seed}.jsonl';log_path.parent.mkdir(parents=True,exist_ok=True);log_path.unlink(missing_ok=True);qpath=root/'results'/f'q_history_meta_{seed}.jsonl';
    if strategy=='meta':qpath.unlink(missing_ok=True)
    for step in range(1,budget+1):
        regime=regime_schedule(step) if regime_schedule else 'normal'
        if current is not None and regime!=last_regime:
            parent_train=evaluate(current.source,train_path,root,seed,regime); parent_val=evaluate(current.source,val_path,root,seed,regime); current.train_metrics=parent_train;current.val_metrics=parent_val;current.score=parent_val['utility']
            write_log(log_path,{'eval_step':step,'event':'stage_parent_reeval','regime':regime,'parent_id':current.cid,'parent_val_utility':parent_val['utility'],'parent_success_rate':parent_val['success_rate'],'parent_avg_steps':parent_val['avg_steps']})
        last_regime=regime
        parent=current
        if step==1:
            candidate_source=source; edit=None
        else:
            edit=(mut.mutate(parent.source,parent.train_metrics,rng) if guided else random_mut.random_edit(parent.source,rng));candidate_source=edit.source
        train_metrics=evaluate(candidate_source,train_path,root,seed,regime);val_metrics=evaluate(candidate_source,val_path,root,seed,regime);score=float(val_metrics['utility']); delta=score-(parent.score if parent else score)
        cand=Candidate(f'{strategy}-{seed}-{step:03d}',candidate_source,score,train_metrics,val_metrics,step,parent.cid if parent else None,edit);archive.append(cand)
        accepted = current is None or (elite and score>current.score) or not elite
        if accepted: current=cand
        elif strategy=='heuristic' and edit is not None:
            mut.register_rejection(parent.source, edit)
        best_val=max(best_val,score)
        if strategy=='meta' and edit and parent:
            q=mut.update(edit.trigger_error,edit.state_key,edit.action,delta);write_log(qpath,{'eval_step':step,'error':edit.trigger_error,'state':edit.state_key,'action':edit.action,'reward':round(delta,8),'q_after':q,'q_snapshot':mut.snapshot()})
        row={'eval_step':step,'train_utility':train_metrics['utility'],'val_utility':val_metrics['utility'],'current_score':score,'best_val_score':best_val,'action':edit.action if edit else 'initial','delta':delta,'errors':train_metrics.get('error_counts',{}),'success_rate':val_metrics['success_rate'],'avg_steps':val_metrics['avg_steps'],'retry_rate':val_metrics['retry_rate'],'budget_exceeded_rate':val_metrics['budget_exceeded_rate'],'candidate_id':cand.cid,'regime':regime}
        trajectory.append(row);write_log(log_path,row)
    val_scores=[(c.val_metrics['utility'],c) for c in archive];best_val_score,best=max(val_scores,key=lambda x:x[0]);endpoint=current if final_mode=='last' else best
    return {'seed':seed,'evaluations':budget,'best_train_score':max(c.train_metrics['utility'] for c in archive),'best_val_score':best_val_score,'best_candidate_id':endpoint.cid,'best_source':endpoint.source,'last_source':current.source if current else source,'archive':archive,'trajectory':trajectory}

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=7);p.add_argument('--root',default='.');p.add_argument('--budget',type=int,default=160);p.add_argument('--guided',action='store_true');p.add_argument('--strategy',choices=('heuristic','meta'),default='heuristic');a=p.parse_args();r=run(a.seed,Path(a.root).resolve(),a.budget,a.guided,strategy=a.strategy);print(json.dumps({k:v for k,v in r.items() if k not in {'archive','best_source','last_source','trajectory'}},indent=2))
if __name__=='__main__':main()
