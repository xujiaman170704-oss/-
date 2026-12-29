"""Equal-budget baselines with real per-evaluation trajectories."""
from __future__ import annotations
import random
from pathlib import Path
from typing import Any
from evo import evaluate
from mutator import FeedbackGuidedMutator, global_random_edit, _values, write_log

def _record(path, step, train, val, action, delta, changed_dims):
    write_log(path, {'eval_step':step,'train_utility':train['utility'],'val_utility':val['utility'],'current_score':val['utility'],'best_val_score':None,'action':action,'delta':delta,'errors':train.get('error_counts',{}),'changed_dims':changed_dims})

def baseline_zero(root,seed):
    source=(root/'agent_harness.py').read_text(encoding='utf-8'); train=evaluate(source,root/'train_tasks.json',root,seed); val=evaluate(source,root/'val_tasks.json',root,seed)
    return {'method':'B0_initial','seed':seed,'source':source,'train':train,'val':val,'train_score':train['utility'],'val_score':val['utility'],'evaluations':1,'trajectory':[{'eval_step':1,'train_utility':train['utility'],'val_utility':val['utility'],'current_score':val['utility'],'best_val_score':val['utility'],'action':'initial','delta':0.0,'errors':train.get('error_counts',{}),'changed_dims':0}]}

def random_walk(root,seed,budget=160,log_path=None):
    rng=random.Random(seed); source=(root/'agent_harness.py').read_text(encoding='utf-8'); mut=FeedbackGuidedMutator(); trajectory=[]; prev=None
    for step in range(1,budget+1):
        edit=mut.random_edit(source,rng); source=edit.source; train=evaluate(source,root/'train_tasks.json',root,seed); val=evaluate(source,root/'val_tasks.json',root,seed); delta=val['utility']-(prev if prev is not None else val['utility']); prev=val['utility']; trajectory.append({'eval_step':step,'train_utility':train['utility'],'val_utility':val['utility'],'current_score':val['utility'],'best_val_score':max(x['val_utility'] for x in trajectory+[{'val_utility':val['utility']}]),'action':edit.action,'delta':delta,'errors':train.get('error_counts',{}),'changed_dims':1})
        if log_path:_record(log_path,step,train,val,edit.action,delta,1)
    return {'method':'B1_random_walk','seed':seed,'source':source,'train_score':train['utility'],'val_score':val['utility'],'evaluations':budget,'trajectory':trajectory,'train':train,'val':val}

def random_search(root,seed,budget=160,log_path=None):
    rng=random.Random(seed); base=(root/'agent_harness.py').read_text(encoding='utf-8'); candidates=[]; trajectory=[]; best_val=-1.0
    for step in range(1,budget+1):
        edit=global_random_edit(base,rng); train=evaluate(edit.source,root/'train_tasks.json',root,seed); val=evaluate(edit.source,root/'val_tasks.json',root,seed); best_val=max(best_val,val['utility']); candidates.append((val['utility'],edit.source,train,val,edit)); trajectory.append({'eval_step':step,'train_utility':train['utility'],'val_utility':val['utility'],'current_score':val['utility'],'best_val_score':best_val,'action':'global_random','delta':val['utility']-best_val,'errors':train.get('error_counts',{}),'changed_dims':int(edit.state_key)})
        if log_path:_record(log_path,step,train,val,'global_random',val['utility']-best_val,int(edit.state_key))
    best_val,source,train,val,edit=max(candidates,key=lambda x:x[0]); return {'method':'B2_random_search','seed':seed,'source':source,'train_score':train['utility'],'val_score':best_val,'evaluations':budget,'trajectory':trajectory,'train':train,'val':val}
