"""Hard mechanism gate for the refactored experiment."""
from __future__ import annotations
import ast, hashlib, json, re
from pathlib import Path
from evo import evaluate, run
from mutator import _values

def flat_rates(value):
    if isinstance(value,dict):
        return all(flat_rates(v) for v in value.values())
    return isinstance(value,(int,float)) and 0.0<=float(value)<=1.0

def main():
    root=Path(__file__).parent;src=(root/'agent_harness.py').read_text(encoding='utf-8'); checks={}
    checks['harness_private_field_free']=not any(re.search(r'task\s*(?:\.get\([^)]*|\[[^]]*\])\s*.*\b'+x+r'\b',src) for x in ('kind','answer','requires_fresh','old_value'))
    opt='\n'.join((root/n).read_text(encoding='utf-8') for n in ('evo.py','mutator.py','meta_mutator.py','baselines.py')); checks['optimization_test_reads_zero']=('test_id_tasks' not in opt and 'test_ood_tasks' not in opt)
    model=root/'models'/'frozen_router.pt';before=hashlib.sha256(model.read_bytes()).hexdigest();evaluate(src,root/'train_tasks.json',7);after=hashlib.sha256(model.read_bytes()).hexdigest();checks['frozen_router_hash_unchanged']=before==after
    import agent_harness as ah
    oldmode,oldmax=ah.STALE_CHECK_MODE,ah.MAX_STEPS;ah.STALE_CHECK_MODE=1;ah.MAX_STEPS=3;h=ah.Harness();h.memory['x']={'value':1,'clock':0};h.clock=2;t={'task_id':'audit','description':'find price','payload':{'key':'x'},'memory_key':'x'};tools={n:(lambda a,n=n:{'ok':True,'value':2,'confidence':.9}) for n in ('lookup','calculator','sort','verify')};o=h.run(t,tools);checks['stale_mode_1_costs_step']=o['steps']>=1 and h.clock==3;ah.STALE_CHECK_MODE,ah.MAX_STEPS=oldmode,oldmax
    ah.PLAN_MODE=0;ah.VERIFY_POLICY=1;ah.CONFIDENCE_THRESHOLD=.8;ah.VERIFY_RECOVERY_MODE=1;ah.MAX_STEPS=5;calls={'n':0}
    def calc(a):calls['n']+=1;return {'ok':True,'value':99 if calls['n']==1 else 42,'confidence':.4}
    tools={'calculator':calc,'verify':lambda a:{'ok':True,'value':a.get('proposal')==42,'confidence':.99},'lookup':lambda a:{'ok':True,'value':1,'confidence':.9},'sort':lambda a:{'ok':True,'value':[],'confidence':.9}};rec=ah.Harness().run({'description':'compute value','payload':{'a':1,'b':2}},tools);checks['verify_recovery_corrects_silent_error']=bool(rec.get('answer')==42 and rec.get('verified') and rec.get('verification_attempted'));ah.VERIFY_POLICY=0
    rr=run(7,root,budget=5,guided=True,elite=0,strategy='heuristic',final_mode='last');checks['a2_uses_last_candidate']=rr['best_candidate_id']==rr['archive'][-1].cid
    metrics=evaluate(src,root/'train_tasks.json',7); rate_keys=('success_rate','verified_rate','retry_rate','invalid_rate','budget_exceeded_rate','missing_retry_rate','stale_memory_rate','error_repeated_query_rate','silent_error_missed_rate','unnecessary_verify_rate','error_wrong_tool_rate');checks['feedback_scale_normalized']=all(flat_rates(metrics[k]) for k in rate_keys) and flat_rates(metrics['wrong_tool_by_bucket'])
    meta=run(7,root,budget=40,guided=True,elite=1,strategy='meta'); qpath=root/'results'/'q_history_meta_7.jsonl'; qrows=[json.loads(x) for x in qpath.read_text(encoding='utf-8').splitlines()]; contexts=len({r['error'] for r in qrows}); noops=sum(r['action']=='noop' for r in qrows)/max(1,len(qrows));checks['meta_zero_noop']=noops<=.01;checks['meta_multi_context']=contexts>=4
    from baselines import random_search
    b2=random_search(root,7,20);base=_values(src); changed=[]
    for line in b2['trajectory']:
        changed.append(line.get('changed_dims',0))
    checks['b2_true_global_search']=sum(changed)/len(changed)>=5
    checks['real_curves_and_auc']=('eval_step' in (root/'evo.py').read_text(encoding='utf-8') and 'auc_and_slices' in (root/'run_experiment.py').read_text(encoding='utf-8'))
    checks['no_100pct_saturation']=metrics['success_rate']<1.0
    report={'checks':checks,'all_pass':all(checks.values()),'model_sha256':before,'meta_context_count':contexts,'meta_noop_rate':noops}
    (root/'results').mkdir(exist_ok=True);(root/'results'/'sanity_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
