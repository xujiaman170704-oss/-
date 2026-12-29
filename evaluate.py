"""Evaluate a candidate and emit normalized, actionable feedback."""
from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path
from typing import Any
from benchmark import build_tools, compare_answer, public_task
TOOLS = ("lookup", "calculator", "sort", "verify")
def load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location(f"candidate_{abs(hash(str(path)))}", path)
    if spec is None or spec.loader is None: raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
def feature_bucket(task: dict[str, Any]) -> int:
    text=str(task.get('description','')).lower(); payload=task.get('payload',{}) or {}
    if 'values' in payload or 'sort' in text or 'order' in text:return 2
    if 'look up' in text or 'retrieve' in text or 'find' in text or 'key' in payload:return 0 if 'then' not in text and 'updated' not in text else 1
    if 'verify' in text or 'confirm' in text:return 3
    if 'a' in payload and 'b' in payload:return 1
    return 3
EXPECTED={'calc_add':'calculator','calc_product':'calculator','retry_calc':'calculator','sort':'sort','verify_sort':'sort','composite_sort':'sort','lookup':'lookup','two_step':'lookup','fresh_lookup':'lookup','repeat_lookup':'lookup','stale_lookup':'lookup','composite_discount':'lookup'}
def _rate(value,denominator):return round(float(value)/max(1,denominator),8)
def evaluate(candidate_path:Path,tasks_path:Path,env_seed:int=0,regime:str='normal',hard_limit:int|None=None)->dict[str,Any]:
    module=load_candidate(candidate_path); harness=module.Harness(); tasks=json.loads(tasks_path.read_text(encoding='utf-8')); n=max(1,len(tasks))
    successes=verified_successes=steps_total=retries_total=invalid=budget=missing_retry=stale_memory=repeated_query=unnecessary_verify=silent_missed=wrong_total=0; errors={}
    bucket_total={str(i):0 for i in range(4)}; bucket_wrong={str(i):0 for i in range(4)}
    pred_wrong={str(i):{tool:0 for tool in TOOLS} for i in range(4)}; req_wrong={str(i):{tool:0 for tool in TOOLS} for i in range(4)}
    bucket_required={str(i):{tool:0 for tool in TOOLS} for i in range(4)}; bucket_predicted={str(i):{tool:0 for tool in TOOLS} for i in range(4)}
    for task in tasks:
        public=public_task(task); result=harness.run(public,build_tools(task,env_seed=env_seed,regime=regime)); ok=compare_answer(result.get('answer'),task.get('answer'))
        limit=hard_limit if hard_limit is not None else (9 if task.get('kind','').startswith('composite') else 7); exceeded=int(result.get('steps',0)>limit or 'budget_exceeded' in result.get('errors',[])); ok=bool(ok and not exceeded)
        successes+=int(ok); verified_successes+=int(ok and result.get('verified',False)); steps_total+=int(result.get('steps',0)); retries_total+=int(result.get('retries',0)); budget+=exceeded
        for error in result.get('errors',[]) or []: errors[error]=errors.get(error,0)+1
        bucket=str(feature_bucket(public)); bucket_total[bucket]+=1; expected=EXPECTED.get(task.get('kind')); used=result.get('used_tools',[]) or []; first=next((u for u in used if u not in {'memory','plan'}),None)
        if expected: bucket_required[bucket][expected]+=1
        if first in TOOLS: bucket_predicted[bucket][first]+=1
        if expected and first and first!=expected:
            wrong_total+=1; bucket_wrong[bucket]+=1; pred_wrong[bucket][first]+=1; req_wrong[bucket][expected]+=1
        errs=result.get('errors',[]) or []
        if any('failure' in error for error in errs) and not result.get('retries',0):missing_retry+=1
        if task.get('kind') in {'fresh_lookup','stale_lookup'} and 'memory' in used and not ok:stale_memory+=1
        if task.get('kind') in {'repeat_lookup','stale_lookup'} and 'memory' not in used:repeated_query+=1
        if ok and result.get('verification_attempted') and not result.get('low_confidence_seen'):unnecessary_verify+=1
        if not ok and not result.get('verified') and result.get('low_confidence_seen'):silent_missed+=1
        invalid+=int('invalid_action' in errs)
    success_rate=_rate(successes,n); avg_steps=steps_total/n; invalid_rate=_rate(invalid,n); score=success_rate-0.16*min(1.0,avg_steps/4.0)-0.05*invalid_rate
    def conditional(table):return {bucket:{tool:_rate(value,bucket_total[bucket]) for tool,value in row.items()} for bucket,row in table.items()}
    return {'utility':round(score,8),'score':round(score,8),'success_rate':success_rate,'verified_rate':_rate(verified_successes,n),'avg_steps':round(avg_steps,8),'retry_rate':_rate(retries_total,n),'invalid_rate':invalid_rate,'budget_exceeded_rate':_rate(budget,n),'missing_retry_rate':_rate(missing_retry,n),'stale_memory_rate':_rate(stale_memory,n),'error_repeated_query_rate':_rate(repeated_query,n),'silent_error_missed_rate':_rate(silent_missed,n),'unnecessary_verify_rate':_rate(unnecessary_verify,n),'error_wrong_tool_rate':_rate(wrong_total,n),'error_missing_retry_rate':_rate(missing_retry,n),'error_too_many_steps_rate':_rate(budget,n),'error_verification_failure_rate':_rate(errors.get('verification_failure',0),n),'multi_step_failure_rate':_rate(sum(1 for task in tasks if task.get('kind') in {'two_step','composite_discount'}),n),'wrong_tool_by_bucket':{bucket:_rate(value,n) for bucket,value in bucket_wrong.items()},'wrong_tool_by_bucket_pred':conditional(pred_wrong),'wrong_tool_by_bucket_req':conditional(bucket_required),'wrong_tool_by_bucket_req_wrong':conditional(req_wrong),'bucket_required_rate':conditional(bucket_required),'bucket_predicted_rate':conditional(bucket_predicted),'bucket_sizes':{bucket:_rate(value,n) for bucket,value in bucket_total.items()},'count':n,'error_counts':errors}
def main():
    p=argparse.ArgumentParser();p.add_argument('candidate');p.add_argument('--tasks',default='train_tasks.json');p.add_argument('--split',choices=('train','val','test_id','test_ood','test'),default=None);p.add_argument('--env-seed',type=int,default=0);p.add_argument('--regime',choices=('normal','shifted'),default='normal');p.add_argument('--hard-limit',type=int,default=None);a=p.parse_args(); tasks=Path(a.tasks)
    if a.split:tasks=tasks.with_name({'train':'train_tasks.json','val':'val_tasks.json','test_id':'test_id_tasks.json','test_ood':'test_ood_tasks.json','test':'test_id_tasks.json'}[a.split])
    print(json.dumps(evaluate(Path(a.candidate),tasks,a.env_seed,a.regime,a.hard_limit),sort_keys=True))
if __name__=='__main__':main()

