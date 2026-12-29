"""Feedback-directed mutations over the structured EVOLVE-BLOCK."""
from __future__ import annotations
import ast, json, random, re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
PARAM_RANGES={'MAX_STEPS':(1,9,int),'RETRY_LIMIT':(0,3,int),'FAIL_FALLBACK_MODE':(0,1,int),'PLAN_MODE':(0,2,int),'VERIFY_POLICY':(0,2,int),'CONFIDENCE_THRESHOLD':(.35,.82,float),'VERIFY_RECOVERY_MODE':(0,2,int),'USE_MEMORY':(0,1,int),'MEMORY_TTL':(0,5,int),'STALE_CHECK_MODE':(0,2,int)}
for b in range(4):
    for t in ('LOOKUP','CALCULATOR','SORT','VERIFY'): PARAM_RANGES[f'B{b}_{t}_WEIGHT']=(0.2,2.5,float)
@dataclass
class Edit:
    source:str; rule:str; trigger_error:str; param:str; old:Any; new:Any; note:str; action:str|None=None; state_key:str|None=None

def _values(source):
    source=source.lstrip('\ufeff'); tree=ast.parse(source); lines=source.splitlines(); start=end=None
    for i,line in enumerate(lines):
        if 'EVOLVE-BLOCK-START' in line:start=i+1
        elif 'EVOLVE-BLOCK-END' in line:end=i
    out={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and start is not None and start<=node.lineno-1<(end or len(lines)) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and isinstance(node.value,ast.Constant) and type(node.value.value) in (int,float):out[node.targets[0].id]=node.value.value
    return out

def _replace(source,param,value):
    lines=source.splitlines(keepends=True);start=end=None
    for i,line in enumerate(lines):
        if 'EVOLVE-BLOCK-START' in line:start=i+1
        elif 'EVOLVE-BLOCK-END' in line:end=i
    pat=re.compile(rf'^(\s*{re.escape(param)}\s*=\s*)([^#\n]+)(.*)$')
    for i in range(start or 0,end if end is not None else len(lines)):
        match=pat.match(lines[i].rstrip('\r\n'))
        if match:
            token=str(int(value)) if isinstance(value,int) else f'{float(value):.4f}'.rstrip('0').rstrip('.')
            lines[i]=match.group(1)+token+match.group(3)+('\n' if lines[i].endswith('\n') else '')
            return ''.join(lines)
    raise ValueError(param)

def _clamp(param,value):
    lo,hi,typ=PARAM_RANGES[param]; value=max(lo,min(hi,value)); return int(round(value)) if typ is int else round(float(value),4)

def global_random_edit(source,rng):
    """Sample every legal dimension independently for true global random search."""
    values=_values(source); candidate=source; changed=[]
    for param,(lo,hi,typ) in PARAM_RANGES.items():
        new=rng.randint(int(lo),int(hi)) if typ is int else round(rng.uniform(float(lo),float(hi)),4)
        if new!=values[param]:changed.append(param)
        candidate=_replace(candidate,param,new)
    return Edit(candidate,'R_GLOBAL','global_random_search','all',values,None,f'global sample changed {len(changed)} dimensions',action='global_random',state_key=str(len(changed)))

class FeedbackGuidedMutator:
    def __init__(self,explore_rate=.15): self.explore_rate=explore_rate; self.rejected={}
    def register_rejection(self, source, edit):
        self.rejected.setdefault(hash(source), set()).add(edit.action or edit.rule)
    def random_edit(self,source,rng):
        values=_values(source); param=rng.choice(list(PARAM_RANGES)); old=values[param]; lo,hi,typ=PARAM_RANGES[param]
        new=rng.randint(int(lo),int(hi)) if typ is int else _clamp(param,old+rng.uniform(-.35,.35))
        if new==old:new=_clamp(param,old+(.2 if old<hi else -.2))
        return Edit(_replace(source,param,new),'R0','random_exploration',param,old,new,'bounded local exploration',action='random_exploration')
    @staticmethod
    def _magnitude(metrics,key):
        value=metrics.get(key,0.0) or 0.0
        if isinstance(value,dict): return max([float(x) for x in value.values()] or [0.0])
        return float(value)
    def _dominant(self,metrics):
        keys=('error_wrong_tool_rate','silent_error_missed_rate','stale_memory_rate','missing_retry_rate','multi_step_failure_rate','budget_exceeded_rate','unnecessary_verify_rate','error_repeated_query_rate')
        return max(keys,key=lambda k:self._magnitude(metrics,k))
    def mutate(self,source,metrics,rng):
        blocked=self.rejected.get(hash(source),set())
        if rng.random()<self.explore_rate:return self.random_edit(source,rng)
        values=_values(source); key=self._dominant(metrics); rate=self._magnitude(metrics,key)
        if rate<=0:return self.random_edit(source,rng)
        if key=='error_wrong_tool_rate':
            buckets=metrics.get('wrong_tool_by_bucket',{}) or {}; b=max(buckets,key=buckets.get); pred=metrics.get('wrong_tool_by_bucket_pred',{}).get(b,{}) or {}; req=metrics.get('wrong_tool_by_bucket_req',{}).get(b,{}) or {}; pred_tool=max(pred,key=pred.get) if pred else 'lookup'; req_tool=max(req,key=req.get) if req else 'lookup'
            if pred_tool==req_tool:req_tool={'lookup':'calculator','calculator':'sort','sort':'lookup','verify':'lookup'}[pred_tool]
            p1=f'B{b}_{pred_tool.upper()}_WEIGHT'; p2=f'B{b}_{req_tool.upper()}_WEIGHT'; new_source=_replace(source,p1,_clamp(p1,values[p1]-.25)); new_source=_replace(new_source,p2,_clamp(p2,values[p2]+.25))
            if 'route_sync' in blocked:
                # A rejected route edit must not be proposed forever on the
                # same parent. Fall through to a different nonzero feedback.
                for alt in ('silent_error_missed_rate','stale_memory_rate','missing_retry_rate','multi_step_failure_rate','budget_exceeded_rate'):
                    if self._magnitude(metrics,alt)>0:
                        key=alt; break
                else:
                    return self.random_edit(source,rng)
            else:
                return Edit(new_source,'R_ROUTE',key,p1+'+'+p2,(values[p1],values[p2]),(_clamp(p1,values[p1]-.25),_clamp(p2,values[p2]+.25)),'directional bucket route sync',action='route_sync')
        choices={
            'silent_error_missed_rate':('VERIFY_POLICY',lambda v:_clamp('VERIFY_POLICY',max(v,1)),'enable confidence verification'),
            'stale_memory_rate':('STALE_CHECK_MODE',lambda v:_clamp('STALE_CHECK_MODE',2 if v!=2 else 1),'change stale check'),
            'missing_retry_rate':('RETRY_LIMIT',lambda v:_clamp('RETRY_LIMIT',v+1),'increase bounded retries'),
            'multi_step_failure_rate':('PLAN_MODE',lambda v:_clamp('PLAN_MODE',max(v,1)),'enable planning'),
            'budget_exceeded_rate':('MAX_STEPS',lambda v:_clamp('MAX_STEPS',v+1),'increase step budget'),
            'unnecessary_verify_rate':('VERIFY_POLICY',lambda v:_clamp('VERIFY_POLICY',v-1),'reduce verification cost'),
            'error_repeated_query_rate':('USE_MEMORY',lambda v:_clamp('USE_MEMORY',1),'enable memory'),
        }
        param,fn,note=choices[key]; old=values[param]; new=fn(old)
        if param.lower() in blocked:
            return self.random_edit(source,rng)
        if new==old:return self.random_edit(source,rng)
        return Edit(_replace(source,param,new),'R_'+key,key,param,old,new,note,action=param.lower())

def write_log(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as handle:handle.write(json.dumps(record,ensure_ascii=False)+'\n')
