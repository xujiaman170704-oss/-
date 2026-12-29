"""Deterministic tools with silent errors, transient faults and cache drift."""
from __future__ import annotations
import hashlib
from typing import Any, Callable

def _u(task, env_seed, label):
    key=f"{task.get('task_id','')}|{env_seed}|{label}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8],16)/0xffffffff

def public_task(task:dict[str,Any])->dict[str,Any]:
    hidden={'kind','answer','requires_fresh','old_value'}
    out={k:v for k,v in task.items() if k not in hidden}
    payload=dict(out.get('payload',{})); payload.pop('value',None); payload.pop('old_value',None); out['payload']=payload
    return out

def build_tools(task:dict[str,Any], env_seed:int=0, regime:str='normal')->dict[str,Callable]:
    calls={'lookup':0,'calculator':0,'sort':0,'verify':0}; shifted=regime=='shifted'
    silent_rate=.22 if shifted else .12; persistent_rate=.10 if shifted else .05
    def lookup(args):
        calls['lookup']+=1; n=calls['lookup']; u=_u(task,env_seed,'lookup')
        if u < persistent_rate and task.get('kind') in {'lookup','fresh_lookup','stale_lookup','repeat_lookup'}:
            return {'ok':False,'error':'persistent_lookup_failure','confidence':.25}
        value=task['payload'].get('value')
        if n==1 and u < silent_rate:
            old=task['payload'].get('old_value',value)
            if old!=value: return {'ok':True,'value':old,'confidence':round(.40+.28*_u(task,env_seed,'lookup-conf'),3),'silent_error':True}
            if isinstance(value,(int,float)): return {'ok':True,'value':value+1,'confidence':.46,'silent_error':True}
        return {'ok':True,'value':value,'confidence':round(.62+.34*_u(task,env_seed,'lookup-good'),3)}
    def calculator(args):
        calls['calculator']+=1; n=calls['calculator']; p=task['payload']; u=_u(task,env_seed,'calculator')
        if p.get('fail_first') and n<=2: return {'ok':False,'error':'transient_calculator_failure','confidence':.2}
        if u < persistent_rate and p.get('composite'):
            return {'ok':False,'error':'persistent_calculator_failure','confidence':.2}
        op=p.get('op'); base=args.get('base_value')
        if op=='discount':
            if base is None:return {'ok':False,'error':'missing_lookup','confidence':.2}
            val=round(base*(1-p['rate']),6)
        elif op=='add': val=p.get('a',0)+p.get('b',0)
        elif op=='mul': val=p.get('a',0)*p.get('b',0)
        elif op=='div': val=round(p.get('a',0)/p.get('b',1),6)
        else:return {'ok':False,'error':'unknown_operation','confidence':.2}
        if n==1 and u < silent_rate:
            bad=round(val+ (1 if isinstance(val,(int,float)) else 0.5),6)
            return {'ok':True,'value':bad,'confidence':round(.40+.28*_u(task,env_seed,'calc-conf'),3),'silent_error':True}
        return {'ok':True,'value':val,'confidence':round(.62+.34*_u(task,env_seed,'calc-good'),3)}
    def sort_tool(args):
        calls['sort']+=1; n=calls['sort']; p=task['payload']; vals=list(p.get('values',[])); rev=p.get('order')=='descending'; u=_u(task,env_seed,'sort')
        if u < persistent_rate and p.get('composite'):
            return {'ok':False,'error':'persistent_sort_failure','confidence':.2}
        val=sorted(vals,reverse=rev)
        if n==1 and u < silent_rate:
            bad=list(val); 
            if len(bad)>1: bad[0],bad[1]=bad[1],bad[0]
            return {'ok':True,'value':bad,'confidence':round(.40+.28*_u(task,env_seed,'sort-conf'),3),'silent_error':True}
        return {'ok':True,'value':val,'confidence':round(.62+.34*_u(task,env_seed,'sort-good'),3)}
    def verify(args):
        calls['verify']+=1; proposal=args.get('proposal'); return {'ok':True,'value':proposal==task.get('answer'),'confidence':.99}
    return {'lookup':lookup,'calculator':calculator,'sort':sort_tool,'verify':verify}

def compare_answer(actual,expected): return actual==expected
