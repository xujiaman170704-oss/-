"""Contextual UCB Meta mutator with complete bidirectional actions and masking."""
from __future__ import annotations
import math, random
from typing import Any
from mutator import Edit, PARAM_RANGES, _replace, _values, _clamp
ERRORS=('error_wrong_tool_rate','silent_error_missed_rate','stale_memory_rate','missing_retry_rate','multi_step_failure_rate','budget_exceeded_rate','unnecessary_verify_rate','error_repeated_query_rate')
BASE_ACTIONS=(
 ('memory_on','USE_MEMORY',1),('memory_off','USE_MEMORY',-1),('stale_mode_up','STALE_CHECK_MODE',1),('stale_mode_down','STALE_CHECK_MODE',-1),
 ('fallback_on','FAIL_FALLBACK_MODE',1),('fallback_off','FAIL_FALLBACK_MODE',-1),('recovery_up','VERIFY_RECOVERY_MODE',1),('recovery_down','VERIFY_RECOVERY_MODE',-1),
 ('threshold_up','CONFIDENCE_THRESHOLD',.08),('threshold_down','CONFIDENCE_THRESHOLD',-.08),('plan_mode_up','PLAN_MODE',1),('plan_mode_down','PLAN_MODE',-1),
 ('verify_policy_up','VERIFY_POLICY',1),('verify_policy_down','VERIFY_POLICY',-1),('ttl_up','MEMORY_TTL',1),('ttl_down','MEMORY_TTL',-1),
 ('retry_up','RETRY_LIMIT',1),('retry_down','RETRY_LIMIT',-1),('max_steps_up','MAX_STEPS',1),('max_steps_down','MAX_STEPS',-1),
 ('verify_recovery_on','COMPOSITE',1),('cost_control','COMPOSITE',-1),
 ('route_down_pred','ROUTE',-.25),('route_up_req','ROUTE',.25),('route_sync','ROUTE',1),
)
class MetaMutator:
    def __init__(self,epsilon=.12,eta=.3,forget=.97):
        self.epsilon=epsilon; self.eta=eta; self.forget=forget; self.q={}; self.counts={}; self.updates=[]; self.context_calls=0
    def _magnitude(self,metrics,key):
        value=metrics.get(key,0.0) or 0.0
        if isinstance(value,dict): return max([float(v) for v in value.values()] or [0.0])
        return float(value)
    def _context(self,metrics,rng):
        self.context_calls+=1; positive=[e for e in ERRORS if self._magnitude(metrics,e)>0]
        if not positive:return 'error_wrong_tool_rate'
        ranked=sorted(positive,key=lambda e:self._magnitude(metrics,e),reverse=True)
        # Context exploration is deterministic through the run RNG and prevents a single metric from starving Q rows.
        if rng.random()<.18 and len(ranked)>1:return ranked[(self.context_calls//3)%len(ranked)]
        return ranked[0]
    def _state(self,source):
        v=_values(source)
        return '|'.join([f"steps={int(v['MAX_STEPS'])}",f"retry={int(v['RETRY_LIMIT'])}",f"verify={int(v['VERIFY_POLICY'])}",f"memory={int(v['USE_MEMORY'])}",f"stale={int(v['STALE_CHECK_MODE'])}",f"plan={int(v['PLAN_MODE'])}"])
    def _route_target(self,metrics):
        buckets=metrics.get('wrong_tool_by_bucket',{}) or {}; b=max(buckets,key=buckets.get) if buckets else '0'; pred=metrics.get('wrong_tool_by_bucket_pred',{}).get(b,{}) or {}; req=metrics.get('wrong_tool_by_bucket_req',{}).get(b,{}) or {}
        pred_tool=max(pred,key=pred.get) if pred else 'lookup'; req_tool=max(req,key=req.get) if req else 'lookup'
        if pred_tool==req_tool:req_tool={'lookup':'calculator','calculator':'sort','sort':'lookup','verify':'lookup'}[pred_tool]
        return b,pred_tool,req_tool
    def _apply(self,source,action,metrics):
        values=_values(source)
        if action in {'route_down_pred','route_up_req','route_sync'}:
            b,pred,req=self._route_target(metrics); p1=f'B{b}_{pred.upper()}_WEIGHT';p2=f'B{b}_{req.upper()}_WEIGHT';new=source
            if action in {'route_down_pred','route_sync'}:new=_replace(new,p1,_clamp(p1,values[p1]-.25))
            if action in {'route_up_req','route_sync'}:new=_replace(new,p2,_clamp(p2,values[p2]+.25))
            return new, p1+'+'+p2
        if action=='verify_recovery_on':
            new=_replace(source,'VERIFY_POLICY',1);new=_replace(new,'VERIFY_RECOVERY_MODE',1);return new,'VERIFY_POLICY+VERIFY_RECOVERY_MODE'
        if action=='cost_control':
            new=_replace(source,'VERIFY_POLICY',0);new=_replace(new,'MAX_STEPS',_clamp('MAX_STEPS',values['MAX_STEPS']-1));return new,'VERIFY_POLICY+MAX_STEPS'
        entry=next((x for x in BASE_ACTIONS if x[0]==action),None)
        if entry is None:return source,'none'
        _,param,delta=entry;old=values[param];new=_clamp(param,old+delta);return (_replace(source,param,new),param) if new!=old else (source,param)
    def _row(self,error,state):
        key=f'{error}|{state}'; names=[a[0] for a in BASE_ACTIONS]
        self.q.setdefault(key,{name:0.0 for name in names});self.counts.setdefault(key,{name:0 for name in names});return self.q[key],self.counts[key]
    def _valid_actions(self,source,metrics):
        valid=[]
        for action,_,_ in BASE_ACTIONS:
            new,param=self._apply(source,action,metrics)
            if new!=source:valid.append((action,new,param))
        return valid
    def _choose(self,error,state,valid,rng):
        row,counts=self._row(error,state)
        if rng.random()<self.epsilon:return rng.choice(valid)
        total=sum(counts[a] for a,_,_ in valid)+1
        scored=[]
        for action,new,param in valid:
            scored.append((row[action]+math.sqrt(2.0*math.log(total+1)/(counts[action]+1)),action,new,param))
        best=max(x[0] for x in scored); return rng.choice([(a,n,p) for score,a,n,p in scored if abs(score-best)<1e-12])
    def mutate(self,source,metrics,rng):
        error=self._context(metrics,rng);state=self._state(source);valid=self._valid_actions(source,metrics)
        if not valid:
            raise RuntimeError('Meta action mask found no valid action')
        action,new,param=self._choose(error,state,valid,rng)
        return Edit(new,f'META:{action}',error,param,None,None,f'masked UCB action {action}',action=action,state_key=state)
    def update(self,error,state,action,reward):
        if not error or not state or not action:return None
        row,counts=self._row(error,state)
        for key in row:row[key]*=self.forget
        reward=max(-1.0,min(1.0,float(reward)));old=row.get(action,0.0);row[action]=(1-self.eta)*old+self.eta*reward;counts[action]=counts.get(action,0)+1;self.updates.append({'error':error,'state':state,'action':action,'old_q':old,'new_q':row[action],'reward':reward});return row[action]
    def snapshot(self):return {key:{action:{'q':value,'count':self.counts[key][action]} for action,value in row.items()} for key,row in self.q.items()}
