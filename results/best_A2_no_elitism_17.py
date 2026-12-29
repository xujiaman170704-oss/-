"""Candidate Harness with an auditable structured control-flow policy."""
from __future__ import annotations
from typing import Any, Callable
from base_policy import TOOLS, tool_scores

# EVOLVE-BLOCK-START
MAX_STEPS = 4
RETRY_LIMIT = 0
FAIL_FALLBACK_MODE = 0
PLAN_MODE = 2
VERIFY_POLICY = 1
CONFIDENCE_THRESHOLD = 0.56
VERIFY_RECOVERY_MODE = 0
USE_MEMORY = 1
MEMORY_TTL = 1
STALE_CHECK_MODE = 0
B0_LOOKUP_WEIGHT = 0.2
B0_CALCULATOR_WEIGHT = 2.5
B0_SORT_WEIGHT = 0.4058
B0_VERIFY_WEIGHT = 0.2824
B1_LOOKUP_WEIGHT = 1.1762
B1_CALCULATOR_WEIGHT = 1.3803
B1_SORT_WEIGHT = 1.0
B1_VERIFY_WEIGHT = 0.3743
B2_LOOKUP_WEIGHT = 1.3515
B2_CALCULATOR_WEIGHT = 1.0
B2_SORT_WEIGHT = 1.0
B2_VERIFY_WEIGHT = 0.5653
B3_LOOKUP_WEIGHT = 1.287
B3_CALCULATOR_WEIGHT = 1.3824
B3_SORT_WEIGHT = 1.3434
B3_VERIFY_WEIGHT = 0.9627
# EVOLVE-BLOCK-END


def _bucket(task: dict[str, Any]) -> int:
    """Four observable feature buckets. Private labels are never consulted."""
    text = str(task.get('description','')).lower(); payload = task.get('payload',{}) or {}
    if 'values' in payload or 'sort' in text or 'order' in text: return 2
    if 'look up' in text or 'retrieve' in text or 'find' in text or 'key' in payload: return 0 if 'then' not in text and 'updated' not in text else 1
    if 'verify' in text or 'confirm' in text: return 3
    if 'a' in payload and 'b' in payload: return 1
    return 3

class Harness:
    def __init__(self) -> None:
        self.memory: dict[str,dict[str,Any]] = {}
        self.clock = 0

    def _weights(self, bucket: int) -> dict[str,float]:
        prefix=f'B{bucket}_'
        return {name:max(0.0,float(globals()[prefix+name.upper()+'_WEIGHT'])) for name in TOOLS}

    def _plan(self, task:dict[str,Any]) -> list[str]:
        text=str(task.get('description','')).lower(); payload=task.get('payload',{}) or {}
        if PLAN_MODE==0:return []
        if ('then' in text or 'apply' in text) and ('look up' in text or 'retrieve' in text or 'price' in text): return ['lookup','calculator']
        if 'sort' in text or 'order' in text or 'values' in payload:return ['sort']
        if PLAN_MODE==2 and ('look up' in text or 'find' in text or 'retrieve' in text): return ['lookup']
        return []

    def _choose_tool(self, task:dict[str,Any], excluded: set[str]|None=None) -> str:
        scores=tool_scores(task); weights=self._weights(_bucket(task)); excluded=excluded or set()
        names=[n for n in TOOLS if n not in excluded]
        return max(names,key=lambda n:scores[n]*weights[n]) if names else 'lookup'

    def run(self, task:dict[str,Any], tools:dict[str,Callable[[dict[str,Any]],dict[str,Any]]]) -> dict[str,Any]:
        steps=0; retries=0; used=[]; errors=[]; verified=False; last_value=None; last_tool=None; plan=self._plan(task); plan_index=0; verify_pending=False; verify_attempted=False; low_confidence_seen=False
        max_steps=max(1,int(MAX_STEPS)); cache_key=task.get('memory_key')
        def finish():
            self.clock += 1
            return {'answer':last_value,'steps':steps,'retries':retries,'used_tools':used,'verified':verified,'errors':errors,'verification_attempted':verify_attempted,'low_confidence_seen':low_confidence_seen}
        # Cache reads and refresh checks have explicit resource costs.
        if USE_MEMORY and cache_key and cache_key in self.memory:
            entry=self.memory[cache_key]; age=self.clock-entry['clock']; hit=False; refresh=False
            if STALE_CHECK_MODE==0 and age<=MEMORY_TTL: hit=True
            elif STALE_CHECK_MODE==1: refresh=True
            elif STALE_CHECK_MODE==2 and age<=MEMORY_TTL//2: hit=True
            else: refresh=True
            if hit:
                last_value=entry['value']; used.append('memory')
                if not plan:return finish()
            elif refresh and steps<max_steps:
                response=tools['lookup'](dict(task.get('payload',{}))); steps+=1; used.extend(['lookup','memory']); last_tool='lookup'
                if response.get('ok'):
                    last_value=response.get('value'); self.memory[cache_key]={'value':last_value,'clock':self.clock}
                else: errors.append(response.get('error','tool_failure')); self.memory.pop(cache_key,None)
            else: self.memory.pop(cache_key,None)
        # A forced plan consumes one explicit planning step.
        if PLAN_MODE==2 and plan and steps<max_steps:
            steps+=1; used.append('plan')
        while steps<max_steps:
            if verify_pending:
                tool_name='verify'
            elif plan_index<len(plan):
                tool_name=plan[plan_index]
            else:
                tool_name=self._choose_tool(task)
            if tool_name not in tools:
                errors.append('invalid_action'); break
            args=dict(task.get('payload',{}))
            if tool_name=='calculator' and last_value is not None: args['base_value']=last_value
            if tool_name=='verify': args['proposal']=last_value
            response=tools[tool_name](args); steps+=1; used.append(tool_name)
            if not response.get('ok'):
                errors.append(response.get('error','tool_failure'))
                if retries<max(0,int(RETRY_LIMIT)):
                    retries+=1; continue
                if FAIL_FALLBACK_MODE and tool_name!='verify':
                    fallback=self._choose_tool(task,{tool_name});
                    if fallback!=tool_name: plan_index=len(plan); continue
                break
            proposed=last_value; value=response.get('value'); last_tool=tool_name
            if tool_name=='verify':
                verified=bool(value); verify_attempted=True; verify_pending=False
                if verified:
                    last_value=proposed; break
                errors.append('verification_failure'); last_value=proposed
                if VERIFY_RECOVERY_MODE==0: break
                if VERIFY_RECOVERY_MODE==1:
                    # Re-run the preceding planned operation. For a two-stage
                    # plan restart from lookup so a silent lookup can recover.
                    if plan and 'lookup' in plan: plan_index=max(0,plan.index('lookup')); last_value=None
                    else: plan_index=len(plan)
                else:
                    excluded={last_tool} if last_tool else set(); plan=[]; last_value=None
                continue
            last_value=value
            if cache_key and tool_name=='lookup': self.memory[cache_key]={'value':last_value,'clock':self.clock}
            if plan_index<len(plan): plan_index+=1
            confidence=float(response.get('confidence',1.0))
            low_confidence_seen = low_confidence_seen or confidence < CONFIDENCE_THRESHOLD
            should_verify=(VERIFY_POLICY==2 or (VERIFY_POLICY==1 and confidence<CONFIDENCE_THRESHOLD)) and tool_name!='verify'
            if should_verify and steps<max_steps:
                verify_pending=True
                continue
            if plan_index>=len(plan) and plan: break
            if not plan: break
        if steps>=max_steps and last_value is None: errors.append('budget_exceeded')
        return finish()

def run_task(task,tools,harness=None): return (harness or Harness()).run(task,tools)
