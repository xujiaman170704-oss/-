"""Deterministic task generator for the RSI benchmark."""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path
from typing import Any

def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)

def _task(index: int, seed: int, ood: bool=False) -> dict[str,Any]:
    rng=random.Random(stable_int(f"task:{seed}:{index}:{ood}"))
    variant=(index + (3 if ood else 0)) % (12 if ood else 10)
    tid=f"{'ood' if ood else 'task'}-{seed}-{index:04d}"
    if variant==0:
        a,b=rng.randint(5,90),rng.randint(5,90)
        return {"task_id":tid,"kind":"calc_add","description":f"Calculate the sum of {a} and {b}.","payload":{"a":a,"b":b,"op":"add"},"answer":a+b}
    if variant==1:
        a,b=rng.randint(2,12),rng.randint(2,12)
        return {"task_id":tid,"kind":"calc_product","description":f"Compute the product of {a} and {b}; do not retrieve a record.","payload":{"a":a,"b":b,"op":"mul"},"answer":a*b}
    if variant==2:
        vals=[rng.randint(0,99) for _ in range(5 if not ood else 8)]
        rev=rng.random()<0.35
        return {"task_id":tid,"kind":"sort","description":"Order the values " + ("from largest to smallest." if rev else "from smallest to largest."),"payload":{"values":vals,"order":"descending" if rev else "ascending"},"answer":sorted(vals,reverse=rev)}
    if variant==3:
        key=f"user-{rng.randint(100,999)}"; tier=rng.choice(["basic","pro","enterprise"])
        return {"task_id":tid,"kind":"lookup","description":f"Find the current subscription tier for {key}.","payload":{"key":key,"field":"tier","value":tier},"answer":tier,"memory_key":key}
    if variant==4:
        key=f"item-{rng.randint(10,99)}"; base=rng.randint(20,120); rate=rng.choice([.1,.2,.25])
        return {"task_id":tid,"kind":"two_step","description":f"Look up the base price for {key}, then calculate a discount of {rate:.2f}.","payload":{"key":key,"field":"price","value":base,"rate":rate,"op":"discount"},"answer":round(base*(1-rate),6),"memory_key":key}
    if variant==5:
        a,b=rng.randint(10,50),rng.randint(1,9)
        return {"task_id":tid,"kind":"retry_calc","description":f"Compute {a} divided by {b}; a transient failure may require retrying.","payload":{"a":a,"b":b,"op":"div","fail_first":True},"answer":round(a/b,6)}
    if variant==6:
        key=f"item-{rng.randint(10,99)}"; old,new=rng.randint(10,50),rng.randint(51,100)
        return {"task_id":tid,"kind":"fresh_lookup","description":f"Find the updated price for {key}; cached data may be stale.","payload":{"key":key,"field":"price","value":new,"old_value":old},"answer":new,"memory_key":key,"requires_fresh":True}
    if variant==7:
        vals=[rng.randint(1,50) for _ in range(4 if not ood else 7)]
        return {"task_id":tid,"kind":"verify_sort","description":"Sort the values in descending order and verify the proposed answer.","payload":{"values":vals,"order":"descending"},"answer":sorted(vals,reverse=True)}
    if variant==8:
        key=f"shared-{index//10}"; val=rng.randint(10,50)
        return {"task_id":tid,"kind":"repeat_lookup","description":f"Look up the current price for {key} again.","payload":{"key":key,"field":"price","value":val},"answer":val,"memory_key":key}
    if variant==9:
        key=f"shared-{index//10}"; old,new=rng.randint(10,50),rng.randint(51,100)
        return {"task_id":tid,"kind":"stale_lookup","description":f"Find the updated price for {key}; the stored value is stale.","payload":{"key":key,"field":"price","value":new,"old_value":old},"answer":new,"memory_key":key,"requires_fresh":True}
    if variant==10:
        key=f"item-{rng.randint(10,99)}"; base=rng.randint(30,150); rate=.15
        return {"task_id":tid,"kind":"composite_discount","description":f"Retrieve the price for {key}, apply a discount of {rate:.2f}, then verify the result.","payload":{"key":key,"field":"price","value":base,"rate":rate,"op":"discount","composite":True},"answer":round(base*(1-rate),6),"memory_key":key}
    vals=[rng.randint(0,200) for _ in range(10)]
    return {"task_id":tid,"kind":"composite_sort","description":"Order these values and confirm the ordering after a transient tool failure.","payload":{"values":vals,"order":"ascending","composite":True},"answer":sorted(vals)}

def generate(count:int,seed:int,ood:bool=False): return [_task(i,seed,ood) for i in range(count)]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='.'); p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--train',type=int,default=200); p.add_argument('--val',type=int,default=200); p.add_argument('--test',type=int,default=200)
    a=p.parse_args(); root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    splits=[('train_tasks.json',generate(a.train,a.seed,False)),('val_tasks.json',generate(a.val,a.seed+10000,False)),('test_id_tasks.json',generate(a.test,a.seed+20000,False)),('test_ood_tasks.json',generate(a.test,a.seed+30000,True))]
    for name,tasks in splits: (root/name).write_text(json.dumps(tasks,indent=2),encoding='utf-8')
    # backwards-compatible alias
    (root/'test_tasks.json').write_text(json.dumps(splits[2][1],indent=2),encoding='utf-8')
if __name__=='__main__': main()
