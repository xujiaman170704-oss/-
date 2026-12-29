"""Frozen PyTorch router used by every Harness candidate."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import re, torch
from torch import nn
TOOLS=('lookup','calculator','sort','verify')
VOCAB=('look','find','retrieve','price','tier','calculate','compute','sum','product','discount','sort','order','ascending','descending','verify','confirm','check','updated','stale','again','transient','record','values','then','apply','retrieve')
class FrozenRouter(nn.Module):
    def __init__(self,n:int):
        super().__init__(); self.net=nn.Sequential(nn.Linear(n,24),nn.Tanh(),nn.Linear(24,4))
    def forward(self,x): return self.net(x)

def featurize(task:dict[str,Any])->torch.Tensor:
    text=str(task.get('description','')).lower(); payload=task.get('payload',{}) or {}
    vals=[1.0 if re.search(r'\b'+re.escape(w)+r'\b',text) else 0.0 for w in VOCAB]
    keys=('a','b','values','key','rate','op','field','composite')
    vals += [1.0 if k in payload else 0.0 for k in keys]
    vals += [min(len(text)/120,1.0), min(len(payload.get('values',[]))/10,1.0), float(len(text)%7)/7.0]
    return torch.tensor(vals,dtype=torch.float32)
MODEL_PATH=Path(__file__).with_name('models')/'frozen_router.pt'
if not MODEL_PATH.exists(): raise RuntimeError(f'Missing frozen router at {MODEL_PATH}. Run train_router.py first.')
_checkpoint=torch.load(MODEL_PATH,map_location='cpu',weights_only=True)
_model=FrozenRouter(_checkpoint['input_dim']); _model.load_state_dict(_checkpoint['state_dict']); _model.eval()
for p in _model.parameters(): p.requires_grad=False

def tool_scores(task:dict[str,Any])->dict[str,float]:
    with torch.no_grad():
        probs=torch.softmax(_model(featurize(task).unsqueeze(0)),dim=-1)[0]
    return {name:float(probs[i]) for i,name in enumerate(TOOLS)}
