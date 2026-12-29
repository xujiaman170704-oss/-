"""Deterministically train and freeze the lightweight router."""
from pathlib import Path
import json, random, re, torch
from torch import nn
TOOLS=('lookup','calculator','sort','verify')
VOCAB=('look','find','retrieve','price','tier','calculate','compute','sum','product','discount','sort','order','ascending','descending','verify','confirm','check','updated','stale','again','transient','record','values','then','apply','retrieve')
class FrozenRouter(nn.Module):
    def __init__(self,n): super().__init__(); self.net=nn.Sequential(nn.Linear(n,24),nn.Tanh(),nn.Linear(24,4))
    def forward(self,x): return self.net(x)
def featurize(task):
    text=str(task.get('description','')).lower(); payload=task.get('payload',{}) or {}
    vals=[1.0 if re.search(r'\b'+re.escape(w)+r'\b',text) else 0.0 for w in VOCAB]
    vals += [1.0 if k in payload else 0.0 for k in ('a','b','values','key','rate','op','field','composite')]
    vals += [min(len(text)/120,1.0),min(len(payload.get('values',[]))/10,1.0),float(len(text)%7)/7.0]
    return torch.tensor(vals,dtype=torch.float32)
def main():
    root=Path(__file__).parent; tasks=json.loads((root/'train_tasks.json').read_text()); random.seed(123); torch.manual_seed(123)
    labels={'lookup':0,'calculator':1,'sort':2,'verify':3}; mapping={'lookup':'lookup','fresh_lookup':'lookup','stale_lookup':'lookup','repeat_lookup':'lookup','two_step':'lookup','composite_discount':'lookup','calc_add':'calculator','calc_product':'calculator','retry_calc':'calculator','sort':'sort','verify_sort':'sort','composite_sort':'sort'}
    xs=[]; ys=[]
    for t in tasks:
        x=featurize(t); y=labels[mapping.get(t['kind'],'lookup')]
        if int(t['task_id'].split('-')[-1])%10<3:y=(y+1)%4
        xs.append(x);ys.append(y)
    X=torch.stack(xs);Y=torch.tensor(ys); model=FrozenRouter(X.shape[1]);opt=torch.optim.Adam(model.parameters(),lr=.025,weight_decay=.01)
    for _ in range(12):
        opt.zero_grad();loss=nn.functional.cross_entropy(model(X),Y,label_smoothing=.08);loss.backward();opt.step()
    model.eval(); out=root/'models';out.mkdir(exist_ok=True);torch.save({'input_dim':X.shape[1],'state_dict':model.state_dict(),'vocab':VOCAB,'seed':123},out/'frozen_router.pt')
    print({'path':str(out/'frozen_router.pt'),'train_router_accuracy':float((model(X).argmax(1)==Y).float().mean())})
if __name__=='__main__':main()


