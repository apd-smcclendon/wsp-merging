import sys,glob,os,json,numpy as np,torch
sys.path.insert(0,'src')
from wma import tiny
def rf(s):
    return [f for f in sorted(glob.glob(f"runs/notools_indep_*/reply_seed{s}.txt")) if os.path.getsize(f)>0][-1]
H=tiny.H; half=H//2
rows={k:[] for k in ['model','stack(avg b2)','block, norm-pick','block, importance-pick','block, norm-pick, b2=0','block, norm-pick, own-rows x1.3, b2=0','block, ALL units (64 wide, upper bound)']}
for seed in range(15):
    data=tiny.load_data(seed); m=tiny.build('indep',seed,data); q={k:tiny.quantize(v) for k,v in m.items() if v is not None}
    A,B=q['A'],q['B']
    out,_=tiny.parse(open(rf(seed),encoding='utf-8').read())
    rows['model'].append(tiny.score(out,data)[0])
    norm=lambda p:p['w1'].norm(dim=1)*p['w2'].norm(dim=0)
    iA,iB=norm(A).topk(half).indices,norm(B).topk(half).indices
    rows['stack(avg b2)'].append(tiny.score(tiny.stack_units(A,B,iA,iB),data)[0])
    def block(iA,iB,b2zero,scale=1.0):
        s=tiny.stack_units(A,B,iA,iB)
        w2=s['w2'].clone(); w2[5:,:half]=0; w2[:5,half:]=0   # unit writes only to its own donor's classes
        w2[:5,:half]*=scale; w2[5:,half:]*=scale
        s['w2']=w2; s['b2']=torch.zeros(10) if b2zero else (A['b2']+B['b2'])/2
        return s
    rows['block, norm-pick'].append(tiny.score(block(iA,iB,False),data)[0])
    impA,impB=tiny.unit_importance(A,data,'A'),tiny.unit_importance(B,data,'B')
    rows['block, importance-pick'].append(tiny.score(block(impA.topk(half).indices,impB.topk(half).indices,False),data)[0])
    rows['block, norm-pick, b2=0'].append(tiny.score(block(iA,iB,True),data)[0])
    rows['block, norm-pick, own-rows x1.3, b2=0'].append(tiny.score(block(iA,iB,True,1.3),data)[0])
    # upper bound: all 64 units (needs width 64; not a valid 32-wide network) evaluated manually
    w1=torch.cat([A['w1'],B['w1']]);b1=torch.cat([A['b1'],B['b1']]);w2=torch.zeros(10,64);w2[:5,:H]=A['w2'][:5];w2[5:,H:]=B['w2'][5:]
    x,y=data['test']; lg=torch.relu(x@w1.T+b1)@w2.T; pred=lg.argmax(1)
    acc=[(pred[torch.isin(y,torch.tensor(g))]==y[torch.isin(y,torch.tensor(g))]).float().mean().item() for g in tiny.PAIR.values()]
    rows['block, ALL units (64 wide, upper bound)'].append(float(np.mean(acc)))
for k,v in rows.items(): print(f'{k:45s} mean {np.mean(v):.3f}  (per-seed min {np.min(v):.3f} max {np.max(v):.3f})')
