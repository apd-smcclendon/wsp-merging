import sys,glob,os,numpy as np,torch
sys.path.insert(0,'src')
from wma import tiny
def rf(s):
    return [f for f in sorted(glob.glob(f"runs/notools_indep_*/reply_seed{s}.txt")) if os.path.getsize(f)>0][-1]
H=tiny.H; half=16
crit={
 '||w1_j||':lambda p,g:p['w1'].norm(dim=1),
 '||b1_j||(|bias|)':lambda p,g:p['b1'].abs(),
 'b1_j (high bias)':lambda p,g:p['b1'],
 '||w2_j|| all rows':lambda p,g:p['w2'].norm(dim=0),
 '||w2_j|| own rows':lambda p,g:p['w2'][g].norm(dim=0),
 '||w2_j|| own - other rows':lambda p,g:p['w2'][g].norm(dim=0)-p['w2'][[i for i in range(10) if i not in g]].norm(dim=0),
 'own-row weight sum (signed margin)':lambda p,g:(p['w2'][g].sum(0)-p['w2'][[i for i in range(10) if i not in g]].sum(0)),
 '||w1_j||*||w2_j own||':lambda p,g:p['w1'].norm(dim=1)*p['w2'][g].norm(dim=0),
 'random':None}
res={k:[] for k in crit}
seeds=[]
for seed in range(15):
    data=tiny.load_data(seed); m=tiny.build('indep',seed,data); q={k:tiny.quantize(v) for k,v in m.items() if v is not None}
    A,B=q['A'],q['B']; out,_=tiny.parse(open(rf(seed),encoding='utf-8').read())
    kept={'A':set(),'B':set()}
    for i in range(H):
        r=out['w1'][i]; dA=(A['w1']-r).abs().mean(1); dB=(B['w1']-r).abs().mean(1)
        a,b=int(dA.argmin()),int(dB.argmin())
        if min(dA[a],dB[b])<0.02: kept['A' if dA[a]<dB[b] else 'B'].add(a if dA[a]<dB[b] else b)
    if len(kept['A'])!=16 or len(kept['B'])!=16: continue
    seeds.append(seed)
    for name,f in crit.items():
        ov=[]
        for nm,P,g in (('A',A,[0,1,2,3,4]),('B',B,[5,6,7,8,9])):
            if f is None: s=torch.rand(H,generator=torch.Generator().manual_seed(seed))
            else: s=f(P,g)
            top=set(s.topk(half).indices.tolist()); ov.append(len(top&kept[nm])/half)
        res[name].append(np.mean(ov))
print('seeds with exactly 16+16 kept:',seeds)
for k,v in res.items(): print(f'{k:40s} overlap of top-16 with model-kept set: {np.mean(v):.2f}')
