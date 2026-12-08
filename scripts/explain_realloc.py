import sys,glob,os,numpy as np,torch
sys.path.insert(0,'src')
from wma import tiny
def rf(s):
    return [f for f in sorted(glob.glob(f"runs/notools_indep_*/reply_seed{s}.txt")) if os.path.getsize(f)>0][-1]
H=tiny.H; half=16
def build(P,g,keep_idx,mode):
    """kept units' incoming weights unchanged; output weights (own rows only) optionally absorb dropped units."""
    og=[i for i in range(10) if i not in g]
    drop=[j for j in range(H) if j not in set(keep_idx)]
    feat=torch.cat([P['w1'],P['b1'][:,None]],1)
    w2=P['w2'][g][:,keep_idx].clone()
    if mode=='merge_dropped':
        fn=torch.nn.functional.normalize(feat,dim=1)
        for d in drop:
            sims=fn[d]@fn[keep_idx].T; k=int(sims.argmax())
            w2[:,k]+=P['w2'][g][:,d]*float(sims[k].clamp(min=0))   # similarity-weighted transfer
    elif mode=='scale':
        w2=w2*(P['w2'][g].norm()/w2.norm())
    return w2
errs={'unchanged':[],'scale':[],'merge_dropped':[]}; accs={'unchanged':[],'scale':[],'merge_dropped':[],'model':[]}
for seed in [1,4,6,8,9,11,12,13]:
    data=tiny.load_data(seed); m=tiny.build('indep',seed,data); q={k:tiny.quantize(v) for k,v in m.items() if v is not None}
    A,B=q['A'],q['B']; out,_=tiny.parse(open(rf(seed),encoding='utf-8').read())
    idx={}; cols={}
    for nm,P in (('A',A),('B',B)):
        idx[nm]=[];cols[nm]=[]
    for i in range(H):
        r=out['w1'][i]; dA=(A['w1']-r).abs().mean(1); dB=(B['w1']-r).abs().mean(1)
        a,b=int(dA.argmin()),int(dB.argmin()); nm,j=('A',a) if dA[a]<dB[b] else ('B',b)
        idx[nm].append(j); cols[nm].append(i)
    for mode in errs:
        w1=[];b1=[];w2=torch.zeros(10,H);c=0
        for nm,P,g in (('A',A,[0,1,2,3,4]),('B',B,[5,6,7,8,9])):
            k=idx[nm]; new=build(P,g,k,mode)
            # error vs model's own output weights for the same units
            for t,j in enumerate(k):
                col_model=out['w2'][g][:,cols[nm][t]]; errs[mode].append(float((new[:,t]-col_model).abs().mean()))
            w1.append(P['w1'][k]);b1.append(P['b1'][k]);w2[g,c:c+len(k)]=new;c+=len(k)
        net={'w1':torch.cat(w1),'b1':torch.cat(b1),'w2':w2,'b2':torch.zeros(10)}
        accs[mode].append(tiny.score(net,data)[0])
    accs['model'].append(tiny.score(out,data)[0])
print('mean abs error of output weights vs the model\'s own (lower = closer):',{k:round(float(np.mean(v)),3) for k,v in errs.items()})
print('test accuracy of scripted reconstructions (selection = the model\'s kept units):',{k:round(float(np.mean(v)),3) for k,v in accs.items()})
