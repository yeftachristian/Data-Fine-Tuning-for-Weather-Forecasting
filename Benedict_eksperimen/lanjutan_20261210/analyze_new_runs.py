"""Analyze completed retraining only; use paired dates, never pooled pseudo-replicates."""
from pathlib import Path
import sys,json,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1]
sys.path.insert(0,str(R/'.review/audit_deps'))
import numpy as np,pandas as pd
from scipy.stats import t as student
from audit_table5_occurrence import occurrence, rain_history, score
P=json.loads((H/'protocol.json').read_text());SEEDS=P['seeds'];V=['temperature','humidity','precipitation']
OUT=H/'analysis';OUT.mkdir(exist_ok=True)
RUN=None
for candidate in ['runs_gpu','runs']:
    if all((H/candidate/f/'COMPLETE.txt').exists() for f in ['A','B']):RUN=H/candidate;break
assert RUN is not None,'Both folds must finish in the same environment before analysis'
def read_aligned(path):
    return pd.read_csv(path,index_col='label_date',parse_dates=True)
aligned=H/'data_aligned'
rain_sources={p.stem[7:]:read_aligned(p) for p in sorted(aligned.glob('client_*.csv'))}
station_sources={key:{'Hang Nadim':read_aligned(aligned/file)} for key,file in
                 [('B','bmkg_primary.csv'),('B_8888_zero','bmkg_8888_zero.csv')]}
(OUT/'run_source.json').write_text(json.dumps(dict(directory=RUN.name,reason='Use a complete five-seed pair of folds from one environment; do not mix environments'),indent=2))
def dm(d,lag=6,bartlett=False):
    d=d[np.isfinite(d)];n=len(d);c=d-d.mean()
    g=np.array([c[k:]@c[:n-k]/n for k in range(lag+1)])
    w=1-np.arange(1,lag+1)/(lag+1) if bartlett else np.ones(lag)
    lr=g[0]+2*(g[1:]*w).sum()
    if lr<=0:return np.nan,1.,False
    z=d.mean()/np.sqrt(lr/n)*np.sqrt((n+1-2*7+7*6/n)/n)
    return z,2*student.sf(abs(z),n-1),True
def holm(p):
    p=np.asarray(p);i=np.argsort(p);o=np.empty_like(p);o[i]=np.minimum(1,np.maximum.accumulate(p[i]*(len(p)-np.arange(len(p)))));return o
def dated(a,dates):return pd.DataFrame(a).groupby(dates,sort=True).mean().to_numpy()
def bootidx(n,block):
    rng=np.random.default_rng(20261210);starts=rng.integers(0,n-block+1,(5000,int(np.ceil(n/block))))
    return (starts[:,:,None]+np.arange(block)).reshape(5000,-1)[:,:n]
metrics=[];tests=[];leads=[];zones=[];events=[];conditional=[];checks=[];losses={}
for fold,names in [('A',['A','C']),('B',['B','B_grid_paired','B_8888_zero'])]:
    base=RUN/fold;assert (base/'COMPLETE.txt').exists(),f'Incomplete fold {fold}'
    env=json.loads((base/'environment.json').read_text())
    assert env['cuda']==(RUN.name=='runs_gpu')
    for name,sha in env['code_sha256'].items():
        source=R/'Benedict_eksperimen/sumber/v5/models.py' if name=='models.py' else H/name
        archived=H/'executed_source'/name
        assert (hashlib.sha256(source.read_bytes()).hexdigest()==sha or
                (archived.is_file() and hashlib.sha256(archived.read_bytes()).hexdigest()==sha)),('code hash mismatch',name)
    assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==env['protocol_sha256']
    m=json.loads((base/'metrics.json').read_text());assert sorted(map(int,m['runs']))==SEEDS
    for sd in SEEDS:
        logs=m['runs'][str(sd)]['logs'];budgets=[logs[a]['total_updates'] for a in P['fine_tuning_arms']]
        assert len(set(budgets))==1
        assert len(set(logs[a]['examples_presented'] for a in P['fine_tuning_arms']))==1
        checks.append(dict(fold=fold,seed=sd,paired_updates=budgets[0],paired_examples=logs[P['fine_tuning_arms'][0]]['examples_presented'],CL_updates=logs['CL']['total_updates'],FL_updates=logs['FL']['total_updates'],CL_epoch=logs['CL']['selected_epoch'],FL_round=logs['FL']['selected_round']))
    for dataset in names:
        tr=np.load(base/'predictions'/f'{dataset}__truth.npz');y=tr['truth'].astype(float);dates=tr['t0'];sid=tr['sid'];errs={};seedloss={};losses[dataset]={}
        unscaled=rain_history(station_sources.get(dataset,rain_sources),tr['names'],dates,sid)
        for method in ['Persistence','WindowMean','Ridge','CL','FL']+P['fine_tuning_arms']:
            ss=['det'] if method in ['Persistence','WindowMean','Ridge'] else SEEDS
            arr=[];seedloss[method]=[]
            for sd in ss:
                f=base/'predictions'/f'{dataset}__{method}__s{sd}.npz';z=np.load(f);pred=z['pred'].astype(float);prob=z['prob'];assert pred.shape==y.shape and np.isfinite(pred).all() and np.isfinite(prob).all()
                ae=np.abs(pred-y);win=np.nanmean(ae,axis=1);arr.append(dated(win,dates));seedloss[method].append(np.nanmean(win,axis=0))
                e=m['baselines'][dataset][method]['rain_event'] if sd=='det' else m['runs'][str(sd)]['metrics'][dataset][method]['rain_event']
                if method in ('Persistence','WindowMean'):
                    e=dict(n=int(np.isfinite(y[:,:,2]).sum()),**occurrence(y[:,:,2],score(unscaled,method),float(z['thr'])))
                events.append(dict(dataset=dataset,method=method,seed=sd,threshold=float(z['thr']),**e))
                logged=m['baselines'][dataset][method] if sd=='det' else m['runs'][str(sd)]['metrics'][dataset][method]
                assert np.allclose(np.nanmean(ae,axis=(0,1)),logged['MAE'],rtol=1e-7,atol=1e-8)
                for j,v in enumerate(V):
                    metrics.append(dict(dataset=dataset,method=method,seed=sd,target=v,MAE=np.nanmean(ae[:,:,j]),window_MAE=np.nanmean(win[:,j]),RMSE=np.sqrt(np.nanmean((pred[:,:,j]-y[:,:,j])**2)),bias=np.nanmean(pred[:,:,j]-y[:,:,j]),valid=int(np.isfinite(y[:,:,j]).sum())))
                    for lead in range(7):leads.append(dict(dataset=dataset,method=method,seed=sd,target=v,lead=lead+1,MAE=np.nanmean(ae[:,lead,j])))
                    for k,name in enumerate(tr['names']):zones.append(dict(dataset=dataset,method=method,seed=sd,target=v,zone=str(name),MAE=np.nanmean(ae[sid==k,:,j])))
                for cut in [1,20,50,100]:
                    mask=y[:,:,2]>=cut;target_dates=dates[:,None]+np.arange(7)[None,:]*86400000000000
                    conditional.append(dict(dataset=dataset,method=method,seed=sd,rain_at_least_mm=cut,n=int(mask.sum()),n_unique_dates=len(np.unique(target_dates[mask])),MAE=float(ae[:,:,2][mask].mean()) if mask.any() else np.nan,bias=float((pred[:,:,2]-y[:,:,2])[mask].mean()) if mask.any() else np.nan))
            errs[method]=np.mean(arr,axis=0);assert np.isfinite(errs[method]).all();losses[dataset][method]=errs[method]
        n=len(next(iter(errs.values())))
        for block in [7,14,28]:
            ii=bootidx(n,block)
            for a,b in P['pairs']:
                for j,v in enumerate(V):
                    aa=errs[a][:,j];bb=errs[b][:,j];effect=100*(aa.mean()/bb.mean()-1)
                    boot=100*(aa[ii].mean(1)/bb[ii].mean(1)-1);lo,hi=np.quantile(boot,[.025,.975])
                    al=seedloss[a];bl=seedloss[b]
                    wins=sum(al[k][j]<(bl[0][j] if len(bl)==1 else bl[k][j]) for k in range(len(al)))
                    for lag,bart in [(6,False),(13,False),(27,False),(6,True),(13,True),(27,True)]:
                        z,p,valid=dm(aa-bb,lag,bart)
                        tests.append(dict(dataset=dataset,A=a,B=b,target=v,block=block,lag=lag,kernel='Bartlett' if bart else 'uniform',relative_percent=effect,CI_low=lo,CI_high=hi,DM=z,p=p,valid_variance=valid,A_wins=wins,seeds=5,n_origins=n))
df=pd.DataFrame(tests);df['p_Holm']=df.groupby(['dataset','block','lag','kernel']).p.transform(holm)
df['strong_direction']=(df.p_Holm<.05)&(((df.relative_percent<0)&(df.A_wins>=4))|((df.relative_percent>0)&(df.A_wins<=1)))
df.to_csv(OUT/'all_comparison_sensitivity.csv',index=False)
primary=df[(df.block==14)&(df.lag==6)&(df.kernel=='uniform')];primary.to_csv(OUT/'primary_comparisons.csv',index=False)
for name,rows in [('metrics_seed',metrics),('leads_seed',leads),('zones_seed',zones),('rain_events_seed',events),('rain_conditional_seed',conditional),('training_checks',checks)]:pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
mf=pd.DataFrame(metrics);mf.groupby(['dataset','method','target'])[['MAE','window_MAE','RMSE','bias']].agg(['mean','std']).to_csv(OUT/'metrics_summary.csv')
pd.DataFrame(events).groupby(['dataset','method'])[['POD','FAR','CSI','HSS','threshold']].agg(['mean','std','count']).to_csv(OUT/'rain_events_summary.csv')
paired=[];sensitivity=[];bdir=RUN/'B/predictions';by=np.load(bdir/'B__truth.npz')['truth'].astype(float)
gy=np.load(bdir/'B_grid_paired__truth.npz')['truth'].astype(float);zy=np.load(bdir/'B_8888_zero__truth.npz')['truth'].astype(float)
for method in ['Persistence','WindowMean','Ridge','CL','FL']+P['fine_tuning_arms']:
 for sd in (['det'] if method in ['Persistence','WindowMean','Ridge'] else SEEDS):
  bp=np.load(bdir/f'B__{method}__s{sd}.npz')['pred'];gp=np.load(bdir/f'B_grid_paired__{method}__s{sd}.npz')['pred'];zp=np.load(bdir/f'B_8888_zero__{method}__s{sd}.npz')['pred']
  for j,v in enumerate(V):
   mask=np.isfinite(by[:,:,j])&np.isfinite(gy[:,:,j]);station_mae=np.abs(bp[:,:,j]-by[:,:,j])[mask].mean();grid_mae=np.abs(gp[:,:,j]-gy[:,:,j])[mask].mean()
   paired.append(dict(method=method,seed=sd,target=v,valid=int(mask.sum()),station_MAE=station_mae,grid_MAE=grid_mae,station_minus_grid=station_mae-grid_mae))
   common=np.isfinite(by[:,:,j])&np.isfinite(zy[:,:,j]);assert np.allclose(by[:,:,j][common],zy[:,:,j][common])
   sensitivity.append(dict(method=method,seed=sd,target=v,common_n=int(common.sum()),primary_MAE=np.abs(bp[:,:,j]-by[:,:,j])[common].mean(),zero_MAE_common=np.abs(zp[:,:,j]-zy[:,:,j])[common].mean(),prediction_change_mean=np.abs(zp[:,:,j]-bp[:,:,j]).mean(),zero_MAE_all=np.nanmean(np.abs(zp[:,:,j]-zy[:,:,j]))))
pd.DataFrame(paired).to_csv(OUT/'matched_domain_metrics.csv',index=False)
pd.DataFrame(sensitivity).to_csv(OUT/'8888_input_target_sensitivity.csv',index=False)
manifest=[dict(path=str(f.relative_to(H)),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size) for f in RUN.rglob('*') if f.is_file()]
pd.DataFrame(manifest).to_csv(OUT/'new_run_manifest.csv',index=False)
print(primary[primary.dataset.isin(['A','B','C'])][['dataset','A','B','target','relative_percent','CI_low','CI_high','p_Holm','A_wins']].to_string(index=False))
print('All five seeds, four paired arms, predictions, and exact update budgets verified.')
