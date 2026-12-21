"""Frozen geographic stress test, fixed ExtraTrees and matched-window controls."""
from pathlib import Path
import sys,json,hashlib,datetime,warnings
H=Path(__file__).resolve().parent;R=H.parents[1];B=R/'Benedict_eksperimen/lanjutan_20261210';NEA=R/'Benedict_eksperimen/validasi_hujan_publik_20261215'
sys.path[:0]=[str(R/'.review/train_deps'),str(R/'.review/audit_deps'),str(B),str(R/'Benedict_eksperimen/sumber/v5')]
import numpy as np,pandas as pd,torch,sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from scipy.stats import t as student
import aligned_data as D,run_training as T
from audit_table5_occurrence import rain_history
from models import create_model
torch.set_num_threads(2);torch.set_num_interop_threads(1);warnings.filterwarnings('ignore',message='Mean of empty slice')
P=json.loads((H/'uscrn_protocol.json').read_text());assert hashlib.sha256((H/'uscrn_protocol.json').read_bytes()).hexdigest()==(H/'uscrn_protocol.sha256').read_text()
for f,sha in P['checkpoint_sha256'].items():assert hashlib.sha256((B/'runs_gpu/B'/f).read_bytes()).hexdigest()==sha
out=H/'results';out.mkdir(exist_ok=True);(out/'predictions').mkdir(exist_ok=True)
read=lambda p:pd.read_csv(p,index_col='label_date',parse_dates=True)
zones={p.stem[7:]:read(p) for p in sorted((B/'data_aligned').glob('client_*.csv'))};public={p.stem[7:]:read(p) for p in sorted((B/'data_aligned').glob('public_*.csv'))}
station_path=B/'data_aligned/bmkg_primary.csv';station=read(station_path) if station_path.exists() else pd.DataFrame(index=pd.date_range('2024-06-16',periods=40),columns=D.VARS,dtype=float)
fold=D.make_fold(zones,public,station);space=fold['space'];tr=fold['train'];val=fold['val'];old=json.loads((B/'runs_gpu/B/metrics.json').read_text());assert np.allclose(space.scaler.data_min_,old['meta']['scaler_min'])
Y=np.concatenate([tr['y'].reshape(len(tr['X']),-1),tr['rain']],1);assert tr['mask'].all();Xtr=tr['X'].reshape(len(tr['X']),-1)
extra=ExtraTreesRegressor(n_estimators=256,min_samples_leaf=5,max_features=1.,random_state=20261215,n_jobs=2).fit(Xtr,Y);vp=extra.predict(val['X'].reshape(len(val['X']),-1));extra_threshold=T.threshold(val['truth'][:,:,2],np.clip(vp[:,21:],0,1));ridge=Ridge(alpha=100).fit(Xtr,Y)
import joblib
joblib.dump(extra,out/'ExtraTrees.joblib',compress=3)
print('Trained fixed ExtraTrees on original B training only',flush=True)
origins=pd.date_range(P['start'],P['origin_end']);N=len(origins);stations=[s['id'] for s in P['stations']];S=len(stations);coverage=pd.read_csv(H/'uscrn_quality/coverage.csv',dtype={'station':str}).set_index('station');Xs=[];wet=[];truth=[];alltruth=[];strict=[];extrap=[]
for s in P['stations']:
 sid=s['id'];grid=read(H/f'uscrn_daily/{sid}_era5.csv');gauge=read(H/f'uscrn_daily/{sid}_gauge.csv');f=D.features(grid)
 for t0 in origins:
  ix=grid.index.get_loc(t0);x=space.transform(f['inp'][ix-30:ix]);assert x.shape==(30,5) and np.isfinite(x).all();Xs.append(x);wet.append(f['inp'][ix-30:ix,2]>=1);days=pd.date_range(t0,periods=7);truth.append(gauge.precipitation.reindex(days).to_numpy(float));alltruth.append(gauge.all_precipitation.reindex(days).to_numpy(float));t=grid.temperature.iloc[ix-30:ix];strict.append(bool(t.between(15,40).all()));extrap.append(dict(station=sid,origin=str(t0.date()),outside_scaled_training_range=bool(((x[:,:3]<0)|(x[:,:3]>1)).any()),original_tropical_temperature_support=bool(t.between(15,40).all())))
X=np.asarray(Xs);truth=np.asarray(truth).reshape(S,N,7);alltruth=np.asarray(alltruth).reshape(S,N,7);strict=np.asarray(strict).reshape(S,N)
datasets={'USCRN':dict(X=X,truth=truth,alltruth=alltruth,stations=stations,origins=origins,eligible=[s for s in stations if bool(coverage.loc[s,'station_eligible'])],strict=strict,wet=np.asarray(wet))}
z=np.load(NEA/'results/predictions/truths.npz')
nea_stations=z['stations'].tolist()
nea_origins=pd.to_datetime(z['origins'])
nea_grids={sid:read(NEA/f'daily/{sid}_era5.csv') for sid in nea_stations}
nea_wet=rain_history(nea_grids,nea_stations,np.tile(nea_origins,len(nea_stations)),np.repeat(np.arange(len(nea_stations)),len(nea_origins)))>=1
datasets['NEA']=dict(X=z['X'],truth=z['primary'].astype(float),stations=nea_stations,origins=nea_origins,eligible=nea_stations,wet=nea_wet)
if station_path.exists():
 test=fold['test'];legacy=np.load(B/'runs_gpu/B/predictions/B__truth.npz');assert np.array_equal(test['t0'].astype('datetime64[ns]').astype('int64'),legacy['t0']);assert np.allclose(test['truth'],legacy['truth'],equal_nan=True)
 datasets['BMKG']=dict(X=test['X'],truth=test['truth'][None,:,:,2].astype(float),stations=['Hang Nadim'],origins=pd.to_datetime(test['t0']),eligible=['Hang Nadim'],wet=test['wet_input'])
pd.DataFrame(extrap).to_csv(out/'input_extrapolation.csv',index=False)
neural=['CL','FL','CL-publicFT','CL-clientFT','FL-publicFT','FL-clientFT','FL-clientMatched'];saved={};eventrows=[];metricrows=[];heavyrows=[];leadrows=[];thresholds={}
@torch.no_grad()
def predict(m,x):
 m.eval();a=np.concatenate([m(torch.from_numpy(x[i:i+256])).numpy() for i in range(0,len(x),256)]);return space.inverse_targets(a[:,:,:3])[:,:,2],1/(1+np.exp(-np.clip(a[:,:,3],-30,30)))
for name,ds in datasets.items():
 s=len(ds['stations']);n=len(ds['origins']);pred={};probs={};th={};truth=ds['truth'];np.savez_compressed(out/f'predictions/{name}__truth.npz',truth=truth,origins=ds['origins'].to_numpy(),stations=ds['stations'],X=ds['X'],**({'alltruth':ds['alltruth'],'strict':ds['strict']} if name=='USCRN' else {}))
 for method in neural:
  pp=[];qq=[];tt=[]
  for seed in range(42,47):
   dest=out/f'predictions/{name}__{method}__s{seed}.npz'
   if method!='FL-clientMatched' and name in ['BMKG','NEA']:
    src=B/f'runs_gpu/B/predictions/B__{method}__s{seed}.npz' if name=='BMKG' else NEA/f'results/predictions/{method}__s{seed}.npz';z=np.load(src);p=z['pred'][:,:,2];q=z['prob'];thr=old['runs'][str(seed)]['metrics']['B'][method]['threshold']
   elif dest.exists():
    z=np.load(dest);p=z['pred'];q=z['prob'];thr=float(z['threshold'])
   else:
    model=create_model(T.SPEC,5,3);ck=H/f'controls/s{seed}_{method}.pt' if method=='FL-clientMatched' else B/f'runs_gpu/B/s{seed}_{method}.pt';assert ck.exists(),f'Control training incomplete: {ck}'
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));p,q=predict(model,ds['X']);thr=json.loads((H/f'controls/s{seed}_{method}.json').read_text())['validation_threshold'] if method=='FL-clientMatched' else old['runs'][str(seed)]['metrics']['B'][method]['threshold']
    np.savez_compressed(dest,pred=p,prob=q,threshold=thr)
   pp.append(p.reshape(s,n,7));qq.append(q.reshape(s,n,7));tt.append(thr)
  pred[method]=np.asarray(pp);probs[method]=np.asarray(qq);th[method]=tt;print(name,method,'ready',flush=True)
 raw=space.inverse_targets(ds['X'][:,:,:3]);ep=extra.predict(ds['X'].reshape(len(ds['X']),-1));rp=ridge.predict(ds['X'].reshape(len(ds['X']),-1));base={'Persistence':(np.repeat(raw[:,-1:,2],7,1),np.repeat(ds['wet'][:,-1:].astype(float),7,1)),'WindowMean':(np.repeat(raw[:,:,2].mean(1)[:,None],7,1),np.repeat(ds['wet'].mean(1)[:,None],7,1)),'Ridge':(space.inverse_targets(rp[:,:21].reshape(-1,7,3).astype(np.float32))[:,:,2],np.clip(rp[:,21:],0,1)),'ExtraTrees':(space.inverse_targets(ep[:,:21].reshape(-1,7,3).astype(np.float32))[:,:,2],np.clip(ep[:,21:],0,1))}
 for method,(p,q) in base.items():
  thr=extra_threshold if method=='ExtraTrees' else old['baselines']['B'][method]['threshold'];pred[method]=np.repeat(p.reshape(1,s,n,7),5,0);probs[method]=np.repeat(q.reshape(1,s,n,7),5,0);th[method]=[thr]*5;np.savez_compressed(out/f'predictions/{name}__{method}.npz',pred=p,prob=q,threshold=thr)
 saved[name]=dict(pred=pred,prob=probs);thresholds[name]=th
 climate=float(tr['rain'][tr['rain_mask'].astype(bool)].mean())
 for method,p in pred.items():
  err=p.astype(float)-truth[None]
  for i,sid in enumerate(ds['stations']):
   for j in range(5):
    e=err[j,i];metricrows.append(dict(dataset=name,station=sid,method=method,seed=j+42,valid_entries=int(np.isfinite(e).sum()),MAE=float(np.nanmean(abs(e))),window_MAE=float(np.nanmean(np.nanmean(abs(e),1))),RMSE=float(np.sqrt(np.nanmean(e**2))),bias=float(np.nanmean(e))))
    ev=T.event(truth[i],probs[method][j,i],th[method][j]);mask=np.isfinite(truth[i]);brier=float(np.mean((probs[method][j,i][mask]-(truth[i][mask]>=1))**2));ref=float(np.mean((climate-(truth[i][mask]>=1))**2));eventrows.append(dict(dataset=name,station=sid,method=method,seed=j+42,threshold=th[method][j],Brier=brier,climatology_Brier=ref,Brier_skill=1-brier/ref,**ev))
   for k in range(7):
    leadrows.append(dict(dataset=name,station=sid,method=method,lead=k+1,MAE=float(np.nanmean(abs(err[:,i,:,k])))))
    for level in [50,100]:
     mask=truth[i,:,k]>=level
     # T.event defines obs>=1; rescale both observations and amounts to this fixed threshold.
     evs=[T.event(truth[i,:,k]/level,p[j,i,:,k]/level,1.) for j in range(5)]
     heavyrows.append(dict(dataset=name,station=sid,method=method,lead=k+1,threshold_mm=level,unique_event_dates=int(mask.sum()),conditional_MAE=float(np.nanmean(abs(err[:,i,:,k][:,mask]))) if mask.any() else np.nan,conditional_bias=float(np.nanmean(err[:,i,:,k][:,mask])) if mask.any() else np.nan,**{key:float(np.nanmean([z[key] for z in evs])) for key in ['hits','false_alarms','misses','correct_negatives','POD','FAR','CSI','HSS']}))
pd.DataFrame(metricrows).to_csv(out/'metrics_seed.csv',index=False);pd.DataFrame(eventrows).to_csv(out/'occurrence.csv',index=False);pd.DataFrame(heavyrows).to_csv(out/'heavy_by_lead.csv',index=False);pd.DataFrame(leadrows).to_csv(out/'mae_by_lead.csv',index=False);(out/'thresholds.json').write_text(json.dumps(thresholds,indent=2))
def bootstrap(a,b,block=28):
 rng=np.random.default_rng(20261215+block);n=len(a);ok=np.isfinite(a)&np.isfinite(b)
 if ok.sum()<40:return [np.nan,np.nan]
 ix=np.concatenate([rng.integers(0,max(1,n-block+1),(5000,1))+np.arange(block) for _ in range(int(np.ceil(n/block)))],1)[:,:n];rat=100*(np.nanmean(np.where(ok,a,np.nan)[ix],1)/np.nanmean(np.where(ok,b,np.nan)[ix],1)-1);return np.nanpercentile(rat,[2.5,97.5]).tolist()
def dm(a,b,lag=13):
 ok=np.isfinite(a)&np.isfinite(b);n=int(ok.sum());v=a-b;c=np.where(ok,v-np.nanmean(v),0.);gamma=np.array([c[k:]@c[:len(c)-k]/n for k in range(lag+1)]);lr=gamma[0]+2*(gamma[1:]*(1-np.arange(1,lag+1)/(lag+1))).sum()
 if n<40 or lr<=0:return 1.
 stat=np.nanmean(v)/np.sqrt(lr/n)*np.sqrt((n+1-14+42/n)/n);return float(2*student.sf(abs(stat),n-1))
comparisons=[];diagnostic=[];originrows=[];sens=[];quarters=[];loo=[]
for name,ds in datasets.items():
 variants={'primary':ds['truth']}
 if name=='USCRN':
  variants['all_precipitation']=ds['alltruth']
  variants['original_temperature_support']=np.where(ds['strict'][:,:,None],ds['truth'],np.nan)
 for variant,truth in variants.items():
  losses={method:np.nanmean(abs(p.astype(float)-truth[None]),3) for method,p in saved[name]['pred'].items()}
  eligible=ds['eligible'];ids=[ds['stations'].index(sid) for sid in eligible];pool_allowed=bool(len(ids)>=4 and len(set((coverage.loc[sid,'grid_latitude'],coverage.loc[sid,'grid_longitude']) for sid in eligible))>=4) if name=='USCRN' else True
  for label in ds['stations']+['POOL']:
   ii=ids if label=='POOL' else [ds['stations'].index(label)];allowed=pool_allowed if label=='POOL' else label in eligible;loss={m:np.nanmean(v[:,ii,:],1) if ii else np.full((5,len(ds['origins'])),np.nan) for m,v in losses.items()}
   if variant=='primary':
    for method,v in loss.items():
     for date,value in zip(ds['origins'],np.nanmean(v,0)):originrows.append(dict(dataset=name,station=label,method=method,origin=str(date.date()),MAE=value))
   for aa,bb in P['contrasts']+[['FL-publicFT','FL-clientMatched']]:
    sa,sb=loss[aa],loss[bb];a,b=np.nanmean(sa,0),np.nanmean(sb,0);ok=np.isfinite(a)&np.isfinite(b);n=int(ok.sum());ci=bootstrap(a,b);row=dict(dataset=name,variant=variant,station=label,A=aa,B=bb,n_origins=n,eligible=allowed,A_MAE=float(np.nanmean(a)),B_MAE=float(np.nanmean(b)),relative_percent=float(100*(np.nanmean(a)/np.nanmean(b)-1)),CI_low=ci[0],CI_high=ci[1],seed_wins=int((np.nanmean(sa,1)<np.nanmean(sb,1)).sum()),p=dm(a,b) if allowed and n>=365 else 1.,p_Holm=None,accepted=False)
    primary=name=='USCRN' and variant=='primary' and bb!='FL-clientMatched'
    (comparisons if primary else diagnostic).append(row)
    if name=='USCRN' and variant=='primary':
     for block in [14,56]:
      c=bootstrap(a,b,block);sens.append(dict(station=label,A=aa,B=bb,type='bootstrap',setting=block,CI_low=c[0],CI_high=c[1]))
     for lag in [6,27]:sens.append(dict(station=label,A=aa,B=bb,type='HAC',setting=lag,p=dm(a,b,lag=lag)))
     if label=='POOL':
      for quarter in range(1,5):
       q=ds['origins'].quarter==quarter;ciq=bootstrap(np.where(q,a,np.nan),np.where(q,b,np.nan));quarters.append(dict(A=aa,B=bb,quarter=quarter,n=int((ok&q).sum()),relative_percent=100*(np.nanmean(a[q])/np.nanmean(b[q])-1),CI_low=ciq[0],CI_high=ciq[1]))
  if name=='USCRN' and variant=='primary':
   for exclude in eligible:
    ii=[j for j in ids if ds['stations'][j]!=exclude]
    for aa,bb in P['contrasts']:
     a=np.nanmean(losses[aa][:,ii,:],(0,1));b=np.nanmean(losses[bb][:,ii,:],(0,1));loo.append(dict(excluded=exclude,A=aa,B=bb,relative_percent=100*(np.nanmean(a)/np.nanmean(b)-1)))
assert len(comparisons)==45;running=0.
for rank,row in enumerate(sorted(comparisons,key=lambda z:z['p'])):running=max(running,min(1.,(45-rank)*row['p']));row['p_Holm']=running;row['accepted']=bool(row['eligible'] and row['n_origins']>=365 and row['relative_percent']<0 and running<.05 and row['CI_high']<0 and row['seed_wins']>=4)
for name,data in [('comparisons',comparisons),('diagnostic_comparisons',diagnostic),('origin_losses',originrows),('sensitivity',sens),('quarterly',quarters),('leave_one_out',loo)]:pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
environment=dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,device='CPU',new_neural_training='Five matched client-continuation arms only; all original models frozen',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=(H/'uscrn_protocol.sha256').read_text(),extra_threshold=extra_threshold,eligible_USCRN=datasets['USCRN']['eligible'])
(out/'environment.json').write_text(json.dumps(environment,indent=2));print(pd.DataFrame(comparisons).query("station=='POOL'").to_string(index=False));print('EVALUATION COMPLETE',flush=True)
