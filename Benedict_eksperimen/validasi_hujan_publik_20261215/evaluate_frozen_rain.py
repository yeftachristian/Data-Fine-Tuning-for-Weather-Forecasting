"""Frozen B models on prespecified, quality-gated Singapore gauge rainfall."""
from pathlib import Path
import sys,json,hashlib,datetime,warnings
H=Path(__file__).resolve().parent;R=H.parents[1];B=R/'Benedict_eksperimen/lanjutan_20261210'
for dep in ['train_deps','audit_deps']:
 if (R/'.review'/dep).exists():sys.path.append(str(R/'.review'/dep))
sys.path[:0]=[str(B),str(R/'Benedict_eksperimen/sumber/v5')]
import numpy as np,pandas as pd,torch,sklearn,scipy
from sklearn.linear_model import Ridge
from scipy.stats import t as student
import aligned_data as D
from models import create_model
warnings.filterwarnings('ignore',message='Mean of empty slice');torch.set_num_threads(2);torch.set_num_interop_threads(1)
P=json.loads((H/'protocol.json').read_text());assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==(H/'protocol.sha256').read_text()
assert hashlib.sha256((H/'amendment_before_inference.json').read_bytes()).hexdigest()==(H/'amendment.sha256').read_text()
Q=json.loads((H/'quality/COMPLETE.json').read_text());assert Q['protocol_sha256']==(H/'protocol.sha256').read_text()
assert Q['raw_manifest_sha256']==hashlib.sha256((H/'raw_manifest.json').read_bytes()).hexdigest()
for filename,digest in P['checkpoint_sha256'].items():assert hashlib.sha256((B/'runs_gpu/B'/filename).read_bytes()).hexdigest()==digest
O=H/'results';O.mkdir(exist_ok=True);(O/'predictions').mkdir(exist_ok=True)
stations=[s['id'] for s in P['stations']];origins=pd.date_range(P['target_start'],P['origin_end']);assert len(origins)==55
coverage=pd.read_csv(H/'quality/coverage.csv').set_index('station');eligible=[sid for sid in stations if coverage.loc[sid,'inference_eligible']]
read=lambda p:pd.read_csv(p,index_col='label_date',parse_dates=True)
zones={p.stem[7:]:read(p) for p in sorted((B/'data_aligned').glob('client_*.csv'))};zs={n:D.features(d.loc[:'2025-12-31']) for n,d in zones.items()};segments=[D.slice_s(s,end='2023-12-16') for s in zs.values()];space=D.Space(segments);train=D.windows(segments,space,list(zs))
old=json.loads((B/'runs_gpu/B/metrics.json').read_text());assert old['ridge_alpha']==100;assert np.allclose(space.scaler.data_min_,old['meta']['scaler_min']);assert np.allclose(space.scaler.data_max_,old['meta']['scaler_max'])
frozen_thresholds=dict(source_metrics_sha256=hashlib.sha256((B/'runs_gpu/B/metrics.json').read_bytes()).hexdigest(),neural={method:{str(seed):old['runs'][str(seed)]['metrics']['B'][method]['threshold'] for seed in range(42,47)} for method in ['CL','FL','CL-publicFT','CL-clientFT','FL-publicFT','FL-clientFT']},baselines={method:old['baselines']['B'][method]['threshold'] for method in ['Persistence','WindowMean','Ridge']})
(O/'frozen_original_thresholds.json').write_text(json.dumps(frozen_thresholds,indent=2))
yy=np.concatenate([train['y'].reshape(len(train['X']),-1),train['rain']],1);assert train['mask'].all();ridge=Ridge(alpha=100).fit(train['X'].reshape(len(train['X']),-1),yy)
X=[];wet=[];truths={key:[] for key in ['primary','strict','minus5','plus5']};columns={'primary':'precipitation','strict':'strict_288','minus5':'shift_-5_minutes','plus5':'shift_+5_minutes'};unique_days={key:{} for key in columns}
for sid in stations:
 grid=read(H/f'daily/{sid}_era5.csv');gauge=read(H/f'daily/{sid}_gauge.csv');f=D.features(grid)
 for key,c in columns.items():unique_days[key][sid]=int(gauge.loc[P['target_start']:P['target_end'],c].notna().sum())
 for t0 in origins:
  ix=grid.index.get_loc(t0);assert ix>=30;X.append(space.transform(f['inp'][ix-30:ix]));wet.append(f['inp'][ix-30:ix,2]>=1)
  for key,c in columns.items():truths[key].append(gauge[c].reindex(pd.date_range(t0,periods=7)).to_numpy(np.float32))
X=np.asarray(X);assert X.shape==(275,30,5) and np.isfinite(X).all();truths={k:np.asarray(v).reshape(5,55,7) for k,v in truths.items()}
np.savez_compressed(O/'predictions/truths.npz',**truths,origins=origins.to_numpy(),stations=stations,X=X)
methods=['CL','FL','CL-publicFT','CL-clientFT','FL-publicFT','FL-clientFT'];pred={};probs={};thresholds={};equiv=[]
spec=dict(model_type='lstm',hidden=64,weight_decay=.001,linear_skip=True)
# Reproduce a small archived GPU batch on all30 weights before scoring new targets.
oldtruth=B/'runs_gpu/B/predictions/B_grid_paired__truth.npz';legacy=oldtruth.exists()
if legacy:
 legacy_dates=np.load(oldtruth)['t0'].astype('datetime64[ns]')[:32];grid=D.windows([D.features(zones['nongsa'])],space,['nongsa']);ix=np.flatnonzero(np.isin(grid['t0'],legacy_dates));legacyX=grid['X'][ix];assert len(legacyX)==32
@torch.no_grad()
def predict(model,x):
 model.eval();raw=np.concatenate([model(torch.from_numpy(x[i:i+256])).numpy() for i in range(0,len(x),256)]);return space.inverse_targets(raw[:,:,:3]),1/(1+np.exp(-np.clip(raw[:,:,3],-30,30)))
for method in methods:
 pp=[];pr=[];ths=[]
 for seed in range(42,47):
  model=create_model(spec,5,3);model.load_state_dict(torch.load(B/f'runs_gpu/B/s{seed}_{method}.pt',map_location='cpu',weights_only=True))
  if legacy:
   a,b=predict(model,legacyX);saved=np.load(B/f'runs_gpu/B/predictions/B_grid_paired__{method}__s{seed}.npz');delta=float(np.max(np.abs(a-saved['pred'][:32])));assert delta<.001;equiv.append(dict(method=method,seed=seed,max_abs_physical_difference=delta))
  a,b=predict(model,X);threshold=old['runs'][str(seed)]['metrics']['B'][method]['threshold'];np.savez_compressed(O/f'predictions/{method}__s{seed}.npz',pred=a,prob=b,threshold=threshold)
  pp.append(a[:,:,2].reshape(5,55,7));pr.append(b.reshape(5,55,7));ths.append(threshold)
 pred[method]=np.asarray(pp);probs[method]=np.asarray(pr);thresholds[method]=ths;print(method,'evaluated all seeds',flush=True)
wet=np.asarray(wet);raw=space.inverse_targets(X[:,:,:3]);rp=ridge.predict(X.reshape(len(X),-1));baselines={'Persistence':(np.repeat(raw[:,-1:,2],7,1),np.repeat(wet[:,-1:].astype(float),7,1)),'WindowMean':(np.repeat(raw[:,:,2].mean(1)[:,None],7,1),np.repeat(wet.mean(1)[:,None],7,1)),'Ridge':(space.inverse_targets(rp[:,:21].reshape(-1,7,3).astype(np.float32))[:,:,2],np.clip(rp[:,21:],0,1))}
for method,(a,b) in baselines.items():
 threshold=old['baselines']['B'][method]['threshold'];np.savez_compressed(O/f'predictions/{method}.npz',pred=a,prob=b,threshold=threshold)
 pred[method]=np.repeat(a.reshape(1,5,55,7),5,0);probs[method]=np.repeat(b.reshape(1,5,55,7),5,0);thresholds[method]=[threshold]*5
def event(t,p,thr):
 ok=np.isfinite(t)&np.isfinite(p);obs=t[ok]>=1;forecast=p[ok]>=thr;a=int((obs&forecast).sum());b=int((~obs&forecast).sum());c=int((obs&~forecast).sum());d=int((~obs&~forecast).sum());div=lambda x,y:float(x/y) if y else np.nan
 return dict(hits=a,false_alarms=b,misses=c,correct_negatives=d,POD=div(a,a+c),FAR=div(b,a+b),CSI=div(a,a+b+c),HSS=div(2*(a*d-b*c),(a+c)*(c+d)+(a+b)*(b+d)))
metrics=[];events=[];leads=[];heavy=[]
for variant,T in truths.items():
 for method,p in pred.items():
  err=p.astype(float)-T[None]
  for i,sid in enumerate(stations):
   for sd in range(5):
    e=err[sd,i];n=int(np.isfinite(e).sum());metrics.append(dict(variant=variant,station=sid,method=method,seed=42+sd,valid_entries=n,MAE=float(np.nanmean(abs(e))) if n else np.nan,window_MAE=float(np.nanmean(np.nanmean(abs(e),1))) if n else np.nan,RMSE=float(np.sqrt(np.nanmean(e**2))) if n else np.nan,bias=float(np.nanmean(e)) if n else np.nan))
    if variant=='primary':events.append(dict(station=sid,method=method,seed=42+sd,threshold=thresholds[method][sd],**event(T[i],probs[method][sd,i],thresholds[method][sd])))
   if variant=='primary':
    for lead in range(7):
     e=err[:,i,:,lead];leads.append(dict(station=sid,method=method,lead=lead+1,unique_origins=int(np.isfinite(e[0]).sum()),MAE=float(np.nanmean(abs(e))) if np.isfinite(e).any() else np.nan))
    mask=T[i]>=50;unique_dates=set()
    for origin in range(55):
     for lead in range(7):
      if mask[origin,lead]:unique_dates.add(str((origins[origin]+pd.Timedelta(days=lead)).date()))
    heavy.append(dict(station=sid,method=method,event_station_dates=len(unique_dates),repeated_lead_entries=int(mask.sum()),MAE=float(np.nanmean(abs(err[:,i][:,mask]))) if mask.any() else np.nan,bias=float(np.nanmean(err[:,i][:,mask])) if mask.any() else np.nan,event_dates=';'.join(sorted(unique_dates))))
pd.DataFrame(metrics).to_csv(O/'metrics_seed.csv',index=False);pd.DataFrame(events).to_csv(O/'rain_events_seed.csv',index=False);pd.DataFrame(leads).to_csv(O/'metrics_by_lead.csv',index=False);pd.DataFrame(heavy).to_csv(O/'heavy_rain.csv',index=False)
def dm(a,b,lag=6,bartlett=False,allowed=True):
 delta=a-b;ok=np.isfinite(delta);n=int(ok.sum())
 if n<40 or not allowed:return 1.,None,n
 centered=np.where(ok,delta-np.nanmean(delta),0.);g=np.array([centered[k:]@centered[:len(centered)-k]/n for k in range(lag+1)]);weights=1-np.arange(1,lag+1)/(lag+1) if bartlett else np.ones(lag);lr=g[0]+2*(g[1:]*weights).sum()
 if not np.isfinite(lr) or lr<=0:return 1.,None,n
 stat=np.nanmean(delta)/np.sqrt(lr/n)*np.sqrt((n+1-14+42/n)/n);return float(2*student.sf(abs(stat),n-1)),float(stat),n
def bootstrap(a,b,block=14,allowed=True):
 ok=np.isfinite(a)&np.isfinite(b)
 if ok.sum()<40 or not allowed:return [np.nan,np.nan]
 rng=np.random.default_rng(20261215+block);n=len(a);ix=np.concatenate([rng.integers(0,n-block+1,(5000,1))+np.arange(block) for _ in range(int(np.ceil(n/block)))],1)[:,:n];r=100*(np.nanmean(np.where(ok,a,np.nan)[ix],1)/np.nanmean(np.where(ok,b,np.nan)[ix],1)-1);return np.nanpercentile(r,[2.5,97.5]).tolist()
comparisons=[];sensitivity=[];loo=[];origin_rows=[];pooled_metrics=[]
for variant,T in truths.items():
 losses={method:np.nanmean(abs(p.astype(np.float64)-T[None]),3) for method,p in pred.items()}
 variant_eligible=[sid for sid in stations if coverage.loc[sid,'source_eligible'] and unique_days[variant][sid]>=40]
 for label in stations+['POOL']:
  ix=[stations.index(label)] if label!='POOL' else [stations.index(s) for s in variant_eligible]
  allowed=label in variant_eligible if label!='POOL' else len(ix)>=3
  origin_loss={method:np.nanmean(loss[:,ix,:],1) if ix else np.full((5,55),np.nan) for method,loss in losses.items()}
  if variant=='primary':
   for method,v in origin_loss.items():
    for ti,t0 in enumerate(origins):origin_rows.append(dict(station=label,method=method,origin=str(t0.date()),mean_absolute_error=float(np.nanmean(v[:,ti]))))
    pooled_metrics.append(dict(station=label,method=method,window_MAE=float(np.nanmean(v)),eligible=allowed))
  for aa,bb in P['primary_contrasts']:
   sa,sb=origin_loss[aa],origin_loss[bb];a,b=np.nanmean(sa,0),np.nanmean(sb,0);ok=np.isfinite(a)&np.isfinite(b);n=int(ok.sum());p,stat,n=dm(a,b,allowed=allowed);ci=bootstrap(a,b,allowed=allowed)
   row=dict(variant=variant,station=label,A=aa,B=bb,n_origins=n,inference_eligible=allowed,A_window_MAE=float(a[ok].mean()) if n else np.nan,B_window_MAE=float(b[ok].mean()) if n else np.nan,relative_percent=float(100*(a[ok].mean()/b[ok].mean()-1)) if n else np.nan,CI_low=ci[0],CI_high=ci[1],DM=stat,p=p,seed_wins=int(np.sum(np.nanmean(sa,1)<np.nanmean(sb,1))) if n else 0,p_Holm=None);comparisons.append(row)
   if variant=='primary':
    for block in [7,28]:
     ci2=bootstrap(a,b,block,allowed);sensitivity.append(dict(station=label,A=aa,B=bb,type='bootstrap',setting=block,CI_low=ci2[0],CI_high=ci2[1]))
    for lag in [6,13]:
     pp,ss,nn=dm(a,b,lag,True,allowed);sensitivity.append(dict(station=label,A=aa,B=bb,type='Bartlett_HAC',setting=lag,p=pp))
 family=[r for r in comparisons if r['variant']==variant];assert len(family)==18;run=0.
 for rank,row in enumerate(sorted(family,key=lambda r:r['p'])):run=max(run,min(1.,(18-rank)*row['p']));row['p_Holm']=run
 for row in family:row['accepted_primary_rule']=bool(row['inference_eligible'] and row['n_origins']>=40 and row['relative_percent']<0 and row['p_Holm']<.05 and row['CI_high']<0 and row['seed_wins']>=4)
 if variant=='primary':
  for exclude in eligible:
   ids=[stations.index(s) for s in eligible if s!=exclude]
   for aa,bb in P['primary_contrasts']:
    a=np.nanmean(losses[aa][:,ids,:],(0,1));b=np.nanmean(losses[bb][:,ids,:],(0,1));ok=np.isfinite(a)&np.isfinite(b);loo.append(dict(excluded=exclude,A=aa,B=bb,relative_percent=float(100*(a[ok].mean()/b[ok].mean()-1)),n_origins=int(ok.sum())))
pd.DataFrame(comparisons).to_csv(O/'comparisons.csv',index=False);pd.DataFrame(sensitivity).to_csv(O/'sensitivity.csv',index=False);pd.DataFrame(loo).to_csv(O/'leave_one_gauge_out.csv',index=False);pd.DataFrame(origin_rows).to_csv(O/'origin_losses.csv',index=False);pd.DataFrame(pooled_metrics).to_csv(O/'window_metrics.csv',index=False)
grid=json.loads((H/'raw/era5_inputs.json').read_text());env=dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=(H/'protocol.sha256').read_text(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),quality_manifest_sha256=hashlib.sha256((H/'quality/COMPLETE.json').read_bytes()).hexdigest(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,models_evaluated=30,new_training=False,eligible_gauges=eligible,grid_locations=[dict(station=s['id'],grid_latitude=g['latitude'],grid_longitude=g['longitude']) for s,g in zip(P['stations'],grid)],original_gpu_equivalence_checks=equiv)
(O/'environment.json').write_text(json.dumps(env,indent=2));print(pd.DataFrame(comparisons).query("variant=='primary' and station=='POOL'").to_string(index=False));print('FROZEN RAIN VALIDATION COMPLETE')
