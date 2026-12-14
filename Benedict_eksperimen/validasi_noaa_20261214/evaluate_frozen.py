"""Frozen-weight, source-pinned retrospective NOAA transfer test. No tuning."""
from pathlib import Path
import sys,json,hashlib,warnings,datetime
R=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;OLD=R/'Benedict_eksperimen/lanjutan_20261210'
for dep in ['train_deps','audit_deps']:
 p=R/'.review'/dep
 if p.exists():sys.path.append(str(p))
sys.path[:0]=[str(OLD),str(R/'Benedict_eksperimen/sumber/v5')]
import numpy as np,pandas as pd,torch
from sklearn.linear_model import Ridge
from scipy.stats import t as student
import aligned_data as D
from models import create_model
torch.set_num_threads(2);torch.set_num_interop_threads(1)
P=json.loads((H/'protocol.json').read_text());assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==(H/'protocol.sha256').read_text()
assert hashlib.sha256((H/'protocol_amendment_pre_inference.json').read_bytes()).hexdigest()==(H/'protocol_amendment.sha256').read_text()
for name,digest in P['checkpoint_sha256'].items():assert hashlib.sha256((OLD/'runs_gpu/B'/name).read_bytes()).hexdigest()==digest
O=H/'results';O.mkdir(exist_ok=True);(O/'predictions').mkdir(exist_ok=True)
def read(p):return pd.read_csv(p,index_col='label_date',parse_dates=True)
zones={p.stem[7:]:read(p) for p in sorted((OLD/'data_aligned').glob('client_*.csv'))}
public={p.stem[7:]:read(p) for p in sorted((OLD/'data_aligned').glob('public_*.csv'))}
zs={n:D.features(d.loc[:'2025-12-31']) for n,d in zones.items()}
segments=[D.slice_s(s,end='2023-12-16') for s in zs.values()];space=D.Space(segments)
fold=dict(train=D.windows(segments,space,list(zs)))
meta=json.loads((OLD/'runs_gpu/B/metrics.json').read_text());assert np.allclose(space.scaler.data_min_,meta['meta']['scaler_min']);assert np.allclose(space.scaler.data_max_,meta['meta']['scaler_max'])
tr=fold['train'];yy=np.concatenate([tr['y'].reshape(len(tr['X']),-1),tr['rain']],1);assert tr['mask'].all()
ridge=Ridge(alpha=meta['ridge_alpha']).fit(tr['X'].reshape(len(tr['X']),-1),yy)
paired=D.windows([D.features(zones['nongsa'])],space,['nongsa'])
legacy_truth=OLD/'runs_gpu/B/predictions/B_grid_paired__truth.npz'
legacy_check=legacy_truth.exists()
if legacy_check:
 saved_dates=np.load(legacy_truth)['t0'].astype('datetime64[ns]');idx=np.flatnonzero(np.isin(paired['t0'],saved_dates));paired={k:(v[idx] if isinstance(v,np.ndarray) else v) for k,v in paired.items()};assert np.array_equal(paired['t0'],saved_dates)
spec=dict(model_type='lstm',hidden=64,weight_decay=.001,linear_skip=True)
methods=['CL','FL','CL-publicFT','CL-clientFT','FL-publicFT','FL-clientFT'];preds={};checks=[]
stations=[s['GHCN_ID'] for s in P['stations']];origins=pd.date_range('2026-10-01','2026-11-24');truth=[];X=[]
for st in stations:
 grid=read(H/f'daily/{st}_era5.csv');obs=read(H/f'daily/{st}_noaa.csv');f=D.features(grid)
 for t0 in origins:
  ix=grid.index.get_loc(t0);assert ix>=30
  X.append(space.transform(f['inp'][ix-30:ix]));truth.append(obs.reindex(pd.date_range(t0,periods=7)).to_numpy(np.float32))
X=np.asarray(X);truth=np.asarray(truth);assert np.isfinite(X).all()
np.savez_compressed(O/'predictions/truth.npz',truth=truth,origins=origins.to_numpy(),stations=stations)
@torch.no_grad()
def predict(m,x):
 m.eval();raw=np.concatenate([m(torch.from_numpy(x[i:i+256])).numpy() for i in range(0,len(x),256)])
 return space.inverse_targets(raw[:,:,:3]),1/(1+np.exp(-np.clip(raw[:,:,3],-30,30)))
for method in methods:
 vals=[]
 for seed in range(42,47):
  m=create_model(spec,5,3);m.load_state_dict(torch.load(OLD/f'runs_gpu/B/s{seed}_{method}.pt',map_location='cpu',weights_only=True))
  if legacy_check:
   pp,prob=predict(m,paired['X']);saved=np.load(OLD/f'runs_gpu/B/predictions/B_grid_paired__{method}__s{seed}.npz')
   delta=float(np.max(np.abs(pp-saved['pred'])));pdiff=float(np.max(np.abs(prob-saved['prob'])));assert delta<.001,(method,seed,delta)
   checks.append(dict(method=method,seed=seed,max_abs_physical_difference=delta,max_abs_probability_difference=pdiff))
  p,pr=predict(m,X);np.savez_compressed(O/f'predictions/{method}__s{seed}.npz',pred=p,prob=pr);vals.append(p)
 preds[method]=np.asarray(vals).reshape(5,len(stations),55,7,3);print(method,'complete',flush=True)
raw=space.inverse_targets(X[:,:,:3]);rp=ridge.predict(X.reshape(len(X),-1));base={'Persistence':np.repeat(raw[:,-1:,:],7,1),'WindowMean':np.repeat(raw.mean(1)[:,None,:],7,1),'Ridge':space.inverse_targets(rp[:,:21].reshape(-1,7,3).astype(np.float32))}
rd=None
if legacy_check:
 oldridge=np.load(OLD/'runs_gpu/B/predictions/B_grid_paired__Ridge__sdet.npz')['pred'];rp0=ridge.predict(paired['X'].reshape(len(paired['X']),-1));rd=float(np.max(np.abs(space.inverse_targets(rp0[:,:21].reshape(-1,7,3).astype(np.float32))-oldridge)));assert rd<.001,rd
for method,p in base.items():
 np.savez_compressed(O/f'predictions/{method}.npz',pred=p);preds[method]=np.repeat(p.reshape(1,len(stations),55,7,3),5,0)
(O/'cpu_gpu_equivalence.json').write_text(json.dumps(dict(neural=checks,ridge_max_abs_difference=rd,torch=torch.__version__,ridge_alpha=meta['ridge_alpha']),indent=2))
T=truth.reshape(len(stations),55,7,3);loss={};rows=[];leadrows=[]
warnings.filterwarnings('ignore',message='Mean of empty slice')
for method,p in preds.items():
 err=p.astype(float)-T[None];loss[method]=np.nanmean(np.abs(err),axis=3)
 for s,st in enumerate(stations):
  for j,v in enumerate(D.VARS):
   for seed in range(5):
    e=err[seed,s,:,:,j];n=int(np.isfinite(e).sum());rows.append(dict(station=st,method=method,seed=42+seed,variable=v,valid=n,MAE=float(np.nanmean(abs(e))) if n else None,window_MAE=float(np.nanmean(loss[method][seed,s,:,j])) if n else None,RMSE=float(np.sqrt(np.nanmean(e**2))) if n else None,bias=float(np.nanmean(e)) if n else None))
   for lead in range(7):
    e=err[:,s,:,lead,j];leadrows.append(dict(station=st,method=method,variable=v,lead=lead+1,unique_targets=int(np.isfinite(e[0]).sum()),MAE=float(np.nanmean(abs(e))) if np.isfinite(e).any() else None))
pd.DataFrame(rows).to_csv(O/'metrics_seed.csv',index=False);pd.DataFrame(leadrows).to_csv(O/'metrics_by_lead.csv',index=False)
contrasts=P['primary_contrasts'];results=[];sens=[]
def dm(a,b,lag=6,bartlett=False):
 d=(a-b);d=d[np.isfinite(d)];n=len(d)
 if n<40:return 1.,None,n
 c=d-d.mean();g=np.array([np.dot(c[k:],c[:n-k])/n for k in range(lag+1)]);w=1-np.arange(1,lag+1)/(lag+1) if bartlett else np.ones(lag);lr=g[0]+2*np.dot(g[1:],w)
 if lr<=0:return 1.,None,n
 stat=d.mean()/np.sqrt(lr/n)*np.sqrt((n+1-14+42/n)/n);return float(2*student.sf(abs(stat),n-1)),float(stat),n
def boot(a,b,block):
 ok=np.isfinite(a)&np.isfinite(b)
 if ok.sum()<40:return [None,None]
 rng=np.random.default_rng(20261214+block);n=len(a);ix=np.concatenate([rng.integers(0,n-block+1,(5000,1))+np.arange(block) for _ in range(int(np.ceil(n/block)))],1)[:,:n]
 aa=np.where(ok,a,np.nan)[ix];bb=np.where(ok,b,np.nan)[ix];r=100*(np.nanmean(aa,1)/np.nanmean(bb,1)-1);return np.nanpercentile(r,[2.5,97.5]).tolist()
for st in stations+['POOL_EXTERNAL']:
 for aa,bb in contrasts:
  for j,v in enumerate(D.VARS):
   if st=='POOL_EXTERNAL':
    # Average seeds, then available additional stations, preserving origin dates.
    sa=np.nanmean(loss[aa][:,1:,:,j],1);sb=np.nanmean(loss[bb][:,1:,:,j],1)
   else:si=stations.index(st);sa=loss[aa][:,si,:,j];sb=loss[bb][:,si,:,j]
   a=np.nanmean(sa,0);b=np.nanmean(sb,0);ok=np.isfinite(a)&np.isfinite(b);p,stat,n=dm(a,b);ci=boot(a,b,14)
   row=dict(station=st,A=aa,B=bb,variable=v,n_origins=n,A_window_MAE=float(a[ok].mean()) if n else None,B_window_MAE=float(b[ok].mean()) if n else None,relative_percent=float(100*(a[ok].mean()/b[ok].mean()-1)) if n else None,CI_low=ci[0],CI_high=ci[1],p=p,DM=stat,seed_wins=int(np.sum(np.nanmean(sa,1)<np.nanmean(sb,1))) if n else 0,in_family=st!=stations[0],p_Holm=None)
   results.append(row)
   for block in [7,28]:
    ci2=boot(a,b,block);sens.append(dict(station=st,A=aa,B=bb,variable=v,type='bootstrap',setting=block,CI_low=ci2[0],CI_high=ci2[1]))
   for lag in [6,13]:
    pp,ss,nn=dm(a,b,lag,True);sens.append(dict(station=st,A=aa,B=bb,variable=v,type='Bartlett_HAC',setting=lag,p=pp))
family=[r for r in results if r['in_family']];assert len(family)==72
run=0.
for i,row in enumerate(sorted(family,key=lambda x:x['p'])):run=max(run,min(1.,(72-i)*row['p']));row['p_Holm']=run
for r in results:r['accepted_primary']=bool(r['in_family'] and r['n_origins']>=40 and r['p_Holm']<.05 and r['CI_high'] is not None and r['CI_high']<0 and r['seed_wins']>=4)
pd.DataFrame(results).to_csv(O/'primary_comparisons.csv',index=False);pd.DataFrame(sens).to_csv(O/'sensitivity.csv',index=False)
env=dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=(H/'protocol.sha256').read_text(),amendment_sha256=(H/'protocol_amendment.sha256').read_text(),evaluation_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),numpy=np.__version__,torch=torch.__version__,cpu_gpu_equivalence_passed=legacy_check,hypotheses=72,origins=55,neural_weights_evaluated=30,training_or_tuning_on_NOAA=False,grid_cells=len(set((g['response_latitude'],g['response_longitude']) for g in json.loads((H/'era5_manifest.json').read_text())['locations'])))
(O/'environment.json').write_text(json.dumps(env,indent=2));print(pd.DataFrame(results).query("station=='POOL_EXTERNAL'").to_string(index=False))
