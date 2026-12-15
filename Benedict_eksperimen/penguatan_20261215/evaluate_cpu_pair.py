"""Descriptive same-device, same-origin-budget source contrast; no new primary tests."""
from pathlib import Path
import sys,json,hashlib,warnings,datetime
H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'results'
sys.path[:0]=[str(R/'.review/train_deps'),str(R/'.review/audit_deps'),str(R/'Benedict_eksperimen/lanjutan_20261210'),str(R/'Benedict_eksperimen/sumber/v5')]
import numpy as np,pandas as pd,torch
import aligned_data as D,run_training as T
from models import create_model
warnings.filterwarnings('ignore',message='Mean of empty slice');torch.set_num_threads(2);torch.set_num_interop_threads(1)
assert hashlib.sha256((H/'paired_cpu_amendment.json').read_bytes()).hexdigest()==(H/'paired_cpu_amendment.sha256').read_text()
B=R/'Benedict_eksperimen/lanjutan_20261210';read=lambda p:pd.read_csv(p,index_col='label_date',parse_dates=True);zones={p.stem[7:]:read(p) for p in sorted((B/'data_aligned').glob('client_*.csv'))};segments=[D.slice_s(D.features(d.loc[:'2025-12-31']),end='2023-12-16') for d in zones.values()];space=D.Space(segments)
rows=[];seedrows=[];datechecks=[]
for sd in range(42,47):
 a=np.load(H/f'controls/s{sd}_matched_indices.npz');b=np.load(H/f'controls/s{sd}_public_matched_indices.npz');assert np.array_equal(a['t0'],b['t0']);assert len(a['indices'])==8454 and len(np.unique(a['indices']))==8454 and len(np.unique(b['indices']))==8454;datechecks.append(dict(seed=sd,exact_batch_date_schedule=True,unique_windows=8454,updates=2660))
for dataset in ['USCRN','NEA','BMKG']:
 if not (O/f'predictions/{dataset}__truth.npz').exists():continue
 z=np.load(O/f'predictions/{dataset}__truth.npz');X=z['X'];truth=z['truth'];ids=z['stations'].tolist();origins=pd.to_datetime(z['origins']);s,n,_=truth.shape;preds={}
 for method in ['FL-publicMatched','FL-clientMatched']:
  ps=[]
  for sd in range(42,47):
   p=O/f'predictions/{dataset}__{method}__s{sd}.npz'
   if not p.exists():
    m=create_model(T.SPEC,5,3);ck=H/f'controls/s{sd}_{method}.pt';meta=json.loads(ck.with_suffix('.json').read_text());assert hashlib.sha256(ck.read_bytes()).hexdigest()==meta['checkpoint_sha256'];m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));m.eval();chunks=[]
    with torch.no_grad():
     for i in range(0,len(X),256):chunks.append(m(torch.from_numpy(X[i:i+256])).numpy())
    raw=np.concatenate(chunks);rain=space.inverse_targets(raw[:,:,:3])[:,:,2];prob=1/(1+np.exp(-np.clip(raw[:,:,3],-30,30)));np.savez_compressed(p,pred=rain,prob=prob,threshold=meta['validation_threshold'])
   ps.append(np.load(p)['pred'].reshape(s,n,7))
  preds[method]=np.asarray(ps)
  print(dataset,method,'complete',flush=True)
 losses={m:np.nanmean(abs(p.astype(float)-truth[None]),3) for m,p in preds.items()}
 for label in ids+['POOL']:
  ii=list(range(s)) if label=='POOL' else [ids.index(label)];a=np.nanmean(losses['FL-publicMatched'][:,ii,:],1);b=np.nanmean(losses['FL-clientMatched'][:,ii,:],1);aa=np.nanmean(a,0);bb=np.nanmean(b,0);ok=np.isfinite(aa)&np.isfinite(bb);rng=np.random.default_rng(20261243);block=28;ix=np.concatenate([rng.integers(0,max(1,n-block+1),(5000,1))+np.arange(block) for _ in range(int(np.ceil(n/block)))],1)[:,:n];ratios=100*(np.nanmean(np.where(ok,aa,np.nan)[ix],1)/np.nanmean(np.where(ok,bb,np.nan)[ix],1)-1);ci=np.nanpercentile(ratios,[2.5,97.5]);rows.append(dict(dataset=dataset,station=label,n_origins=int(ok.sum()),public_MAE=float(np.nanmean(aa)),client_MAE=float(np.nanmean(bb)),relative_percent=float(100*(np.nanmean(aa)/np.nanmean(bb)-1)),CI_low=float(ci[0]),CI_high=float(ci[1]),seed_wins=int((np.nanmean(a,1)<np.nanmean(b,1)).sum()),interpretation='Descriptive matched-origin source contrast; not an additional primary test'))
  for j in range(5):seedrows.append(dict(dataset=dataset,station=label,seed=j+42,public_MAE=float(np.nanmean(a[j])),client_MAE=float(np.nanmean(b[j]))))
pd.DataFrame(rows).to_csv(O/'cpu_paired_comparisons.csv',index=False);pd.DataFrame(seedrows).to_csv(O/'cpu_paired_seed.csv',index=False);(O/'cpu_pair_audit.json').write_text(json.dumps(dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),date_schedule_checks=datechecks,amendment_sha256=(H/'paired_cpu_amendment.sha256').read_text(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2));print(pd.DataFrame(rows).query("station=='POOL'").to_string(index=False))
