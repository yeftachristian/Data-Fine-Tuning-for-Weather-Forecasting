"""Independent raw-hour sums, prediction metrics and family adjustment checks."""
from pathlib import Path
import sys,json,datetime,math,hashlib,warnings
H=Path(__file__).resolve().parent;R=H.parents[1];sys.path.insert(0,str(R/'.review/audit_deps'))
import numpy as np,pandas as pd
warnings.filterwarnings('ignore',message='Mean of empty slice')
P=json.loads((H/'uscrn_protocol.json').read_text());O=H/'results';rawchecks=0;localchecks=0;malformed=0
for s in P['stations']:
 sid=s['id'];values={};local={};reference={}
 for y in [2024,2025,2026]:
  for line in (H/f'uscrn_raw/hourly02/{sid}_{y}.txt').read_text().splitlines():
   fields=line.split()
   if '\x00' in line or len(fields)!=38 or not fields[0].isdigit():malformed+=1;continue
   assert int(fields[0])==int(sid)
   t=datetime.datetime.strptime(fields[1]+fields[2].zfill(4),'%Y%m%d%H%M');v=float(fields[12]);temp=float(fields[9]);assert t not in values;values[t]=(v,temp)
   day=datetime.datetime.strptime(fields[3],'%Y%m%d').date()
   if fields[4].zfill(4)=='0000':day-=datetime.timedelta(days=1)
   local.setdefault(day,[]).append(v)
  for line in (H/f'uscrn_raw/daily01/{sid}_{y}.txt').read_text().splitlines():
   f=line.split()
   if '\x00' not in line and len(f)==28 and f[0].isdigit():reference[datetime.datetime.strptime(f[1],'%Y%m%d').date()]=float(f[9])
 for day,vs in local.items():
  if len(vs)==24 and all(np.isfinite(v) and v>=0 for v in vs) and reference.get(day,-1)>=0:
   assert abs(sum(vs)-reference[day])<=.20000001;localchecks+=1
 gauge=pd.read_csv(H/f'uscrn_daily/{sid}_gauge.csv')
 for row in gauge.itertuples():
  day=datetime.datetime.strptime(row.label_date,'%Y-%m-%d');terms=[values.get(day+datetime.timedelta(hours=k),(math.nan,math.nan)) for k in range(1,25)];complete=all(np.isfinite(v) and v>=0 for v,t in terms);warm=all(np.isfinite(t) and 0<t<=60 for v,t in terms);expected=sum(v for v,t in terms) if complete else math.nan
  assert (np.isnan(expected) and pd.isna(row.all_precipitation)) or abs(expected-row.all_precipitation)<1e-8
  wanted=expected if complete and warm else math.nan
  assert (np.isnan(wanted) and pd.isna(row.precipitation)) or abs(wanted-row.precipitation)<1e-8
  if np.isfinite(wanted):rawchecks+=1
metrics=pd.read_csv(O/'metrics_seed.csv',dtype={'station':str});events=pd.read_csv(O/'occurrence.csv',dtype={'station':str});primary=pd.read_csv(O/'comparisons.csv',dtype={'station':str});origin=pd.read_csv(O/'origin_losses.csv',dtype={'station':str});neural=['CL','FL','CL-publicFT','CL-clientFT','FL-publicFT','FL-clientFT','FL-clientMatched'];bases=['Persistence','WindowMean','Ridge','ExtraTrees'];scalar=0;contingency=0;available=[]
for dataset in ['USCRN','NEA','BMKG']:
 truthfile=O/f'predictions/{dataset}__truth.npz'
 if not truthfile.exists():continue
 available.append(dataset);z=np.load(truthfile);truth=z['truth'];ids=z['stations'].tolist();n=truth.shape[1]
 for method in neural+bases:
  for sd in range(42,47):
   path=O/f'predictions/{dataset}__{method}__s{sd}.npz' if method in neural else O/f'predictions/{dataset}__{method}.npz'
   if not path.exists() and dataset in ['BMKG','NEA'] and method in neural and method!='FL-clientMatched':
    legacy=R/'Benedict_eksperimen/lanjutan_20261210/runs_gpu/B/predictions'/f'B__{method}__s{sd}.npz' if dataset=='BMKG' else R/'Benedict_eksperimen/validasi_hujan_publik_20261215/results/predictions'/f'{method}__s{sd}.npz'
    if not legacy.exists():continue
    p=np.load(legacy);rain=p['pred'][:,:,2];prob=p['prob'];thr=float(p['thr'] if 'thr'in p else p['threshold'])
   else:
    if not path.exists():continue
    p=np.load(path);rain=p['pred'];prob=p['prob'];thr=float(p['threshold'])
   rain=rain.reshape(len(ids),n,7);prob=prob.reshape(len(ids),n,7)
   for i,sid in enumerate(ids):
    r=metrics[(metrics.dataset==dataset)&(metrics.station==sid)&(metrics.method==method)&(metrics.seed==sd)].iloc[0];err=rain[i].astype(float)-truth[i];ok=np.isfinite(err);assert int(ok.sum())==r.valid_entries
    wants=[np.nanmean(abs(err)),np.sqrt(np.nanmean(err**2)),np.nanmean(err),np.nanmean(np.nanmean(abs(err),1))]
    for want,key in zip(wants,['MAE','RMSE','bias','window_MAE']):assert abs(want-r[key])<1e-9;scalar+=1
    r=events[(events.dataset==dataset)&(events.station==sid)&(events.method==method)&(events.seed==sd)].iloc[0];mask=np.isfinite(truth[i]);obs=truth[i][mask]>=1;fc=prob[i][mask]>=thr
    nums=[int((obs&fc).sum()),int((~obs&fc).sum()),int((obs&~fc).sum()),int((~obs&~fc).sum())]
    assert nums==[r.hits,r.false_alarms,r.misses,r.correct_negatives];contingency+=1
assert len(primary)==45;run=0
for rank,row in enumerate(primary.sort_values('p').itertuples()):
 run=max(run,min(1,(45-rank)*row.p));assert abs(run-row.p_Holm)<1e-12
 for m,want in [(row.A,row.A_MAE),(row.B,row.B_MAE)]:
  a=origin[(origin.dataset=='USCRN')&(origin.station==row.station)&(origin.method==m)].MAE.to_numpy();assert abs(np.nanmean(a)-want)<1e-9
 assert abs(100*(row.A_MAE/row.B_MAE-1)-row.relative_percent)<1e-9
 expected=row.eligible and row.n_origins>=365 and row.relative_percent<0 and row.p_Holm<.05 and row.CI_high<0 and row.seed_wins>=4;assert bool(expected)==row.accepted
counts=pd.read_csv(H/'uscrn_quality/coverage.csv');assert int(counts.valid_dates.sum())==rawchecks and int(counts.consistency_comparisons.sum())==localchecks
controls=[]
for sd in range(42,47):
 ck=H/f'controls/s{sd}_FL-clientMatched.pt';info=json.loads((H/f'controls/s{sd}_FL-clientMatched.json').read_text());assert hashlib.sha256(ck.read_bytes()).hexdigest()==info['checkpoint_sha256'];assert info['unique_windows']==8454 and info['total_updates']==2660 and info['examples_presented']==170240 and info['matches_public_t0_histogram'];controls.append(sd)
def interval(a,b):
 n=len(a);block=28;nb=math.ceil(n/block);rng=np.random.default_rng(20261243);starts=rng.integers(0,n-block+1,size=(nb,5000)).T;sample=(starts[:,:,None]+np.arange(block)).reshape(5000,-1)[:,:n];ok=np.isfinite(a)&np.isfinite(b);ratios=100*(np.nanmean(np.where(ok,a,np.nan)[sample],1)/np.nanmean(np.where(ok,b,np.nan)[sample],1)-1);return np.nanpercentile(ratios,[2.5,97.5])
ci_checks=0
for r in primary.itertuples():
 a=origin[(origin.dataset=='USCRN')&(origin.station==r.station)&(origin.method==r.A)].MAE.to_numpy();b=origin[(origin.dataset=='USCRN')&(origin.station==r.station)&(origin.method==r.B)].MAE.to_numpy();ci=interval(a,b);assert np.allclose(ci,[r.CI_low,r.CI_high],atol=1e-8,rtol=0);ci_checks+=1
pair_checks=0;pair=pd.read_csv(O/'cpu_paired_comparisons.csv',dtype={'station':str})
for dataset in available:
 z=np.load(O/f'predictions/{dataset}__truth.npz');truth=z['truth'];s,n,_=truth.shape;ids=z['stations'].tolist();losses={}
 for method in ['FL-publicMatched','FL-clientMatched']:
  pp=[]
  for sd in range(42,47):
   p=np.load(O/f'predictions/{dataset}__{method}__s{sd}.npz')['pred'];pp.append(p.reshape(s,n,7));info=json.loads((H/f'controls/s{sd}_{method}.json').read_text());ck=H/f'controls/s{sd}_{method}.pt';assert hashlib.sha256(ck.read_bytes()).hexdigest()==info['checkpoint_sha256'];assert info['unique_windows']==8454 and info['total_updates']==2660
   a=np.load(H/f'controls/s{sd}_matched_indices.npz');b=np.load(H/f'controls/s{sd}_public_matched_indices.npz');assert np.array_equal(a['t0'],b['t0'])
  losses[method]=np.nanmean(abs(np.asarray(pp).astype(float)-truth[None]),3)
 for label in ids+['POOL']:
  ii=list(range(s)) if label=='POOL' else [ids.index(label)];a=np.nanmean(losses['FL-publicMatched'][:,ii,:],(0,1));b=np.nanmean(losses['FL-clientMatched'][:,ii,:],(0,1));r=pair[(pair.dataset==dataset)&(pair.station==label)].iloc[0]
  assert abs(np.nanmean(a)-r.public_MAE)<1e-9 and abs(np.nanmean(b)-r.client_MAE)<1e-9;assert abs(100*(np.nanmean(a)/np.nanmean(b)-1)-r.relative_percent)<1e-9
  if label=='POOL':assert np.allclose(interval(a,b),[r.CI_low,r.CI_high],atol=1e-8,rtol=0);ci_checks+=1
  pair_checks+=1
report=dict(protocol_sha256=(H/'uscrn_protocol.sha256').read_text(),primary_target_sums_recomputed=rawchecks,local_day_consistency_checks=localchecks,excluded_malformed_hourly_lines=malformed,metric_scalar_checks=scalar,event_contingency_checks=contingency,primary_effects_and_Holm_checks=45,bootstrap_interval_checks=ci_checks,matched_pair_effect_checks=pair_checks,matched_control_seeds_checked=controls,datasets_available=available,public_only='BMKG' not in available,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),result_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.glob('*.csv')})
(O/'independent_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
