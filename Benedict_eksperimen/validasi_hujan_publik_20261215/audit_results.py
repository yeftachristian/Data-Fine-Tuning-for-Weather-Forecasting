"""Independent interval and stored-prediction audit; no model tuning."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timedelta,timezone
import sys,json,csv,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1]
if (R/'.review/audit_deps').exists():sys.path.append(str(R/'.review/audit_deps'))
import numpy as np,pandas as pd
P=json.loads((H/'protocol.json').read_text());ids=[s['id'] for s in P['stations']];values={sid:{} for sid in ids};conflicts=set()
raw_paths=sorted((H/'raw/nea').glob('*.json'))
for path in raw_paths:
 data=json.loads(path.read_text())['data']
 for record in data['readings']:
  t=datetime.fromisoformat(record['timestamp']).astimezone(timezone(timedelta(hours=8)))
  for row in record['data']:
   sid=row['stationId']
   if sid in values:
    v=row['value']
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or v<0:v=None
    if t in values[sid] and values[sid][t]!=v:conflicts.add((sid,t))
    values[sid][t]=None if (sid,t) in conflicts else v
if not raw_paths:
 snapshot=H/'public_snapshot/nea_selected_5minute.csv';assert snapshot.exists(),'Extract the public rainfall artifact ZIP at repository root first'
 for row in csv.DictReader(snapshot.open()):
  t=datetime.fromisoformat(row['timestamp_sgt'])
  for sid in ids:
   if row[sid]!='':values[sid][t]=float(row[sid])
checked_targets=0;bad_masks=0
for row in csv.DictReader((H/'quality/daily_target_audit.csv').open()):
 if not row['precipitation']:continue
 sid=row['station'];day=datetime.fromisoformat(row['label_date']).replace(tzinfo=timezone(timedelta(hours=8)));begin=day+timedelta(hours=8);end=begin+timedelta(days=1);chosen={t:v for t,v in values[sid].items() if begin<t<=end and v is not None and np.isfinite(v) and v>=0}
 assert len(chosen)==288,(sid,day,len(chosen))
 assert all(begin+timedelta(minutes=5*k) in chosen for k in range(1,289))
 want=sum(chosen.values());assert abs(want-float(row['precipitation']))<1e-7,(sid,day,want,row['precipitation']);assert row['mode']=='288_bin_direct';checked_targets+=1
root=H/'results';truths=np.load(root/'predictions/truths.npz');truth=truths['primary'];records=pd.read_csv(root/'metrics_seed.csv');metric_checks=0;event_checks=0
thresholds=json.loads((root/'frozen_original_thresholds.json').read_text());oldfile=R/'Benedict_eksperimen/lanjutan_20261210/runs_gpu/B/metrics.json'
if oldfile.exists():assert hashlib.sha256(oldfile.read_bytes()).hexdigest()==thresholds['source_metrics_sha256']
events=pd.read_csv(root/'rain_events_seed.csv')
neural=['CL','FL','CL-publicFT','CL-clientFT','FL-publicFT','FL-clientFT']
for method in records.method.unique():
 for seed in range(42,47):
  saved=np.load(root/'predictions'/(f'{method}__s{seed}.npz' if method in neural else f'{method}.npz'));p=saved['pred']
  rain=p[:,:,2] if p.ndim==3 else p
  rain=rain.reshape(5,55,7);prob=saved['prob'].reshape(5,55,7);threshold=float(saved['threshold']);want_threshold=thresholds['neural'][method][str(seed)] if method in neural else thresholds['baselines'][method];assert threshold==want_threshold
  for variant in ['primary','strict','minus5','plus5']:
   target=truths[variant]
   for i,sid in enumerate(ids):
    e=rain[i].astype(float)-target[i];r=records.query('variant==@variant and station==@sid and method==@method and seed==@seed').iloc[0];valid=np.isfinite(e);assert int(valid.sum())==r.valid_entries
    if valid.any():
     assert abs(float(np.mean(np.abs(e[valid])))-r.MAE)<1e-10
     assert abs(float(np.sqrt(np.mean(e[valid]**2)))-r.RMSE)<1e-10
     assert abs(float(np.mean(e[valid]))-r.bias)<1e-10;metric_checks+=3
  for i,sid in enumerate(ids):
   ok=np.isfinite(truth[i]);obs=truth[i][ok]>=1;forecast=prob[i][ok]>=threshold;a=int(np.count_nonzero(obs&forecast));b=int(np.count_nonzero(~obs&forecast));c=int(np.count_nonzero(obs&~forecast));d=int(np.count_nonzero(~obs&~forecast));r=events.query('station==@sid and method==@method and seed==@seed').iloc[0]
   assert [a,b,c,d]==[r.hits,r.false_alarms,r.misses,r.correct_negatives];event_checks+=1
comparisons=pd.read_csv(root/'comparisons.csv');origin=pd.read_csv(root/'origin_losses.csv');hypothesis_checks=0
for _,r in comparisons[comparisons.variant=='primary'].iterrows():
 aa=origin[(origin.station==r.station)&(origin.method==r.A)].mean_absolute_error.to_numpy();bb=origin[(origin.station==r.station)&(origin.method==r.B)].mean_absolute_error.to_numpy();ok=np.isfinite(aa)&np.isfinite(bb);assert int(ok.sum())==r.n_origins
 if ok.any():assert abs(100*(aa[ok].mean()/bb[ok].mean()-1)-r.relative_percent)<1e-9
 hypothesis_checks+=1
for variant,g in comparisons.groupby('variant'):
 assert len(g)==18;running=0.
 for rank,(_,row) in enumerate(g.sort_values('p').iterrows()):
  running=max(running,min(1.,(18-rank)*row.p));assert abs(running-row.p_Holm)<1e-12
env=json.loads((root/'environment.json').read_text());checks=env['original_gpu_equivalence_checks']
if checks:assert len(checks)==30 and all(r['max_abs_physical_difference']<.001 for r in checks)
out=dict(protocol_sha256=(H/'protocol.sha256').read_text(),primary_targets_recomputed_from_raw_bins=checked_targets,stored_MAE_RMSE_bias_checks=metric_checks,event_contingency_table_checks=event_checks,primary_effect_checks=hypothesis_checks,holm_families_checked=4,models_original_gpu_equivalence_checked=len(checks),source='All primary targets are sums of288 observed NEA bins; no MSS reconstruction or missing-value filling',results_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.csv')})
(root/'independent_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
