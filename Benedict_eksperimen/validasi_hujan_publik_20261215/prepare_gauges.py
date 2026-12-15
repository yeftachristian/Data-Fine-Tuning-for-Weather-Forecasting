"""Provider/clock/missingness gates fixed before any forecast comparison."""
from pathlib import Path
import sys,json,hashlib,argparse,warnings
H=Path(__file__).resolve().parent;R=H.parents[1]
for dep in ['audit_deps']: 
 if (R/'.review'/dep).exists():sys.path.append(str(R/'.review'/dep))
sys.path.insert(0,str(R/'Benedict_eksperimen/lanjutan_20261210'))
import numpy as np,pandas as pd
import aligned_data as D
ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
P=json.loads((H/'protocol.json').read_text());assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==(H/'protocol.sha256').read_text()
assert hashlib.sha256((H/'amendment_before_inference.json').read_bytes()).hexdigest()==(H/'amendment.sha256').read_text()
progress=json.loads((H/'download_progress.json').read_text())
if not args.partial:assert progress['completed_days']==progress['total_days'] and progress['last_day']==P['raw_api_end']
O=H/('quality_partial' if args.partial else 'quality');O.mkdir(exist_ok=True)
manifest=json.loads((H/'raw_manifest.json').read_text());mfiles={x['file']:x for x in manifest if 'error' not in x}
ids=[s['id'] for s in P['stations']];meta={s['id']:s for s in P['stations']};vals={sid:{} for sid in ids};conflicts={sid:set() for sid in ids};invalid={sid:0 for sid in ids};moved={sid:False for sid in ids}
for name,entry in mfiles.items():
 path=H/'raw'/name
 if not args.partial:assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256'],name
 if not name.startswith('nea/'):continue
 x=json.loads(path.read_text())['data'];assert x['readingType']=='TB1 Rainfall 5 Minute Total F' and x['readingUnit']=='mm'
 for s in x['stations']:
  sid=s['id']
  if sid in meta:
   for axis in ['latitude','longitude']:
    if abs(s['location'][axis]-meta[sid]['location'][axis])>1e-5:moved[sid]=True
 for row in x['readings']:
  t=pd.Timestamp(row['timestamp']).tz_convert('Asia/Singapore')
  for item in row['data']:
   sid=item['stationId']
   if sid not in vals:continue
   value=item['value'];valid=isinstance(value,(int,float)) and not isinstance(value,bool) and np.isfinite(value) and value>=0 and t.minute%5==0 and t.second==0 and t.microsecond==0
   if not valid:invalid[sid]+=1;value=np.nan
   if t in vals[sid] and not (pd.isna(value) and pd.isna(vals[sid][t])) and value!=vals[sid][t]:conflicts[sid].add(t)
   vals[sid][t]=value
def exact(s,begin,end):
 ix=pd.date_range(begin+pd.Timedelta(minutes=5),end,freq='5min');v=s.reindex(ix)
 return float(v.sum()) if len(v)==len(ix) and v.notna().all() else np.nan,int(v.notna().sum()),len(ix)
civilrows=[];dailyrows=[];coverage=[];strictrows=[]
targetdates=pd.date_range(P['target_start'],P['target_end'],tz='Asia/Singapore');civildates=pd.date_range('2026-09-30','2026-12-01',tz='Asia/Singapore')
for sid in ids:
 s=pd.Series(vals[sid],dtype=float).sort_index()
 for t in conflicts[sid]:s.loc[t]=np.nan
 mss=[]
 for month in ['202609','202610','202611','202612']:
  name=f'mss/{sid}_{month}.csv'
  if name not in mfiles:continue
  df=pd.read_csv(H/'raw'/name,encoding='utf-8-sig',na_values=['-',' - ','','NA']);df.columns=df.columns.str.strip()
  for _,r in df.iterrows():
   day=pd.Timestamp(year=int(r.Year),month=int(r.Month),day=int(r.Day),tz='Asia/Singapore');total=pd.to_numeric(r['Daily Rainfall Total (mm)'],errors='coerce')
   mx=[pd.to_numeric(r[c],errors='coerce') for c in ['Highest 30 min Rainfall (mm)','Highest 60 min Rainfall (mm)','Highest 120 min Rainfall (mm)']]
   seq=[v for v in [*mx,total] if pd.notna(v)];valid=pd.notna(total) and total>=0 and all(v>=0 for v in seq) and all(b+.200001>=a for a,b in zip(seq,seq[1:]))
   mss.append(dict(date=day,total=float(total) if valid else np.nan,valid=valid,max30=float(mx[0]) if pd.notna(mx[0]) else np.nan))
 mt={r['date']:r for r in mss};civil={}
 for day in civildates:
  total,n,expected=exact(s,day,day+pd.Timedelta(days=1));row=mt.get(day,{});ref=row.get('total',np.nan);delta=total-ref if np.isfinite(total) and np.isfinite(ref) else np.nan
  good=bool(np.isfinite(delta) and abs(delta)<=.200001)
  civil[day]=dict(station=sid,date=str(day.date()),nea_bins=n,expected_bins=expected,nea_total=total,mss_total=ref,difference=delta,compared=bool(np.isfinite(delta)),consistent=good,mss_valid=bool(np.isfinite(ref)))
 civilrows.extend(civil.values());comp=[x for x in civil.values() if x['compared']];rate=sum(x['consistent'] for x in comp)/len(comp) if comp else 0
 source_eligible=len(comp)>=20 and rate>=.9 and not moved[sid]
 for day in targetdates:
  nxt=day+pd.Timedelta(days=1);raw,n,_=exact(s,day+pd.Timedelta(hours=8),nxt+pd.Timedelta(hours=8));e0,n0,_=exact(s,day,day+pd.Timedelta(hours=8));e1,n1,_=exact(s,nxt,nxt+pd.Timedelta(hours=8));c0=civil[day];c1=civil[nxt]
  # Both bounding civil days must have a valid MSS total; any available full-day
  # comparison must pass. Missing afternoon bins may use the anchored identity.
  daygate=c0['mss_valid'] and c1['mss_valid'] and (not c0['compared'] or c0['consistent']) and (not c1['compared'] or c1['consistent'])
  edgegate=np.isfinite(e0) and np.isfinite(e1) and e0<=c0['mss_total']+.200001 and e1<=c1['mss_total']+.200001
  anchored=c0['mss_total']-e0+e1 if edgegate else np.nan
  if np.isfinite(anchored) and anchored<0:anchored=np.nan
  amount=np.nan;mode='missing_or_failed_QC'
  if daygate:
   if np.isfinite(raw):amount=raw;mode='288_bin_direct'
   # Pre-inference amendment: no reconstructed primary targets. Anchored amounts
   # remain an internal measurement diagnostic only, never missing-value filling.
  primary=amount if source_eligible else np.nan
  # Timing diagnostics shift one bin without choosing the best-performing offset.
  shifts={}
  for delta in [-5,5]:
   v,_,_=exact(s,day+pd.Timedelta(hours=8,minutes=delta),nxt+pd.Timedelta(hours=8,minutes=delta));shifts[f'shift_{delta:+d}_minutes']=v if source_eligible and daygate else np.nan
  dailyrows.append(dict(station=sid,label_date=str(day.date()),precipitation=primary,strict_288=raw if source_eligible and daygate and np.isfinite(raw) else np.nan,unquarantined_amount=amount,mode=mode,raw_bins=n,edge0_bins=n0,edge1_bins=n1,bounding_day_gate=bool(daygate),source_eligible=bool(source_eligible),anchored_amount=anchored,direct_minus_anchored=raw-anchored if np.isfinite(raw) and np.isfinite(anchored) else np.nan,**shifts))
 rows=[r for r in dailyrows if r['station']==sid];nvalid=sum(np.isfinite(r['precipitation']) for r in rows)
 coverage.append(dict(station=sid,name=meta[sid]['name'],raw_points=len(s),invalid_points=invalid[sid],conflicting_duplicate_times=len(conflicts[sid]),metadata_changed=moved[sid],civil_comparisons=len(comp),civil_agreement_fraction=rate,source_eligible=bool(source_eligible),valid_target_days=nvalid,strict_target_days=sum(np.isfinite(r['strict_288']) for r in rows),reconstructed_target_days=sum(np.isfinite(r['precipitation']) and r['mode']!='288_bin_direct' for r in rows),inference_eligible=bool(source_eligible and nvalid>=40)))
pd.DataFrame(civilrows).to_csv(O/'civil_day_checks.csv',index=False);daily=pd.DataFrame(dailyrows);daily.to_csv(O/'daily_target_audit.csv',index=False);pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False)
if not args.partial:
 out=H/'daily';out.mkdir(exist_ok=True);grid=json.loads((H/'raw/era5_inputs.json').read_text());assert len(grid)==5
 for st,g in zip(P['stations'],grid):
  sid=st['id'];a=pd.DataFrame(g['hourly']);a.index=pd.to_datetime(a.pop('time'));gd=D.qc(D.aggregate(a)).loc['2026-09-01':'2026-11-30'];assert gd.notna().all().all();gd.to_csv(out/f'{sid}_era5.csv',index_label='label_date')
  yy=daily[daily.station==sid].set_index('label_date');yy.index=pd.to_datetime(yy.index);y=yy[['precipitation','strict_288','shift_-5_minutes','shift_+5_minutes']].reindex(gd.index);y.to_csv(out/f'{sid}_gauge.csv',index_label='label_date')
 (O/'COMPLETE.json').write_text(json.dumps(dict(protocol_sha256=(H/'protocol.sha256').read_text(),raw_manifest_sha256=hashlib.sha256((H/'raw_manifest.json').read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),quality_only_no_forecast_scores=True),indent=2))
print(pd.DataFrame(coverage).to_string(index=False));print('Partial:',args.partial,'downloaded days',progress['completed_days'])
