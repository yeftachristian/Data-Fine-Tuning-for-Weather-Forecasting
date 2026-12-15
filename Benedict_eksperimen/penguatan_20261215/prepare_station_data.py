"""Prespecified precipitation QC; no model forecasts are read here."""
from pathlib import Path
import sys,json,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1]
sys.path[:0]=[str(R/'.review/audit_deps'),str(R/'Benedict_eksperimen/lanjutan_20261210')]
import numpy as np,pandas as pd
import aligned_data as D
P=json.loads((H/'protocol.json').read_text());assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==(H/'protocol.sha256').read_text()
out=H/'daily';out.mkdir(exist_ok=True);quality=H/'quality';quality.mkdir(exist_ok=True);coverage=[];checks=[]
for s in P['stations']:
 sid=s['id'];files=[H/f'raw/isd/{sid}_{y}.csv' for y in [2024,2025]]
 if not all(p.exists() for p in files):continue
 raw=pd.concat([pd.read_csv(p,dtype=str,keep_default_na=False) for p in files]);raw['t']=pd.to_datetime(raw.DATE,errors='coerce');moved=bool(((pd.to_numeric(raw.LATITUDE,errors='coerce')-s['latitude']).abs()>.05).any() or ((pd.to_numeric(raw.LONGITUDE,errors='coerce')-s['longitude']).abs()>.05).any());records=[]
 for col in ['AA1','AA2','AA3','AA4']:
  if col not in raw:continue
  for t,field in zip(raw['t'],raw[col]):
   if not field or pd.isna(t) or t.minute or t.second or t.hour%6:continue
   a=field.split(',')
   if len(a)!=4:continue
   duration,amount,condition,qc=a
   if duration not in ['06','12','24'] or amount=='9999' or not amount.isdigit() or qc not in ['0','1','4','5'] or condition in ['1','3','4','5','6','7','8','E','I','J']:continue
   if condition=='2' and int(amount)!=0:continue
   records.append(dict(t=t,hours=int(duration),mm=int(amount)/10,qc=qc,trace=condition=='2'))
 rec=pd.DataFrame(records);rows=[];conflicts=0
 for (t,h),g in rec.groupby(['t','hours']):
  if g.mm.max()-g.mm.min()>.000001:conflicts+=1;continue
  rows.append(dict(t=t,hours=h,mm=g.mm.iloc[0],strict=bool(g.qc.isin(['1','5']).any()),trace=bool(g['trace'].any())))
 clean=pd.DataFrame(rows);six=clean[clean.hours==6].set_index('t');bad=set();station_checks=[]
 for r in clean[clean.hours.isin([12,24])].itertuples():
  ts=pd.date_range(r.t-pd.Timedelta(hours=r.hours-6),r.t,freq='6h');v=six.mm.reindex(ts)
  if v.notna().all():
   delta=float(v.sum()-r.mm);agree=abs(delta)<=.40000001;station_checks.append(dict(station=sid,end=str(r.t),hours=r.hours,sum6=float(v.sum()),reported=r.mm,difference=delta,agrees=agree))
   if not agree:
    for t in ts:bad.add(t)
 checks.extend(station_checks);agreement=np.mean([x['agrees'] for x in station_checks]) if station_checks else np.nan;source=not moved and len(station_checks)>=30 and agreement>=.9
 days=pd.date_range(P['start'],P['end']);gauge=pd.DataFrame(index=days);modes={k:[] for k in ['precipitation','strict_QC','trace_upper']};count=0
 for day in days:
  ts=pd.date_range(day+pd.Timedelta(hours=6),day+pd.Timedelta(days=1),freq='6h');g=six.reindex(ts);valid=g.mm.notna().all() and not any(t in bad for t in ts)
  mm=float(g.mm.sum()) if valid else np.nan
  modes['precipitation'].append(mm);modes['strict_QC'].append(mm if valid and g['strict'].all() else np.nan);modes['trace_upper'].append(mm+.1*int(g['trace'].fillna(False).sum()) if valid else np.nan)
 for key,v in modes.items():gauge[key]=v
 gauge.to_csv(out/f'{sid}_gauge.csv',index_label='label_date');quarters=gauge.precipitation.groupby(gauge.index.quarter).count().to_dict();eligible=source and gauge.precipitation.notna().sum()>=180 and all(quarters.get(q,0)>=30 for q in range(1,5))
 grid=H/f'raw/era5/{sid}.json';location={}
 if grid.exists():
  rawgrid=json.loads(grid.read_text());hourly=pd.DataFrame(rawgrid['hourly']).set_index('time');hourly.index=pd.to_datetime(hourly.index);D.qc(D.aggregate(hourly)).to_csv(out/f'{sid}_era5.csv',index_label='label_date');location=dict(grid_latitude=rawgrid['latitude'],grid_longitude=rawgrid['longitude'])
 coverage.append(dict(station=sid,name=s['name'],country=s['country'],records=len(raw),valid_6h=len(six),conflicting_intervals=conflicts,moved=moved,consistency_comparisons=len(station_checks),consistency_agreement=agreement,source_eligible=source,valid_dates=int(gauge.precipitation.notna().sum()),strict_dates=int(gauge.strict_QC.notna().sum()),quarter_counts=json.dumps(quarters),station_eligible=eligible,heavy50=int((gauge.precipitation>=50).sum()),heavy100=int((gauge.precipitation>=100).sum()),maximum_mm=float(gauge.precipitation.max()),**location))
 print(coverage[-1],flush=True)
pd.DataFrame(coverage).to_csv(quality/'coverage.csv',index=False);pd.DataFrame(checks).to_csv(quality/'consistency_checks.csv',index=False)
print('Prepared',len(coverage),'stations; eligible',sum(r['station_eligible'] for r in coverage),flush=True)
