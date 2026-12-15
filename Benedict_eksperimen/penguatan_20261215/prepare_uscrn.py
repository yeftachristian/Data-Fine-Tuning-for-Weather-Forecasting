"""USCRN hourly-to-daily conversion and same-provider daily consistency audit."""
from pathlib import Path
import sys,json,hashlib,io
H=Path(__file__).resolve().parent;R=H.parents[1];sys.path[:0]=[str(R/'.review/audit_deps'),str(R/'Benedict_eksperimen/lanjutan_20261210')]
import pandas as pd,numpy as np
import aligned_data as D
P=json.loads((H/'uscrn_protocol.json').read_text());assert hashlib.sha256((H/'uscrn_protocol.json').read_bytes()).hexdigest()==(H/'uscrn_protocol.sha256').read_text();out=H/'uscrn_daily';out.mkdir(exist_ok=True);quality=H/'uscrn_quality';quality.mkdir(exist_ok=True);cover=[];checks=[];targets=[];malformed=[]
def read_records(p,columns):
 good=[]
 for n,line in enumerate(p.read_text().splitlines(),1):
  a=line.split()
  if '\x00' in line or len(a)!=columns or not a[0].isdigit():
   malformed.append(dict(file=str(p.relative_to(H)),line=n,reason='NUL or malformed record; excluded, never reconstructed'));continue
  good.append(line)
 return pd.read_csv(io.StringIO('\n'.join(good)),sep=r'\s+',header=None,dtype=str)
for s in P['stations']:
 sid=s['id'];hs=[H/f'uscrn_raw/hourly02/{sid}_{y}.txt' for y in [2024,2025,2026]];ds=[H/f'uscrn_raw/daily01/{sid}_{y}.txt' for y in [2024,2025,2026]]
 if not all(p.exists() for p in hs+ds):continue
 raw=pd.concat([read_records(p,38) for p in hs],ignore_index=True);daily=pd.concat([read_records(p,28) for p in ds],ignore_index=True)
 assert (raw[0].astype(int)==int(sid)).all() and (daily[0].astype(int)==int(sid)).all()
 raw['t']=pd.to_datetime(raw[1]+raw[2].str.zfill(4),format='%Y%m%d%H%M');raw['local_day']=pd.to_datetime(raw[3],format='%Y%m%d')-pd.to_timedelta((raw[4].str.zfill(4)=='0000').astype(int),unit='D');raw['p']=pd.to_numeric(raw[12],errors='coerce');raw['temp']=pd.to_numeric(raw[9],errors='coerce');raw.loc[raw.p<0,'p']=np.nan;raw.loc[(raw.temp< -60)|(raw.temp>60),'temp']=np.nan
 moved=bool(((raw[7].astype(float)-s['latitude']).abs()>.05).any() or ((raw[6].astype(float)-s['longitude']).abs()>.05).any());conflicts=0
 dup=raw.duplicated('t',keep=False)
 for t,g in raw[dup].groupby('t'):
  if g.p.dropna().nunique()>1 or g.temp.dropna().nunique()>1:raw.loc[raw.t==t,['p','temp']]=np.nan;conflicts+=1
 raw=raw.drop_duplicates('t').set_index('t').sort_index();daily.index=pd.to_datetime(daily[1],format='%Y%m%d');assert daily.index.is_unique
 bad=set();stationchecks=[]
 for day,g in raw.groupby('local_day'):
  if len(g)!=24 or not g.p.notna().all() or day not in daily.index:continue
  ref=float(daily.loc[day,9])
  if ref<0:continue
  delta=float(g.p.sum()-ref);agree=abs(delta)<=.20000001;stationchecks.append(dict(station=sid,local_date=str(day.date()),sum_hourly=float(g.p.sum()),daily_reference=ref,difference=delta,agrees=agree))
  if not agree:bad.update(g.index)
 checks.extend(stationchecks);agreement=float(np.mean([r['agrees'] for r in stationchecks])) if stationchecks else np.nan;source=not moved and len(stationchecks)>=180 and agreement>=.95
 days=pd.date_range(P['start'],P['end']);gauge=pd.DataFrame(index=days);allp=[];primary=[];cold=0
 for day in days:
  ts=pd.date_range(day+pd.Timedelta(hours=1),day+pd.Timedelta(days=1),freq='h');g=raw.reindex(ts);valid=g.p.notna().all() and not any(t in bad for t in ts);nonfreezing=bool(g.temp.notna().all() and (g.temp>0).all());mm=float(g.p.sum()) if valid else np.nan
  allp.append(mm);primary.append(mm if valid and nonfreezing else np.nan)
  if valid and not nonfreezing:cold+=1
  targets.append(dict(station=sid,label_date=str(day.date()),valid_hour_count=int(g.p.notna().sum()),complete=valid,nonfreezing=nonfreezing,precipitation_mm=mm,primary_mm=primary[-1]))
 gauge['precipitation']=primary;gauge['all_precipitation']=allp;gauge.to_csv(out/f'{sid}_gauge.csv',index_label='label_date');quarters=gauge.precipitation.groupby(gauge.index.quarter).count().to_dict();eligible=source and gauge.precipitation.notna().sum()>=365 and all(quarters.get(q,0)>=60 for q in range(1,5))
 grid=H/f'uscrn_raw/era5/{sid}.json';location={}
 if grid.exists():
  z=json.loads(grid.read_text());hourly=pd.DataFrame(z['hourly']).set_index('time');hourly.index=pd.to_datetime(hourly.index);d=D.aggregate(hourly)
  d.loc[(d.temperature< -60)|(d.temperature>60),'temperature']=np.nan;d.loc[(d.humidity<0)|(d.humidity>100),'humidity']=np.nan;d.loc[d.precipitation<0,'precipitation']=np.nan;d.to_csv(out/f'{sid}_era5.csv',index_label='label_date');location=dict(grid_latitude=z['latitude'],grid_longitude=z['longitude'],input_days_below15=int((d.temperature<15).sum()))
 cover.append(dict(station=sid,name=s['name'],region=s['region'],hourly_records=len(raw),conflicting_duplicates=conflicts,moved=moved,consistency_comparisons=len(stationchecks),consistency_agreement=agreement,source_eligible=source,valid_dates=int(gauge.precipitation.notna().sum()),all_precip_dates=int(gauge.all_precipitation.notna().sum()),cold_or_missing_temperature_days=cold,quarter_counts=json.dumps(quarters),station_eligible=eligible,heavy50=int((gauge.precipitation>=50).sum()),heavy100=int((gauge.precipitation>=100).sum()),maximum_mm=float(gauge.precipitation.max()),**location));print(cover[-1],flush=True)
pd.DataFrame(cover).to_csv(quality/'coverage.csv',index=False);pd.DataFrame(checks).to_csv(quality/'local_day_consistency.csv',index=False);pd.DataFrame(targets).to_csv(quality/'target_audit.csv',index=False);pd.DataFrame(malformed).to_csv(quality/'malformed_records.csv',index=False)
print('Prepared',len(cover),'eligible',sum(r['station_eligible'] for r in cover),flush=True)
