"""Quality/coverage audit only. Does not load models or inspect forecast errors."""
from pathlib import Path
import sys,json,hashlib,datetime
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'.review/audit_deps'),str(R/'Benedict_eksperimen/lanjutan_20261210')]
import numpy as np,pandas as pd
import aligned_data as D
H=R/'Benedict_eksperimen/validasi_noaa_20261214';out=H/'daily';out.mkdir(exist_ok=True)
P=json.loads((H/'protocol.json').read_text());assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==(H/'protocol.sha256').read_text()
for entry in json.loads((H/'raw_manifest.json').read_text()):
 if 'error' in entry:continue
 rawfile=H/f"raw/{entry['id']}_2026.psv"
 assert rawfile.exists() and hashlib.sha256(rawfile.read_bytes()).hexdigest()==entry['sha256'],f'Original NOAA snapshot required: {rawfile.name}'
era=json.loads((H/'era5_manifest.json').read_text())
assert hashlib.sha256((H/'raw/era5_station_inputs.json').read_bytes()).hexdigest()==era['sha256'],'Original ERA5 snapshot required'
amend=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),before_model_inference=True,original_protocol_sha256=(H/'protocol.sha256').read_text(),clarifications=[
 'The 72-hypothesis Holm family is 3 contrasts x 3 variables x (7 additional physical stations plus their pooled summary). Hang Nadim is a same-site diagnostic outside the inferential family. Unavailable hypotheses remain p=1.',
 'Rainfall from source 412 is quarantined pending independent verification. Quality audit (before model inference) found repeated unflagged implausible Changi 24-hour totals (including 1469.9 mm) and hourly amounts with uncertain accumulation periods. The only other rain-reporting selected station is Senai, also source 412. Hence no NOAA rainfall outcome is used for confirmatory inference, and no replacement station is selected.',
 'Secondary all-variable station-input windows are unavailable after rainfall quarantine; report zero eligible rather than fill rainfall from another source. Primary ERA5-input temperature/RH transfer remains evaluable.',
 'Timestamp matching is at or before each scheduled local observation within 30 minutes, with QC applied before selection; otherwise the scheduled component is missing. Daily values require all three components. Rain values are never substituted from ERA5 into observation targets.'
 ])
ap=H/'protocol_amendment_pre_inference.json'
if not ap.exists():ap.write_text(json.dumps(amend,indent=2),encoding='utf8');(H/'protocol_amendment.sha256').write_text(hashlib.sha256(ap.read_bytes()).hexdigest())
days=pd.date_range('2026-09-01','2026-11-30');cov=[];qa=[]
def good(d,v):
 q=d[v+'_Quality_Code'];src=d[v+'_Source_Code'];ok=q.eq('')
 if v!='temperature':
  ok|=src.isin(['313','314','315','322','335','343','344','346'])&q.isin(['0','1','4','5','9'])
  ok|=src.isin(['220','221','222','223','347','348'])&q.isin(['1','4'])
  ok|=src.eq('345')&q.eq('0')
 x=pd.to_numeric(d[v],errors='coerce');lo,hi=(15,40) if v=='temperature' else (0,100)
 return x.where(ok&x.between(lo,hi))
grid=json.loads((H/'raw/era5_station_inputs.json').read_text())
for st,g in zip(P['stations'],grid):
 sid=st['GHCN_ID'];h=pd.DataFrame(g['hourly']);h.index=pd.to_datetime(h.pop('time'));gd=D.qc(D.aggregate(h)).reindex(days);gd.to_csv(out/f'{sid}_era5.csv',index_label='label_date')
 dly=pd.DataFrame(np.nan,index=days,columns=D.VARS);raw=H/f'raw/{sid}_2026.psv'
 if raw.exists():
  d=pd.read_csv(raw,sep='|',dtype=str,keep_default_na=False);d=d[(d.DATE>='2026-08-31')&(d.DATE<'2026-12-02')].copy();d.index=pd.to_datetime(d.DATE)+pd.Timedelta(hours=7)
  for src,v in [('temperature','temperature'),('relative_humidity','humidity')]:
   vals=good(d,src).dropna();assert vals.index.is_unique;vals=vals.sort_index()
   parts=[]
   for hour in [7,13,18]:
    stamps=days+pd.Timedelta(hours=hour);parts.append(vals.reindex(stamps,method='ffill',tolerance=pd.Timedelta(minutes=30)).to_numpy())
   dly[v]=(2*parts[0]+parts[1]+parts[2])/4
  for v in ['precipitation','precipitation_24_hour']:
   a=pd.to_numeric(d[v],errors='coerce');valid=a.notna();qa.append(dict(station=sid,variable=v,reported=int(valid.sum()),minimum=float(a.min()) if valid.any() else None,maximum=float(a.max()) if valid.any() else None,above_300=int((a>300).sum()),sources=d.loc[valid,v+'_Source_Code'].value_counts().to_dict(),status='quarantined: source provenance/period anomalies' if valid.any() else 'not reported'))
 dly.to_csv(out/f'{sid}_noaa.csv',index_label='label_date')
 t=dly.loc['2026-10-01':];cov.append(dict(station=sid,name=st['NAME'],role=st['role'],raw_available=raw.exists(),temperature_days=int(t.temperature.notna().sum()),humidity_days=int(t.humidity.notna().sum()),rain_days=0,secondary_complete_input_windows=0,era5_complete_days=int(gd.notna().all(axis=1).sum())))
pd.DataFrame(cov).to_csv(H/'coverage.csv',index=False);(H/'rain_quality_audit.json').write_text(json.dumps(qa,indent=2));print(pd.DataFrame(cov).to_string(index=False))
