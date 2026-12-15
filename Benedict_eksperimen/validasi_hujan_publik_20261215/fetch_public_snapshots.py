"""Refresh only clearly licensed NEA/API and ERA5 snapshots; never fetch MSS website exports.

Current-year sources can change. Frozen daily gauge CSVs and masks reproduce the
published model comparison; a refreshed raw file must match its original hash to
be called the original snapshot. MSS reference exports remain local/not bundled.
"""
from pathlib import Path
import json,urllib.request,urllib.error,time,hashlib,gzip
H=Path(__file__).resolve().parent;out=H/'refreshed_public_raw';out.mkdir(exist_ok=True);last=0.
rows=json.loads((H/'raw_manifest.json').read_text());report=[]
for row in rows:
 if 'error' in row or not (row['file'].startswith('nea/') or row['file']=='era5_inputs.json'):continue
 dest=out/row['file'];dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():
  if row['file'].startswith('nea/'):time.sleep(max(0,2.1-(time.monotonic()-last)));last=time.monotonic()
  try:
   req=urllib.request.Request(row['url'],headers={'User-Agent':'Research-reproduction-public-weather-data','Accept-Encoding':'gzip'})
   with urllib.request.urlopen(req,timeout=45) as r:
    b=r.read()
    if r.headers.get('Content-Encoding')=='gzip':b=gzip.decompress(b)
   dest.write_bytes(b)
  except urllib.error.HTTPError as e:
   if e.code==429:print('Rate limited; retry later using provider Retry-After');break
   report.append(dict(file=row['file'],error=str(e)));continue
 digest=hashlib.sha256(dest.read_bytes()).hexdigest();report.append(dict(file=row['file'],sha256=digest,matches_original=digest==row['sha256']))
(out/'refresh_report.json').write_text(json.dumps(report,indent=2));print('Checked',len(report),'public files; original daily snapshots were not overwritten.')
