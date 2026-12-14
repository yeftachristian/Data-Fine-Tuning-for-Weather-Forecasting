"""Fetch current NOAA/ERA5 files and verify against frozen snapshot hashes.
Mutable upstream year files may change. The public daily snapshot suffices for frozen inference.
"""
from pathlib import Path
import json,urllib.request,hashlib
H=Path(__file__).resolve().parent;D=H/'raw';D.mkdir(exist_ok=True)
rows=json.loads((H/'raw_manifest.json').read_text())
era=json.loads((H/'era5_manifest.json').read_text());rows.append(dict(era,id='era5_station_inputs'))
for row in rows:
 if 'error' in row:print(row['id'],row['error'],'at original retrieval');continue
 p=D/(row['id']+('_2026.psv' if row['id']!='era5_station_inputs' else '.json'))
 if not p.exists():p.write_bytes(urllib.request.urlopen(row['url'],timeout=90).read())
 digest=hashlib.sha256(p.read_bytes()).hexdigest()
 print(row['id'],'MATCH' if digest==row['sha256'] else 'UPSTREAM CHANGED; do not overwrite frozen daily snapshot',digest)
