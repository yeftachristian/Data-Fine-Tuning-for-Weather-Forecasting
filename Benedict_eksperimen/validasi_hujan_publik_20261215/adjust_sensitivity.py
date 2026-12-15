"""Apply the same fixed18-comparison family to each secondary Bartlett lag.
This conservative secondary reporting step never changes the primary decision.
"""
from pathlib import Path
import csv,json,hashlib
H=Path(__file__).resolve().parent;O=H/'results';path=O/'sensitivity.csv'
rows=list(csv.DictReader(path.open()));out=[]
for lag in ['6','13']:
 family=[r for r in rows if r['type']=='Bartlett_HAC' and r['setting']==lag];assert len(family)==18
 running=0.
 for rank,r in enumerate(sorted(family,key=lambda r:float(r['p']))):
  running=max(running,min(1.,(18-rank)*float(r['p'])));out.append(dict(station=r['station'],A=r['A'],B=r['B'],lag=int(lag),p=float(r['p']),p_Holm=running,interpretation='secondary sensitivity; not an independent confirmation'))
with (O/'secondary_HAC_adjusted.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
report=dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),families=2,hypotheses_per_family=18,minimum_adjusted_p=min(r['p_Holm'] for r in out),primary_results_unchanged=True)
(O/'secondary_HAC_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
