from pathlib import Path
import json,hashlib,urllib.request,urllib.parse,time,gzip,concurrent.futures,datetime
H=Path(__file__).resolve().parent;P=json.loads((H/'uscrn_protocol.json').read_text());assert hashlib.sha256((H/'uscrn_protocol.json').read_bytes()).hexdigest()==(H/'uscrn_protocol.sha256').read_text();raw=H/'uscrn_raw';raw.mkdir(exist_ok=True);tasks=[]
for s in P['stations']:
 for y in [2024,2025,2026]:
  for prod,prefix in [('hourly02','CRNH0203'),('daily01','CRND0103')]:tasks.append((f'{prod}/{s["id"]}_{y}.txt',f'https://www.ncei.noaa.gov/pub/data/uscrn/products/{prod}/{y}/{prefix}-{y}-{s["filename"]}.txt'))
 args=dict(latitude=s['latitude'],longitude=s['longitude'],start_date=P['context_start'],end_date='2026-12-01',hourly='temperature_2m,relative_humidity_2m,precipitation',timezone='Asia/Jakarta',models='era5')
 tasks.append((f'era5/{s["id"]}.json','https://archive-api.open-meteo.com/v1/archive?'+urllib.parse.urlencode(args)))
def fetch(t):
 name,url=t;p=raw/name;p.parent.mkdir(exist_ok=True,parents=True)
 for attempt in range(4):
  try:
   if not p.exists():
    req=urllib.request.Request(url,headers={'User-Agent':'Academic-frozen-USCRN-validation','Accept-Encoding':'gzip'})
    with urllib.request.urlopen(req,timeout=90) as r:
     b=r.read()
     if r.headers.get('Content-Encoding')=='gzip':b=gzip.decompress(b)
    if name.endswith('.txt'):assert b[:5].decode().strip().isdigit(),b[:100]
    else:assert 'hourly' in json.loads(b)
    p.write_bytes(b)
   print('OK',name,p.stat().st_size,flush=True);return dict(file=name,url=url,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),accessed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
  except Exception as e:
   if attempt==3:return dict(file=name,url=url,error=str(e))
   time.sleep(3*(attempt+1))
out=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
 for r in ex.map(fetch,tasks):out.append(r);(H/'uscrn_download_manifest.json').write_text(json.dumps(out,indent=2))
print('DONE',len(out),'failures',sum('error'in x for x in out),flush=True)
