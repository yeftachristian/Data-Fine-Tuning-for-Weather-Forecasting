from pathlib import Path
import urllib.request,urllib.parse,json,hashlib,datetime,time,gzip,concurrent.futures
H=Path(__file__).resolve().parent;P=json.loads((H/'protocol.json').read_text());assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==(H/'protocol.sha256').read_text()
raw=H/'raw';raw.mkdir(exist_ok=True)
tasks=[]
for s in P['stations']:
 for y in [2024,2025]:tasks.append((f'isd/{s["id"]}_{y}.csv',f'https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{s["id"]}.csv'))
 args=dict(latitude=s['latitude'],longitude=s['longitude'],start_date=P['context_start'],end_date='2025-08-24',hourly='temperature_2m,relative_humidity_2m,precipitation',timezone='Asia/Jakarta',models='era5')
 tasks.append((f'era5/{s["id"]}.json','https://archive-api.open-meteo.com/v1/archive?'+urllib.parse.urlencode(args)))
def fetch(t):
 name,url=t;p=raw/name;p.parent.mkdir(exist_ok=True,parents=True)
 for attempt in range(4):
  try:
   if not p.exists():
    req=urllib.request.Request(url,headers={'User-Agent':'Academic-frozen-weather-validation','Accept-Encoding':'gzip'})
    with urllib.request.urlopen(req,timeout=90) as r:
     b=r.read()
     if r.headers.get('Content-Encoding')=='gzip':b=gzip.decompress(b)
    if name.endswith('.csv'):assert b.startswith(b'"STATION"'),b[:100]
    else:assert 'hourly' in json.loads(b)
    p.write_bytes(b)
   print('OK',name,p.stat().st_size,flush=True)
   return dict(file=name,url=url,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),accessed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
  except Exception as e:
   if attempt==3:return dict(file=name,url=url,error=str(e))
   time.sleep(3*(attempt+1))
out=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
 for row in ex.map(fetch,tasks):
  out.append(row);(H/'download_manifest.json').write_text(json.dumps(out,indent=2))
print('DONE',len(out),'failures',sum('error'in r for r in out),flush=True)
