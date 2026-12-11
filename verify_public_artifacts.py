"""Verify publication manifests and reproduce public grid MAE without BMKG."""
from pathlib import Path
import json,hashlib,csv,argparse,sys
import numpy as np
R=Path(__file__).resolve().parent;H=R/'Benedict_eksperimen/lanjutan_20261210'
def verify_manifest(path):
 m=json.loads(path.read_text())
 for row in m['files']:
  p=(R/row['path']).resolve()
  assert p.is_relative_to(R),row['path']
  assert p.is_file(),f"Missing {row['path']}: extract the release asset at repository root."
  assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['path']
 return len(m['files'])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--check-model',action='store_true');args=ap.parse_args()
 n=verify_manifest(R/'PUBLIC_MANIFEST.json')+verify_manifest(R/'ARTIFACT_MANIFEST.json')
 variables=['temperature','humidity','precipitation'];count=0;maximum=0.
 with (H/'analysis/metrics_seed.csv').open(newline='') as f:rows=list(csv.DictReader(f))
 for ds in ['A','C']:
  base=H/'runs_gpu/A/predictions';truth=np.load(base/f'{ds}__truth.npz')['truth'].astype(float)
  cache={}
  for row in [x for x in rows if x['dataset']==ds]:
   key=(row['method'],row['seed'])
   if key not in cache:cache[key]=np.load(base/f'{ds}__{key[0]}__s{key[1]}.npz')['pred'].astype(float)
   actual=float(np.nanmean(np.abs(cache[key]-truth),axis=(0,1))[variables.index(row['target'])])
   delta=abs(actual-float(row['MAE']));maximum=max(maximum,delta)
   assert np.isclose(actual,float(row['MAE']),rtol=1e-10,atol=1e-10),(ds,key,row['target'],actual,row['MAE'])
   count+=1
 methods=['CL','FL','FL-publicFT','FL-clientFT','CL-publicFT','CL-clientFT']
 for fold in ['A','B']:
  base=H/'runs_gpu'/fold;env=json.loads((base/'environment.json').read_text());metric=json.loads((base/'metrics.json').read_text())
  assert env['cuda'] and sorted(metric['runs'])==['42','43','44','45','46']
  assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==env['protocol_sha256']
  for file,sha in env['code_sha256'].items():
   p=R/'Benedict_eksperimen/sumber/v5/models.py' if file=='models.py' else H/file
   assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,file
  for seed in range(42,47):
   for method in methods:assert (base/f's{seed}_{method}.pt').is_file()
 if args.check_model:
  import pandas as pd,torch
  torch.set_num_threads(2)
  sys.path[:0]=[str(H),str(R/'Benedict_eksperimen/sumber/v5')]
  import aligned_data as D
  from models import create_model
  zones={p.stem[7:]:pd.read_csv(p,index_col='label_date',parse_dates=True) for p in sorted((H/'data_aligned').glob('client_*.csv'))}
  public={p.stem[7:]:pd.read_csv(p,index_col='label_date',parse_dates=True) for p in sorted((H/'data_aligned').glob('public_*.csv'))}
  fold=D.make_fold(zones,public);split=fold['test'];m=create_model(dict(model_type='lstm',hidden=64,weight_decay=.001,linear_skip=True),5,3)
  m.load_state_dict(torch.load(H/'runs_gpu/A/s42_FL-publicFT.pt',map_location='cpu',weights_only=True));m.eval()
  with torch.no_grad():out=m(torch.as_tensor(split['X'][:16],dtype=torch.float32)).numpy()
  pred=fold['space'].inverse_targets(out[:,:,:3]);archived=np.load(H/'runs_gpu/A/predictions/A__FL-publicFT__s42.npz')['pred'][:16]
  assert np.allclose(pred,archived,rtol=1e-4,atol=1e-4),float(np.max(np.abs(pred-archived)))
  print('Saved FL-publicFT seed42 CPU inference matches the archived GPU predictions within1e-4 tolerance.')
 print(f'PASS: {n} manifested files;60 checkpoint paths; {count} A/C MAEs recomputed; max absolute MAE difference {maximum:.3g}.')
 print('BMKG station inputs/targets/predictions are excluded. Full station recomputation requires authorized local data.')
if __name__=='__main__':main()
