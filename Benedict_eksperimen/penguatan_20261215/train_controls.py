"""Additional fixed-budget, identical-date-count client continuation; train/val only."""
from pathlib import Path
import sys,json,math,time,hashlib,copy,argparse
H=Path(__file__).resolve().parent;R=H.parents[1];B=R/'Benedict_eksperimen/lanjutan_20261210'
sys.path[:0]=[str(R/'.review/train_deps'),str(R/'.review/audit_deps'),str(B),str(R/'Benedict_eksperimen/sumber/v5')]
import numpy as np,pandas as pd,torch
import aligned_data as D
import run_training as T
from models import create_model
torch.set_num_threads(2);torch.set_num_interop_threads(1)
P=json.loads((H/'protocol.json').read_text());assert hashlib.sha256((H/'protocol.json').read_bytes()).hexdigest()==(H/'protocol.sha256').read_text()
args=argparse.ArgumentParser();args.add_argument('--source',choices=['client','public'],default='client');source=args.parse_args().source;method='FL-'+source+'Matched'
if source=='public':assert hashlib.sha256((H/'paired_cpu_amendment.json').read_bytes()).hexdigest()==(H/'paired_cpu_amendment.sha256').read_text()
read=lambda p:pd.read_csv(p,index_col='label_date',parse_dates=True)
zones={p.stem[7:]:read(p) for p in sorted((B/'data_aligned').glob('client_*.csv'))};public={p.stem[7:]:read(p) for p in sorted((B/'data_aligned').glob('public_*.csv'))}
# Non-None placeholder selects original B cutoffs without requiring private test data.
station_path=B/'data_aligned/bmkg_primary.csv';station=read(station_path) if station_path.exists() else pd.DataFrame(index=pd.date_range('2024-06-16',periods=40),columns=D.VARS,dtype=float)
fold=D.make_fold(zones,public,station)
tr=fold['train'];pu=fold['public'];pw=T.pos_weight(tr);budget=20*math.ceil(len(pu['X'])/64);out=H/'controls';out.mkdir(exist_ok=True)
old=json.loads((B/'runs_gpu/B/metrics.json').read_text());assert np.allclose(fold['space'].scaler.data_min_,old['meta']['scaler_min'])
def stream(split,rng):
 pending=np.array([],int);tensors={k:torch.as_tensor(split[k],dtype=torch.float32) for k in ['X','y','mask','rain','rain_mask']}
 while True:
  while len(pending)<64:pending=np.concatenate([pending,rng.permutation(len(split['X']))])
  ii=pending[:64];pending=pending[64:];yield tuple(tensors[k][ii] for k in tensors)
for sd in range(42,47):
 dest=out/f's{sd}_{method}.pt'
 if dest.exists():print('Existing completed seed',sd,flush=True);continue
 rng=np.random.default_rng(sd+1000);indices=[]
 # Exact forecast-origin dates also imply matched calendar-month exposure.
 for t,n in zip(*np.unique(pu['t0'],return_counts=True)):
  ix=np.flatnonzero(tr['t0']==t);assert len(ix)>=n;indices.extend(rng.choice(ix,int(n),replace=False).tolist())
 ii=np.asarray(indices);assert len(ii)==len(pu['X']) and len(np.unique(ii))==len(ii)
 chosen=tr
 if source=='public':chosen=pu;ii=np.argsort(pu['t0'],kind='stable')
 split={k:(v[ii] if isinstance(v,np.ndarray) and len(v)==len(chosen['X']) else v) for k,v in chosen.items()}
 assert np.array_equal(np.sort(split['t0']),np.sort(pu['t0']))
 np.savez_compressed(out/(f's{sd}_public_matched_indices.npz' if source=='public' else f's{sd}_matched_indices.npz'),indices=ii,t0=split['t0'],sid=split['sid'])
 T.seed(sd+1000);model=create_model(T.SPEC,5,3);model.load_state_dict(torch.load(B/f'runs_gpu/B/s{sd}_FL.pt',weights_only=True,map_location='cpu'));opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.001);batches=stream(split,np.random.default_rng(sd+1000));start=time.perf_counter();hist=[]
 for step in range(budget):
  model.train();b=next(batches);opt.zero_grad();v=T.loss(model,b,pw)
  assert torch.isfinite(v);v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
  if (step+1)%266==0 or step+1==budget:
   elapsed=time.perf_counter()-start;print('seed',sd,'step',step+1,'/',budget,'seconds',round(elapsed,1),flush=True)
  if (step+1)%math.ceil(len(pu['X'])/64)==0:hist.append(dict(step=step+1,validation_loss=T.validation(model,fold['val'],pw)))
 torch.save(T.state(model),dest)
 pred,prob=T.predict(model,fold['val'],fold['space']);threshold=T.threshold(fold['val']['truth'][:,:,2],prob)
 report=dict(seed=sd,method=method,device='CPU',unique_windows=len(ii),unique_dates=len(np.unique(split['t0'])),matches_public_t0_histogram=True,total_updates=budget,examples_presented=budget*64,selection='final fixed-budget weights',validation_threshold=threshold,history=hist,time_s=time.perf_counter()-start,torch=torch.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
 (out/f's{sd}_{method}.json').write_text(json.dumps(report,indent=2));print('COMPLETED',method,'seed',sd,flush=True)
