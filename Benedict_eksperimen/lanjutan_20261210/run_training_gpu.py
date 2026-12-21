"""Resumable CPU retraining; all outputs are new, original Drive snapshot is untouched."""
from pathlib import Path
import sys,os,json,time,copy,random,hashlib,platform,argparse,math
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'.review/train_deps'),str(ROOT/'.review/audit_deps'),str(ROOT/'Benedict_eksperimen/sumber/v5')]
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.linear_model import Ridge
from models import create_model
import aligned_data as D

SPEC=dict(model_type='lstm',hidden=64,weight_decay=.001,linear_skip=True)
DEVICE=torch.device('cuda');assert torch.cuda.is_available(),'GPU required'
BS=64;SEEDS=[42,43,44,45,46]
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s)
def state(m):return {k:v.detach().clone() for k,v in m.state_dict().items()}
def cpu_loader(split,shuffle=False):
    return DataLoader(TensorDataset(*[torch.as_tensor(split[k],dtype=torch.float32) for k in ['X','y','mask','rain','rain_mask']]),batch_size=BS,shuffle=shuffle,num_workers=0)
class DeviceLoader:
    def __init__(self,ld):self.ld=ld
    def __len__(self):return len(self.ld)
    def __iter__(self):
        for b in self.ld:yield tuple(v.to(DEVICE) for v in b)
def loader(split,shuffle=False):return DeviceLoader(cpu_loader(split,shuffle))

def pos_weight(split):
    ok=split['rain_mask'].astype(bool);p=split['rain'][ok].mean();return float(np.clip((1-p)/max(p,1e-3),.1,10))
def loss(m,b,pw):
    x,y,mask,r,rm=b;out=m(x)
    regression=(((out[:,:,:3]-y)**2)*mask).sum()/mask.sum().clamp_min(1)
    classification=torch.nn.functional.binary_cross_entropy_with_logits(out[:,:,3],r,pos_weight=torch.tensor(pw,device=DEVICE),reduction='none')
    return regression+(classification*rm).sum()/rm.sum().clamp_min(1)
def epoch(m,ld,pw,opt):
    m.train();total=0.;num=0
    for b in ld:
        opt.zero_grad();v=loss(m,b,pw)
        if not torch.isfinite(v):raise FloatingPointError('non-finite loss')
        v.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();total+=v.item()*len(b[0]);num+=len(b[0])
    return total/num
@torch.no_grad()
def validation(m,split,pw):
    m.eval();reg=regn=cla=clan=0.
    for b in loader(split):
        x,y,mask,r,rm=b;o=m(x)
        reg+=float((((o[:,:,:3]-y)**2)*mask).sum());regn+=float(mask.sum())
        v=torch.nn.functional.binary_cross_entropy_with_logits(o[:,:,3],r,pos_weight=torch.tensor(pw,device=DEVICE),reduction='none')
        cla+=float((v*rm).sum());clan+=float(rm.sum())
    return reg/regn+cla/max(clan,1)
def log(msg):print(time.strftime('%H:%M:%S'),msg,flush=True)

def base_cl(fold,pw,out,sd):
    path=out/f's{sd}_CL.pt';histpath=out/f's{sd}_CL_history.json'
    if path.exists():
        m=create_model(SPEC,5,3).to(DEVICE);m.load_state_dict(torch.load(path,weights_only=True));return m,json.loads(histpath.read_text())
    seed(sd);m=create_model(SPEC,5,3).to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=5)
    ld=loader(fold['train'],True);best=np.inf;beststate=state(m);bad=0;hist=[];start=time.perf_counter()
    for ep in range(50):
        tl=epoch(m,ld,pw,opt);vl=validation(m,fold['val'],pw);sched.step(vl)
        hist.append(dict(epoch=ep+1,train_loss=tl,val_loss=vl,lr=opt.param_groups[0]['lr']))
        if vl<best:best=vl;beststate=state(m);bad=0
        else:bad+=1
        log(f'{out.name} seed {sd} CL epoch {ep+1} val={vl:.6f}')
        if bad>=10:break
    m.load_state_dict(beststate);torch.save(beststate,path)
    info=dict(history=hist,total_updates=len(hist)*len(ld),time_s=time.perf_counter()-start,selected_epoch=int(np.argmin([r['val_loss'] for r in hist]))+1)
    histpath.write_text(json.dumps(info,indent=2));return m,info

def base_fl(fold,pw,out,sd):
    path=out/f's{sd}_FL.pt';histpath=out/f's{sd}_FL_history.json'
    if path.exists():
        m=create_model(SPEC,5,3).to(DEVICE);m.load_state_dict(torch.load(path,weights_only=True));return m,json.loads(histpath.read_text())
    seed(sd);m=create_model(SPEC,5,3).to(DEVICE);best=np.inf;beststate=state(m);hist=[];start=time.perf_counter()
    lds=[loader(c,True) for c in fold['clients']];weights=np.array([len(c['X']) for c in fold['clients']],float);weights/=weights.sum()
    resume=out/f's{sd}_FL_resume.pt'
    first=0
    if resume.exists():
        ck=torch.load(resume,weights_only=True);m.load_state_dict(ck['current']);beststate=ck['best'];hist=ck['history'];best=ck['best_val'];first=len(hist);torch.set_rng_state(ck['torch_rng'])
    for rnd in range(first,20):
        avg={k:torch.zeros_like(v) for k,v in m.state_dict().items()};roundstart=time.perf_counter()
        for w,ld in zip(weights,lds):
            lm=copy.deepcopy(m)
            for layer in lm.modules():
                if isinstance(layer,torch.nn.LSTM):layer.flatten_parameters()
            opt=torch.optim.AdamW(lm.parameters(),lr=.001,weight_decay=.001)
            for _ in range(5):epoch(lm,ld,pw,opt)
            for k,v in lm.state_dict().items():avg[k].add_(v,alpha=float(w))
        m.load_state_dict(avg);vl=validation(m,fold['val'],pw)
        hist.append(dict(round=rnd+1,val_loss=vl,time_s=time.perf_counter()-roundstart))
        if vl<best:best=vl;beststate=state(m)
        torch.save(dict(current=state(m),best=beststate,history=hist,best_val=best,torch_rng=torch.get_rng_state()),resume)
        log(f'{out.name} seed {sd} FL round {rnd+1}/20 val={vl:.6f} seconds={hist[-1]["time_s"]:.1f}')
    m.load_state_dict(beststate);torch.save(beststate,path)
    info=dict(history=hist,total_updates=20*5*sum(len(ld) for ld in lds),time_s=sum(r['time_s'] for r in hist),selected_round=int(np.argmin([r['val_loss'] for r in hist]))+1,model_payload_bytes=sum(v.numel()*v.element_size() for v in m.state_dict().values()),simulated_total_parameter_bytes=20*2*len(lds)*sum(v.numel()*v.element_size() for v in m.state_dict().values()))
    histpath.write_text(json.dumps(info,indent=2));return m,info

def fixed_batches(split,rng):
    n=len(split['X']);pending=np.array([],dtype=int)
    tensors={k:torch.as_tensor(split[k],dtype=torch.float32) for k in ['X','y','mask','rain','rain_mask']}
    while True:
        while len(pending)<BS:pending=np.concatenate([pending,rng.permutation(n)])
        ii=pending[:BS];pending=pending[BS:]
        yield tuple(tensors[k][ii].to(DEVICE) for k in tensors)

def finetune(base,split,fold,pw,out,sd,method):
    path=out/f's{sd}_{method}.pt';histpath=out/f's{sd}_{method}_history.json'
    if path.exists():
        m=copy.deepcopy(base);m.load_state_dict(torch.load(path,weights_only=True));return m,json.loads(histpath.read_text())
    seed(sd+1000);m=copy.deepcopy(base)
    for layer in m.modules():
        if isinstance(layer,torch.nn.LSTM):layer.flatten_parameters()
    opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.001)
    interval=math.ceil(len(fold['public']['X'])/BS);budget=20*interval;stream=fixed_batches(split,np.random.default_rng(sd+1000));hist=[];start=time.perf_counter()
    for step in range(budget):
        m.train();b=next(stream);opt.zero_grad();v=loss(m,b,pw)
        if not torch.isfinite(v):raise FloatingPointError('non-finite fine-tuning loss')
        v.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
        if (step+1)%interval==0:
            vl=validation(m,fold['val'],pw);hist.append(dict(update=step+1,val_loss=vl));log(f'{out.name} seed {sd} {method} checkpoint {len(hist)}/20 val={vl:.6f}')
    torch.save(state(m),path)
    info=dict(history=hist,total_updates=budget,examples_presented=budget*BS,time_s=time.perf_counter()-start,selection='final weights at identical retained update budget',best_validation_update=hist[int(np.argmin([r['val_loss'] for r in hist]))]['update'])
    histpath.write_text(json.dumps(info,indent=2));return m,info

@torch.no_grad()
def predict(model,split,space):
    model.eval();raw=[]
    for start in range(0,len(split['X']),256):raw.append(model(torch.as_tensor(split['X'][start:start+256]).to(DEVICE)).cpu().numpy())
    raw=np.concatenate(raw);return space.inverse_targets(raw[:,:,:3]),1/(1+np.exp(-np.clip(raw[:,:,3],-30,30)))
def event(true,prob,thr):
    ok=np.isfinite(true)&np.isfinite(prob);o=true[ok]>=1;f=prob[ok]>=thr
    a=int((o&f).sum());b=int((~o&f).sum());c=int((o&~f).sum());d=int((~o&~f).sum());div=lambda x,y:float(x/y) if y else float('nan')
    return dict(n=int(ok.sum()),hits=a,false_alarms=b,misses=c,correct_negatives=d,POD=div(a,a+c),FAR=div(b,a+b),CSI=div(a,a+b+c),HSS=div(2*(a*d-b*c),(a+c)*(c+d)+(a+b)*(b+d)))
def threshold(true,prob):
    best=-np.inf;thr=.5
    for t in np.arange(1,100)/100:
        s=event(true,prob,t)['HSS']
        if np.isfinite(s) and (s>best+1e-12 or (abs(s-best)<=1e-12 and abs(t-.5)<abs(thr-.5))):best=s;thr=float(t)
    return thr
def save_truth(name,split,result):
    np.savez_compressed(result/f'{name}__truth.npz',truth=split['truth'],t0=split['t0'].astype('datetime64[ns]').astype('int64'),sid=split['sid'],names=np.array(split['names']))
def score_save(name,method,sd,split,pred,prob,thr,result):
    np.savez_compressed(result/f'{name}__{method}__s{sd}.npz',pred=pred,prob=prob,thr=thr)
    error=pred.astype(float)-split['truth'].astype(float)
    return dict(MAE=np.nanmean(np.abs(error),axis=(0,1)).tolist(),RMSE=np.sqrt(np.nanmean(error**2,axis=(0,1))).tolist(),bias=np.nanmean(error,axis=(0,1)).tolist(),rain_event=event(split['truth'][:,:,2],prob,thr),threshold=thr)
def physical_inputs(split,space):return space.inverse_targets(split['X'][:,:,:3])
def baselines(fold,tests,result):
    rows={};space=fold['space'];tr=fold['train'];va=fold['val']
    Xtr=tr['X'].reshape(len(tr['X']),-1);Xva=va['X'].reshape(len(va['X']),-1)
    yy=np.concatenate([tr['y'].reshape(len(tr['y']),-1),tr['rain']],1);yv=np.concatenate([va['y'].reshape(len(va['y']),-1),va['rain']],1)
    assert tr['mask'].all() and va['mask'].all(),'Ridge needs explicit complete grid-training labels'
    best=None;vl=np.inf
    for alpha in [.1,1,10,100]:
        r=Ridge(alpha=alpha).fit(Xtr,yy);v=np.mean((r.predict(Xva)-yv)**2)
        if v<vl:best=r;vl=v
    def get(method,split):
        raw=physical_inputs(split,space)
        if method=='Persistence':p=np.repeat(raw[:,-1:, :],7,axis=1);prob=np.repeat(split['wet_input'][:,-1:].astype(np.float32),7,axis=1)
        elif method=='WindowMean':p=np.repeat(raw.mean(1)[:,None,:],7,axis=1);prob=np.repeat(split['wet_input'].mean(1)[:,None],7,axis=1)
        else:
            o=best.predict(split['X'].reshape(len(split['X']),-1));p=space.inverse_targets(o[:,:21].reshape(-1,7,3).astype(np.float32));prob=np.clip(o[:,21:],0,1)
        return p,prob
    for method in ['Persistence','WindowMean','Ridge']:
        vp,vprob=get(method,va);thr=threshold(va['truth'][:,:,2],vprob)
        for name,split in tests.items():
            pp,prob=get(method,split);rows.setdefault(name,{})[method]=score_save(name,method,'det',split,pp,prob,thr,result)
    return rows,float(best.alpha)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fold',choices=['A','B'],required=True);ap.add_argument('--threads',type=int,default=2);args=ap.parse_args()
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    out=HERE/'runs_gpu'/args.fold;out.mkdir(parents=True,exist_ok=True);result=out/'predictions';result.mkdir(exist_ok=True)
    protocol=json.loads((HERE/'protocol.json').read_text());assert protocol['fine_tuning']['selection'].startswith('final')
    fingerprint=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest();lock=out/'protocol.sha256'
    if lock.exists():assert lock.read_text()==fingerprint,'protocol changed after run started'
    else:lock.write_text(fingerprint)
    env=dict(run_started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.version,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),cuda=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0),cudnn=torch.backends.cudnn.version(),threads=args.threads,architecture=SPEC,protocol_sha256=fingerprint,code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'aligned_data.py',ROOT/'Benedict_eksperimen/sumber/v5/models.py']})
    (out/'environment.json').write_text(json.dumps(env,indent=2))
    # Avoid rewriting the shared data exports when another fold is running.
    aligned=HERE/'data_aligned'
    zones={p.stem[len('client_'):]:pd.read_csv(p,index_col='label_date',parse_dates=True) for p in sorted(aligned.glob('client_*.csv'))}
    public={p.stem[len('public_'):]:pd.read_csv(p,index_col='label_date',parse_dates=True) for p in sorted(aligned.glob('public_*.csv'))}
    station=pd.read_csv(aligned/'bmkg_primary.csv',index_col='label_date',parse_dates=True)
    station0=pd.read_csv(aligned/'bmkg_8888_zero.csv',index_col='label_date',parse_dates=True)
    fold=D.make_fold(zones,public,station if args.fold=='B' else None)
    tests={args.fold:fold['test']}
    if args.fold=='A':tests['C']=D.temporal_test(zones,fold['space'])
    else:
        tests['B_grid_paired']=D.matched_grid(zones,fold['test'],fold['space'])
        zero=D.windows([D.features(station0)],fold['space'],['Hang Nadim'])
        assert np.array_equal(zero['t0'],fold['test']['t0']);tests['B_8888_zero']=zero
    for name,s in tests.items():save_truth(name,s,result)
    pw=pos_weight(fold['train']);summarypath=out/'metrics.json'
    summary=json.loads(summarypath.read_text()) if summarypath.exists() else dict(fold=args.fold,baselines={},runs={},meta={})
    summary['meta']=dict(n_train=len(fold['train']['X']),n_val=len(fold['val']['X']),n_public=len(fold['public']['X']),positive_class_weight=pw,n_test={n:len(s['X']) for n,s in tests.items()},valid_targets={n:np.isfinite(s['truth']).sum((0,1)).tolist() for n,s in tests.items()},params=sum(v.numel() for v in create_model(SPEC,5,3).to(DEVICE).parameters()),scaler_min=fold['space'].scaler.data_min_.tolist(),scaler_max=fold['space'].scaler.data_max_.tolist())
    if not summary['baselines']:
        summary['baselines'],summary['ridge_alpha']=baselines(fold,tests,result);summarypath.write_text(json.dumps(summary,indent=2))
    for sd in SEEDS:
        log(f'BEGIN fold {args.fold} seed {sd}')
        cl,clinfo=base_cl(fold,pw,out,sd);fl,flinfo=base_fl(fold,pw,out,sd)
        models={'CL':cl,'FL':fl};logs={'CL':clinfo,'FL':flinfo}
        for name,base,ft in [('FL-publicFT',fl,fold['public']),('FL-clientFT',fl,fold['train']),('CL-publicFT',cl,fold['public']),('CL-clientFT',cl,fold['train'])]:
            models[name],logs[name]=finetune(base,ft,fold,pw,out,sd,name)
        metrics={}
        for method,m in models.items():
            vp,vprob=predict(m,fold['val'],fold['space']);thr=threshold(fold['val']['truth'][:,:,2],vprob)
            for name,split in tests.items():
                pp,prob=predict(m,split,fold['space']);metrics.setdefault(name,{})[method]=score_save(name,method,sd,split,pp,prob,thr,result)
        summary['runs'][str(sd)]={'metrics':metrics,'logs':logs};summarypath.write_text(json.dumps(summary,indent=2))
        log(f'COMPLETE fold {args.fold} seed {sd}: {metrics[args.fold]["FL-publicFT"]["MAE"]}')
    (out/'COMPLETE.txt').write_text('Five seeds and all paired controls completed.\n')
    log(f'ALL COMPLETE fold {args.fold}')
if __name__=='__main__':main()
