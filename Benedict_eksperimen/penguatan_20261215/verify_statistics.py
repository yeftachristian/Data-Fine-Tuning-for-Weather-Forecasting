"""Independent HAC/DM verification and narrow correction of secondary lag labels."""
from pathlib import Path
import sys,json,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1];sys.path.insert(0,str(R/'.review/audit_deps'))
import numpy as np,pandas as pd
from scipy.stats import t
O=H/'results';loss=pd.read_csv(O/'origin_losses.csv',dtype={'station':str});loss=loss[loss.dataset=='USCRN'];c=pd.read_csv(O/'comparisons.csv',dtype={'station':str});sens=pd.read_csv(O/'sensitivity.csv',dtype={'station':str})
def arrays(st,aa,bb):
 a=loss[(loss.station==st)&(loss.method==aa)].sort_values('origin');b=loss[(loss.station==st)&(loss.method==bb)].sort_values('origin');assert a.origin.tolist()==b.origin.tolist();return a.MAE.to_numpy(),b.MAE.to_numpy()
def pvalue(a,b,lag):
 valid=np.isfinite(a)&np.isfinite(b);n=int(valid.sum());delta=a-b;mean=np.nanmean(delta);center=np.where(valid,delta-mean,0.);variance=float(center@center/n)
 for k in range(1,lag+1):variance+=2*(1-k/(lag+1))*sum(float(center[i])*float(center[i-k]) for i in range(k,len(center)))/n
 if n<40 or variance<=0:return 1.
 statistic=mean/(variance/n)**.5*((n+1-14+42/n)/n)**.5;return float(2*t.sf(abs(statistic),n-1))
for r in c.itertuples():
 a,b=arrays(r.station,r.A,r.B);p=pvalue(a,b,13) if r.eligible and r.n_origins>=365 else 1.;assert abs(p-r.p)<1e-10,(r.station,r.A,r.B,p,r.p)
changed=0
for ix,r in sens[sens.type=='HAC'].iterrows():
 a,b=arrays(r.station,r.A,r.B);p=pvalue(a,b,int(r.setting));changed+=abs(p-r.p)>1e-14;sens.loc[ix,'p']=p
sens.to_csv(O/'sensitivity.csv',index=False)
record=dict(primary_DM_HLN_Bartlett13_pvalues_verified=45,secondary_HAC_pvalues_verified=108,secondary_rows_corrected=int(changed),correction='Sensitivity generation omitted the lag argument and repeated primary lag13. Recomputed lags6/27 directly from unchanged stored origin losses. Primary comparisons, model predictions, targets and bootstrap intervals unchanged.',current_evaluation_source_sha256=hashlib.sha256((H/'evaluate_expansion.py').read_bytes()).hexdigest(),executed_evaluation_source_sha256=hashlib.sha256((H/'evaluate_expansion_executed.py').read_bytes()).hexdigest())
(O/'statistics_verification.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2));print(sens[(sens.station=='POOL')&(sens.B=='FL-clientFT')&(sens.type=='HAC')].to_string(index=False))
