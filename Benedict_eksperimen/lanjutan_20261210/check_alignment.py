from pathlib import Path
import sys,json
H=Path(__file__).resolve().parent;R=H.parents[1]
sys.path.insert(0,str(R/'.review/audit_deps'))
import numpy as np,pandas as pd
from scipy.stats import wasserstein_distance,spearmanr
import aligned_data as D
idx=pd.date_range('2024-01-01',periods=72,freq='h')
test=pd.DataFrame({'temperature_2m':np.arange(72.),'relative_humidity_2m':np.arange(72.),'precipitation':np.arange(72.)},index=idx)
agg=D.aggregate(test)
# Independent boundary expectations: local day1 rainfall endpoints08..next07.
assert agg.iloc[0].precipitation==sum(range(8,32))
assert agg.iloc[0].temperature==(2*7+13+18)/4
assert agg.iloc[0].humidity==(2*7+13+18)/4
assert np.isnan(agg.iloc[-1].precipitation)
lost=test.drop(pd.Timestamp('2024-01-01 08:00'));assert np.isnan(D.aggregate(lost).iloc[0].precipitation)
z={p.stem[7:]:pd.read_csv(p,index_col='label_date',parse_dates=True) for p in (H/'data_aligned').glob('client_*.csv')}
p={p.stem[7:]:pd.read_csv(p,index_col='label_date',parse_dates=True) for p in (H/'data_aligned').glob('public_*.csv')}
b=pd.read_csv(H/'data_aligned/bmkg_primary.csv',index_col='label_date',parse_dates=True)
rows=[];folds={}
for name,station in [('A',None),('B',b)]:
 f=D.make_fold(z,p,station);space=f['space'];t1,t2=f['cutoffs']
 assert f['train']['t0'].max()+np.timedelta64(6,'D')<np.datetime64(t1)
 assert f['val']['t0'].min()>=np.datetime64(t1)+np.timedelta64(30,'D')
 assert f['val']['t0'].max()+np.timedelta64(6,'D')<np.datetime64(t2)
 assert f['public']['t0'].max()+np.timedelta64(6,'D')<np.datetime64(t1)
 # Alter later observations and prove training-fitted scale is unchanged.
 zz={n:d.copy() for n,d in z.items()}
 for d in zz.values():d.loc[d.index>=t1,D.VARS]=999
 train_segs=[D.slice_s(D.features(d.loc[:'2025-12-31']),end=t1) for d in zz.values()]
 other=D.Space(train_segs);assert np.array_equal(space.scaler.data_min_,other.scaler.data_min_) and np.array_equal(space.scaler.data_max_,other.scaler.data_max_)
 for j,v in enumerate(D.VARS):
  for n,d in z.items():
   a=d.loc[d.index<t1,v].dropna();rest=pd.concat([e.loc[e.index<t1,v] for k,e in z.items() if k!=n]).dropna()
   rows.append(dict(fold=name,zone=n,target=v,W1=wasserstein_distance(a,rest)))
 folds[name]=dict(n_train=len(f['train']['X']),n_val=len(f['val']['X']),n_public=len(f['public']['X']),n_test=len(f['test']['X']),first_origin=str(f['test']['t0'].min()),last_origin=str(f['test']['t0'].max()),updates_per_FT=20*int(np.ceil(len(f['public']['X'])/64)))
rain=b.precipitation;grid=z['nongsa'].precipitation;ok=rain.notna()&grid.reindex(rain.index).notna()
facts=dict(checks=['24-hour rainfall endpoints correct','incomplete rain day remains missing','T and RH weighted local times verified','train/validation/public windows respect cutoffs','test labels never used to fit scaler'],folds=folds,station_grid_rain_spearman=float(spearmanr(rain[ok],grid.reindex(rain.index)[ok]).statistic),station_primary_rain_missing=int(b.precipitation.isna().sum()))
pd.DataFrame(rows).to_csv(H/'aligned_heterogeneity.csv',index=False)
(H/'alignment_checks.json').write_text(json.dumps(facts,indent=2));print(json.dumps(facts,indent=2))
