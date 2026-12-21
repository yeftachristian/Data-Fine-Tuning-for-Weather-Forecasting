"""Build aligned daily data and causal supervised windows from the archived snapshot."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'Benedict_eksperimen/sumber/v5'
VARS=['temperature','humidity','precipitation']
FEATURES=VARS+['doy_sin','doy_cos']
H=7;L=30

def read_hourly(path):
    df=pd.read_csv(path,index_col='datetime',parse_dates=True)
    assert df.index.is_unique
    # The cached downloader requested UTC+8; timestamps in these CSVs are naive.
    df.index=df.index.tz_localize('Asia/Singapore').tz_convert('Asia/Jakarta').tz_localize(None)
    return df

def aggregate(df):
    """Label D: weighted T/RH on D; rain from D07 to (D+1)07."""
    assert df.index.is_monotonic_increasing and df.index.is_unique
    days=pd.date_range(df.index.min().normalize(),df.index.max().normalize())
    out=pd.DataFrame(index=days)
    for raw,v in [('temperature_2m','temperature'),('relative_humidity_2m','humidity')]:
        parts=[df[raw].reindex(days+pd.Timedelta(hours=h)).to_numpy() for h in [7,13,18]]
        out[v]=(2*parts[0]+parts[1]+parts[2])/4
    # A value stamped h is the sum for (h-1,h]. Thus endpoints 08..next07
    # belong to label D. Exactly 24 valid hourly terms are required.
    labels=(df.index-pd.Timedelta(hours=8)).normalize()
    rr=df['precipitation'].groupby(labels).agg(['sum','count'])
    rr.loc[rr['count']!=24,'sum']=np.nan
    out['precipitation']=rr['sum'].reindex(days)
    return out

def load_bmkg(trace_zero=False):
    allrows=[];legends=[]
    for p in sorted((SOURCE/'data/raw/bmkg').glob('*.xlsx')):
        raw=pd.read_excel(p,header=None)
        h=next(i for i in range(30) if str(raw.iloc[i,0]).strip().upper()=='TANGGAL')
        b=raw.iloc[h+1:].copy();b.columns=[str(c).strip().upper() for c in raw.iloc[h]]
        dates=pd.to_datetime(b['TANGGAL'].astype(str).str.strip(),format='%d-%m-%Y',errors='coerce')
        d=pd.DataFrame(index=dates)
        for src,v in [('TAVG','temperature'),('RH_AVG','humidity'),('RR','precipitation')]:
            s=pd.to_numeric(b[src],errors='coerce')
            if v=='precipitation' and trace_zero:s=s.replace({8888:0.0})
            d[v]=s.replace({8888:np.nan,9999:np.nan,-9999:np.nan}).to_numpy()
        allrows.append(d.loc[d.index.notna()])
    d=pd.concat(allrows).sort_index();assert d.index.is_unique
    d=d.reindex(pd.date_range('2024-06-16','2026-06-15'))
    d['precipitation']=d['precipitation'].shift(-1)
    return d.loc[:'2026-06-14']

def qc(df):
    d=df.copy()
    for v,lo,hi in [('temperature',15,40),('humidity',0,100),('precipitation',0,np.inf)]:
        d.loc[(d[v]<lo)|(d[v]>hi),v]=np.nan
    return d

def prepare():
    output=HERE/'data_aligned';output.mkdir(exist_ok=True)
    table=pd.read_csv(ROOT/'Benedict_eksperimen/audit/zone_mapping.csv')
    reps=table.sort_values(['zone','series']).groupby('zone')['series'].first().to_dict()
    zones={};public={};coverage=[]
    for zone,rep in reps.items():
        old=read_hourly(SOURCE/f'data/raw/open_meteo/{rep}.csv')
        new=read_hourly(SOURCE/f'data/raw/open_meteo_fresh/{zone}.csv')
        ov=old.index.intersection(new.index)
        # Keep the original record in the overlap; report differences explicitly.
        diff=(old.loc[ov,['temperature_2m','relative_humidity_2m','precipitation']]-new.loc[ov,['temperature_2m','relative_humidity_2m','precipitation']]).abs().max().max()
        assert float(diff)==0.0,(zone,diff)
        hourly=pd.concat([old,new.loc[~new.index.isin(old.index)]]).sort_index()
        d=qc(aggregate(hourly)).loc['2020-01-01':'2026-09-30']
        assert d.index.equals(pd.date_range('2020-01-01','2026-09-30'))
        zones[zone]=d;d.to_csv(output/f'client_{zone}.csv',index_label='label_date')
        coverage.append(dict(role='client',name=zone,rows=len(d),overlap_hours=len(ov),max_overlap_difference=float(diff),rain_above_300=int((d.precipitation>300).sum()),**{v+'_missing':int(d[v].isna().sum()) for v in VARS}))
    for p in sorted((SOURCE/'data/public_regional').glob('*.csv')):
        d=qc(aggregate(read_hourly(p))).loc['2020-01-01':'2025-12-30']
        public[p.stem]=d;d.to_csv(output/f'public_{p.stem}.csv',index_label='label_date')
        coverage.append(dict(role='public',name=p.stem,rows=len(d),rain_above_300=int((d.precipitation>300).sum()),**{v+'_missing':int(d[v].isna().sum()) for v in VARS}))
    station=qc(load_bmkg(False));station0=qc(load_bmkg(True))
    station.to_csv(output/'bmkg_primary.csv',index_label='label_date');station0.to_csv(output/'bmkg_8888_zero.csv',index_label='label_date')
    for name,d in [('BMKG_missing',station),('BMKG_zero',station0)]:
        coverage.append(dict(role='station',name=name,rows=len(d),rain_above_300=int((d.precipitation>300).sum()),**{v+'_missing':int(d[v].isna().sum()) for v in VARS}))
    pd.DataFrame(coverage).to_csv(HERE/'data_quality_aligned.csv',index=False)
    return zones,public,station,station0

def features(d):
    obs=d[VARS].to_numpy(np.float32)
    inp=d[VARS].ffill().to_numpy(np.float32) # no backfill, no target imputation
    angle=2*np.pi*(d.index.dayofyear.to_numpy()-1)/365.25
    season=np.column_stack([np.sin(angle),np.cos(angle)]).astype(np.float32)
    return dict(obs=obs,inp=np.column_stack([inp,season]),dates=d.index)

def transformed(a):
    a=a.copy();a[...,2]=np.log1p(a[...,2]);return a

class Space:
    def __init__(self,segments):
        rows=np.concatenate([transformed(s['inp']) for s in segments])
        self.scaler=MinMaxScaler().fit(rows[np.isfinite(rows).all(1)])
    def transform(self,a):return self.scaler.transform(transformed(a)).astype(np.float32)
    def inverse_targets(self,a):
        shape=a.shape;buf=np.zeros((np.prod(shape[:-1]),5),np.float32);buf[:,:3]=a.reshape(-1,3)
        raw=self.scaler.inverse_transform(buf)[:,:3]
        raw[:,2]=np.maximum(0,np.expm1(np.minimum(raw[:,2],10)))
        return raw.reshape(shape)

def slice_s(s,start=None,end=None):
    mask=np.ones(len(s['dates']),bool)
    if start is not None:mask&=s['dates']>=pd.Timestamp(start)
    if end is not None:mask&=s['dates']<pd.Timestamp(end)
    return {k:v[mask] for k,v in s.items()}

def windows(segs,space,names):
    arrays={k:[] for k in ['X','y','mask','rain','rain_mask','truth','t0','sid','wet_input']}
    skipped=0
    for sid,s in enumerate(segs):
        inp=space.transform(s['inp']);obs=s['obs'];yd=space.transform(np.column_stack([obs,s['inp'][:,3:]]))[:,:3]
        for i in range(max(0,len(inp)-L-H+1)):
            xx=inp[i:i+L]
            if not np.isfinite(xx).all():skipped+=1;continue
            truth=obs[i+L:i+L+H];mask=np.isfinite(truth);yy=yd[i+L:i+L+H]
            arrays['X'].append(xx);arrays['y'].append(np.nan_to_num(yy));arrays['mask'].append(mask)
            arrays['wet_input'].append(s['inp'][i:i+L,2]>=1)
            arrays['rain'].append(np.nan_to_num(truth[:,2]>=1).astype(np.float32));arrays['rain_mask'].append(mask[:,2])
            arrays['truth'].append(truth);arrays['t0'].append(s['dates'][i+L].to_datetime64());arrays['sid'].append(sid)
            # All inputs labelled at most D-1; their rain interval ends at D07.
            assert s['dates'][i+L-1]+pd.Timedelta(days=1,hours=7)<=s['dates'][i+L]+pd.Timedelta(hours=7)
    out={k:np.asarray(v) for k,v in arrays.items()};out['names']=list(names);out['skipped_incomplete_inputs']=skipped
    return out

def make_fold(zones,public,station=None):
    t1,t2=('2023-12-16','2024-06-16') if station is not None else ('2024-03-14','2025-02-06')
    zs={n:features(d.loc[:'2025-12-31']) for n,d in zones.items()}
    tr=[slice_s(s,end=t1) for s in zs.values()];va=[slice_s(s,t1,t2) for s in zs.values()]
    space=Space(tr);names=list(zs)
    train=windows(tr,space,names);val=windows(va,space,names)
    if station is None:te=[slice_s(s,t2,'2026-01-01') for s in zs.values()];tn=names
    else:te=[slice_s(features(station),t2)];tn=['Hang Nadim']
    test=windows(te,space,tn)
    pt=windows([slice_s(features(d),end=t1) for d in public.values()],space,list(public))
    clients=[windows([s],space,[name]) for s,name in zip(tr,names)]
    fold=dict(space=space,train=train,val=val,test=test,public=pt,clients=clients,cutoffs=(t1,t2))
    return fold

def temporal_test(zones,space,start='2026-01-01',end='2026-10-01'):
    segs=[slice_s(features(d),pd.Timestamp(start)-pd.Timedelta(days=30),end) for d in zones.values()]
    out=windows(segs,space,list(zones));assert out['t0'].min()>=np.datetime64(start)
    return out

def matched_grid(zones,station_test,space):
    grid=windows([features(zones['nongsa'])],space,['nongsa'])
    lookup={t:i for i,t in enumerate(grid['t0'].astype('datetime64[ns]').astype('int64'))}
    inds=[lookup[t] for t in station_test['t0'].astype('datetime64[ns]').astype('int64')]
    out={k:(v[inds] if isinstance(v,np.ndarray) else v) for k,v in grid.items()}
    assert np.array_equal(out['t0'],station_test['t0'])
    return out

if __name__=='__main__':
    z,p,b,b0=prepare();a=make_fold(z,p);g=make_fold(z,p,b);c=temporal_test(z,a['space']);paired=matched_grid(z,g['test'],g['space'])
    facts={}
    for name,d in [('A',a['test']),('B',g['test']),('C',c),('B_paired_grid',paired)]:
        facts[name]=dict(windows=len(d['X']),first=str(d['t0'].min()),last=str(d['t0'].max()),valid_targets=np.isfinite(d['truth']).sum((0,1)).tolist(),skipped=d['skipped_incomplete_inputs'])
    (HERE/'aligned_counts.json').write_text(json.dumps(facts,indent=2),encoding='utf8');print(json.dumps(facts,indent=2))
