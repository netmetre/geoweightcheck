# -*- coding: utf-8 -*-
"""v8 frozen-method transfer study: PM10, SO2, O3.

Original 132 features and LightGBM settings; nested 10x3 geographic CV;
A_base, C_idw, frozen v6 E/F/G, frozen v7 H/I/J, fixed NO2 H specification K.
All meta-gate fitting uses inner-OOF, without outer-test observations.
"""
import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold

import cbs_modelleme_original as original
import risk_gate_v7_frozen as v7

VERSION = 'v8.0-frozen-multipollutant-transfer'
POLLUTANTS = ('PM10', 'SO2', 'O3')
SCHEMES = ('istasyon', 'il')
ARMS = ('A_base', 'C_idw')
MODELS = ('A_base', 'C_idw', 'E_constant', 'F_distance_adaptive',
          'G_nested_selected', 'H_risk_guarded', 'I_distance_guarded',
          'J_guarded_selector', 'K_NO2_frozen_risk')
FIXED_NO2_SPEC = {'kind':'risk', 'alpha':1.0, 'scale_km':80.0, 'power':2.0,
                  'disagreement_penalty':0.5, 'upper_prediction_multiplier':0.5}
# These reproduce v6.1 exactly; do NOT change candidate grid for other pollutants.
SCALES=(5.,10.,20.,40.,80.,160.)
POWERS=(0.5,1.,2.,3.)
MAX_WEIGHTS=(0.25,0.5,0.75,1.)
CONSTANT_WEIGHTS=tuple(np.round(np.linspace(0,1,11),6))


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<21),b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(obj, fp):
    fp=Path(fp); fp.parent.mkdir(parents=True,exist_ok=True)
    temp=fp.with_name(fp.name+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temp,fp)


def atomic_csv(frame,fp):
    fp=Path(fp); temp=fp.with_name(fp.name+'.tmp')
    frame.to_csv(temp,index=False,compression='gzip',float_format='%.12g')
    os.replace(temp,fp)


def read_parquet_any(fp,columns):
    try:
        return pd.read_parquet(fp,columns=columns)
    except ImportError:
        # Restricted test environment fallback, Windows venv_cbs has pyarrow.
        from _parquet_reader_nullable import read_parquet
        return pd.DataFrame(read_parquet(str(fp),cols=columns))


def datetime_fix(x):
    if pd.api.types.is_numeric_dtype(x):
        vmax=float(np.nanmax(np.abs(np.asarray(x,dtype='float64'))))
        unit='us' if 1.e14 < vmax < 1.e17 else 'ns'
        return pd.to_datetime(x,unit=unit)
    return pd.to_datetime(x)


def load_data(panel, pollutant, features):
    if pollutant not in POLLUTANTS: raise ValueError('Unsupported pollutant '+pollutant)
    satellites=original.UYDU
    base=set(features)
    base-={'doy_sin','doy_cos',*[s+'_eksik' for s in satellites]}
    cols=sorted(base|{'istasyon_id','il','tarih',pollutant,'yilin_gunu',*satellites})
    data=read_parquet_any(panel,columns=cols)
    data['tarih']=datetime_fix(data['tarih'])
    data.loc[data['modis_aod550']>=3,'modis_aod550']=np.nan
    for c in data.columns:
        if c.startswith('yapilasma_oran_'):
            data[c]=data[c].clip(upper=1.0)
    data['doy_sin']=np.sin(2*np.pi*data['yilin_gunu']/365.25)
    data['doy_cos']=np.cos(2*np.pi*data['yilin_gunu']/365.25)
    for s in satellites:
        data[s+'_eksik']=data[s].isna().astype('int8')
    data=data.loc[data[pollutant].notna()].copy()
    sufficient=data.groupby('istasyon_id')[pollutant].transform('count')>=original.MIN_GUN
    data=data.loc[sufficient].reset_index(drop=True)
    if not set(features).issubset(data.columns):
        raise RuntimeError('Missing predictors: '+str(set(features)-set(data.columns)))
    if data[pollutant].lt(0).any(): raise RuntimeError('Negative values for log1p target')
    if data.duplicated(['istasyon_id','tarih']).any(): raise RuntimeError('Duplicate station-day rows')
    if data.groupby('istasyon_id')['il'].nunique().max()>1:
        raise RuntimeError('A station is assigned to multiple provinces')
    if data[['lon','lat']].isna().any().any(): raise RuntimeError('Missing coordinates')
    if data['istasyon_id'].nunique()<10 or data['il'].nunique()<10:
        raise RuntimeError('Too few geographic groups for 10-fold CV')
    return data


def model_factory(trees,threads):
    return LGBMRegressor(n_estimators=trees,learning_rate=.05,num_leaves=31,
                         min_child_samples=1000,subsample=.8,subsample_freq=1,
                         colsample_bytree=.5,reg_lambda=10.,
                         random_state=42,n_jobs=threads,verbose=-1)


def inner_splits(data,outer_train_ix,scheme,outerfold,n=3):
    groups=data.iloc[outer_train_ix]['istasyon_id' if scheme=='istasyon' else 'il'].astype(str).to_numpy()
    uniques=np.unique(groups)
    if len(uniques)<n:raise RuntimeError('Insufficient inner geographic groups')
    rng=np.random.RandomState(42000+outerfold+(0 if scheme=='istasyon' else 1000))
    mapping=dict(zip(uniques,rng.permutation(len(uniques))))
    shuf=np.array([mapping[g] for g in groups],dtype='int32')
    for j,(tr_loc,te_loc) in enumerate(GroupKFold(n_splits=n).split(outer_train_ix,groups=shuf)):
        train_ix,val_ix=outer_train_ix[tr_loc],outer_train_ix[te_loc]
        a=set(data.iloc[train_ix].istasyon_id)
        b=set(data.iloc[val_ix].istasyon_id)
        if a&b:raise RuntimeError('Inner station leakage')
        if scheme=='il' and set(data.iloc[train_ix].il)&set(data.iloc[val_ix].il):
            raise RuntimeError('Inner province leakage')
        yield j,train_ix,val_ix


def v6_weights(d,spec):
    d=np.maximum(np.asarray(d,dtype='float64'),0.)
    if spec['kind']=='constant':return np.full(d.shape,spec['weight'],dtype='float64')
    if spec['kind']=='distance':
        return spec['max_weight']/(1+(d/spec['scale_km'])**spec['power'])
    raise ValueError('Invalid v6 gate specification')


def fit_v6(inner):
    """Exact v6.1 station-balanced objective, tie-breaking, candidate settings."""
    y=inner.gozlem.to_numpy(dtype='float64')
    a=inner.A_base.to_numpy(dtype='float64')
    c=inner.C_idw.to_numpy(dtype='float64')
    d=inner.nearest_training_km.to_numpy(dtype='float64')
    wt=v7.station_balance(inner.istasyon_id)
    def loss(spec):return float(np.sum(wt*np.abs(a+v6_weights(d,spec)*(c-a)-y)))
    best_c=None
    for k in CONSTANT_WEIGHTS:
        s={'kind':'constant','weight':float(k)};val=loss(s)
        if best_c is None or val<best_c['inner_balanced_mae']-1e-12:
            best_c={'spec':s,'inner_balanced_mae':val}
    best_f=None
    for scale in SCALES:
        for power in POWERS:
            for weight in MAX_WEIGHTS:
                s={'kind':'distance','max_weight':weight,'scale_km':scale,'power':power}
                val=loss(s)
                if best_f is None or val<best_f['inner_balanced_mae']-1e-12:
                    best_f={'spec':s,'inner_balanced_mae':val}
    g='F_distance_adaptive' if best_f['inner_balanced_mae']<best_c['inner_balanced_mae']-1e-12 else 'E_constant'
    return {'E_constant':best_c,'F_distance_adaptive':best_f,'G_nested_selected':g}


def signature_for(args,pollutant,here):
    inputs={x:sha256(here/x) for x in ['cbs_modelleme_original.py','ozellikler.json',
                                        'risk_gate_v7_frozen.py','transfer_v8.py']}
    inputs['panel']=sha256(args.panel)
    return {'spec':VERSION,'pollutant':pollutant,'schemes':list(SCHEMES),
            'outer_folds':10,'inner_folds':3,'trees':args.trees,'threads':args.threads,
            'random_state':42,'frozen_no2_h':FIXED_NO2_SPEC,
            'v6_grid':{'scales':SCALES,'powers':POWERS,'max_weights':MAX_WEIGHTS,'constants':CONSTANT_WEIGHTS},
            'input_hashes':inputs,'no2_protocol_is_frozen':True,
            'cross_pollutant_transfer':True}


def validated_checkpoint(fp,marker,expected):
    if fp.exists() != marker.exists():
        raise RuntimeError('Incomplete checkpoint pair: '+str(fp))
    if not fp.exists():return False
    info=json.loads(marker.read_text(encoding='utf-8'))
    if any(info.get(k)!=v for k,v in expected.items()):
        raise RuntimeError('Incompatible checkpoint: '+str(marker))
    if info.get('file_sha256')!=sha256(fp):
        raise RuntimeError('Corrupt/modified checkpoint: '+str(fp))
    return True


def train_expert(X,y,train_ix,test_ix,idw,arm,trees,threads):
    if arm=='A_base':inp=X
    elif arm=='C_idw':
        # Original NO2 v5 C arm uses ONLY the IDW predictor, not nearest distance.
        inp=X.assign(komsu_idw=idw)
    else:raise ValueError(arm)
    mdl=model_factory(trees,threads)
    mdl.fit(inp.iloc[train_ix],y[train_ix])
    pred_log=np.clip(mdl.predict(inp.iloc[test_ix]),y[train_ix].min(),y[train_ix].max())
    prediction=np.expm1(pred_log)
    del mdl,inp
    return prediction


def frame_prediction(data,pollutant,ix,d,pred,fold,scheme,kind,inner_fold=None):
    fr=pd.DataFrame({'row_ix':ix,
        'istasyon_id':data.iloc[ix].istasyon_id.to_numpy(dtype='str'),
        'il':data.iloc[ix].il.to_numpy(dtype='str'),
        'tarih':data.iloc[ix].tarih.dt.strftime('%Y-%m-%d').to_numpy(),
        'gozlem':data.iloc[ix][pollutant].to_numpy(dtype='float64'),
        'tahmin':pred, 'nearest_training_km':np.asarray(d)[ix],
        'fold':fold, 'scheme':scheme, 'kind':kind})
    if inner_fold is not None:fr['inner_fold']=inner_fold
    return fr


def align_experts(a,c,expected_ix):
    a=a.sort_values('row_ix').reset_index(drop=True)
    c=c.sort_values('row_ix').reset_index(drop=True)
    if (a.row_ix.duplicated().any() or c.row_ix.duplicated().any()
        or not np.array_equal(a.row_ix.to_numpy(),c.row_ix.to_numpy())
        or not np.array_equal(a.row_ix.to_numpy(),np.sort(expected_ix))):
        raise RuntimeError('Expert row alignment/coverage mismatch')
    for key in ('istasyon_id','il','tarih','fold','scheme','kind'):
        if not np.array_equal(a[key].to_numpy(),c[key].to_numpy()):
            raise RuntimeError('Expert metadata mismatch '+key)
    if 'inner_fold' in a and not np.array_equal(a.inner_fold.to_numpy(),c.inner_fold.to_numpy()):
        raise RuntimeError('Expert inner fold mismatch')
    if not np.array_equal(a.gozlem.to_numpy(dtype='float32'),c.gozlem.to_numpy(dtype='float32')):
        raise RuntimeError('Expert observation mismatch in native float32 precision')
    if not np.allclose(a.nearest_training_km,c.nearest_training_km,rtol=0,atol=1e-8):
        raise RuntimeError('Expert distance mismatch')
    if not np.isfinite(a[['gozlem','tahmin','nearest_training_km']].to_numpy(dtype='float64')).all():
        raise RuntimeError('Nonfinite first expert results')
    if not np.isfinite(c[['gozlem','tahmin','nearest_training_km']].to_numpy(dtype='float64')).all():
        raise RuntimeError('Nonfinite second expert results')
    result=a.drop(columns='tahmin').copy()
    result['A_base']=a.tahmin.to_numpy(dtype='float64')
    result['C_idw']=c.tahmin.to_numpy(dtype='float64')
    return result


def read_expert(fr_path):
    return pd.read_csv(fr_path,compression='gzip',dtype={'istasyon_id':str,'il':str},low_memory=False)


def run_fold(args,pollutant,scheme,fold,work,data,X,y,kom,kat,run_sig):
    mark_sig=sha256(work/'run_signature_v8.json')
    output=work/f'{scheme}_outer{fold}_v8_predictions.csv.gz'
    marker=work/f'{scheme}_outer{fold}_v8_gate.json'
    base_meta={'spec':VERSION,'pollutant':pollutant,'scheme':scheme,
               'outer_fold':fold,'signature_sha256':mark_sig}
    if validated_checkpoint(output,marker,base_meta):
        print(f'SKIP COMPLETE {pollutant} {scheme} outer {fold}',flush=True)
        return
    test_ix=np.flatnonzero(kat==fold)
    train_ix=np.flatnonzero(kat!=fold)
    if len(test_ix)==0 or len(train_ix)==0:
        raise RuntimeError('Empty outer train/test group')
    train_stations=set(data.iloc[train_ix].istasyon_id)
    test_stations=set(data.iloc[test_ix].istasyon_id)
    if train_stations&test_stations:raise RuntimeError('Outer station leakage')
    if scheme=='il' and set(data.iloc[train_ix].il)&set(data.iloc[test_ix].il):
        raise RuntimeError('Outer province leakage')
    print(f'RUN {pollutant} {scheme} outer {fold}: train={len(train_ix):,}, test={len(test_ix):,}',flush=True)
    # Fit gate only on strictly geographic inner OOF from the outer train partition.
    splits=list(inner_splits(data,train_ix,scheme,fold,3))
    for j,tr_ix,vl_ix in splits:
        name=f'{scheme}_outer{fold}_inner{j}'
        fps=[(arm,work/f'{name}_{arm}.csv.gz',work/f'{name}_{arm}.json') for arm in ARMS]
        todo=[(arm,fp,marker_i) for arm,fp,marker_i in fps if not validated_checkpoint(
            fp,marker_i,{'spec':VERSION,'pollutant':pollutant,'scheme':scheme,'outer_fold':fold,
                         'inner_fold':j,'arm':arm,'n':len(vl_ix),'signature_sha256':mark_sig})]
        if not todo:
            print(f'  SKIP inner {j}, both validated',flush=True)
            continue
        src=set(data.iloc[tr_ix].istasyon_id)
        mask=np.array([s in src for s in kom.ist],dtype=bool)
        IDW,nearest=kom.idw(mask)
        idw,dist=kom.satira(data,IDW,nearest)
        if not np.isfinite(dist[vl_ix]).all():raise RuntimeError('Invalid inner nearest distance')
        for arm,fp,mp in todo:
            t=time.monotonic()
            pred=train_expert(X,y,tr_ix,vl_ix,idw,arm,args.trees,args.threads)
            fr=frame_prediction(data,pollutant,vl_ix,dist,pred,fold,scheme,'inner',j)
            atomic_csv(fr,fp)
            mi={'spec':VERSION,'pollutant':pollutant,'scheme':scheme,'outer_fold':fold,
                'inner_fold':j,'arm':arm,'n':len(vl_ix),'signature_sha256':mark_sig,
                'elapsed_seconds':round(time.monotonic()-t,2)}
            mi['file_sha256']=sha256(fp)
            atomic_json(mi,mp)
            print(f'  INNER {j} {arm}: n={len(vl_ix):,}, seconds={mi["elapsed_seconds"]}',flush=True)
        del IDW,idw,dist
        gc.collect()
    pieces={}
    for arm in ARMS:
        frs=[read_expert(work/f'{scheme}_outer{fold}_inner{j}_{arm}.csv.gz') for j in range(3)]
        pieces[arm]=pd.concat(frs,ignore_index=True)
    inner=align_experts(pieces['A_base'],pieces['C_idw'],train_ix)
    if inner.groupby('istasyon_id')['inner_fold'].nunique().max()>1:
        raise RuntimeError('Inner station leakage found in OOF')
    if scheme=='il' and inner.groupby('il')['inner_fold'].nunique().max()>1:
        raise RuntimeError('Inner province leakage found in OOF')
    g6=fit_v6(inner)
    g7=v7.fit_gates(inner)
    print(f'  INNER gates: H={g7["selected"]["H_risk_guarded"]["spec"]["kind"]}, '
          f'I={g7["selected"]["I_distance_guarded"]["spec"]["kind"]}, '
          f'J={g7["selected"]["J_guarded_selector"]["spec"]["kind"]}',flush=True)
    del pieces,inner
    gc.collect()
    # OUTER expert models: fit only after the gate weights are selected.
    fps=[(arm,work/f'{scheme}_outer{fold}_expert_{arm}.csv.gz',
                 work/f'{scheme}_outer{fold}_expert_{arm}.json') for arm in ARMS]
    todo=[(arm,fp,mp) for arm,fp,mp in fps if not validated_checkpoint(fp,mp,
          {'spec':VERSION,'pollutant':pollutant,'scheme':scheme,'outer_fold':fold,
           'arm':arm,'n':len(test_ix),'signature_sha256':mark_sig})]
    if todo:
        src=set(data.iloc[train_ix].istasyon_id)
        mask=np.array([s in src for s in kom.ist],dtype=bool)
        IDW,nearest=kom.idw(mask)
        idw,dist=kom.satira(data,IDW,nearest)
        if not np.isfinite(dist[test_ix]).all():raise RuntimeError('Invalid outer nearest distance')
        for arm,fp,mp in todo:
            t=time.monotonic()
            pred=train_expert(X,y,train_ix,test_ix,idw,arm,args.trees,args.threads)
            fr=frame_prediction(data,pollutant,test_ix,dist,pred,fold,scheme,'outer')
            atomic_csv(fr,fp)
            mi={'spec':VERSION,'pollutant':pollutant,'scheme':scheme,'outer_fold':fold,
                'arm':arm,'n':len(test_ix),'signature_sha256':mark_sig,
                'elapsed_seconds':round(time.monotonic()-t,2)}
            mi['file_sha256']=sha256(fp)
            atomic_json(mi,mp)
            print(f'  OUTER {arm}: n={len(test_ix):,}, seconds={mi["elapsed_seconds"]}',flush=True)
        del IDW,idw,dist
    oa=read_expert(fps[0][1]);oc=read_expert(fps[1][1])
    outer=align_experts(oa,oc,test_ix)
    a=outer.A_base.to_numpy(dtype='float64')
    c=outer.C_idw.to_numpy(dtype='float64')
    d=outer.nearest_training_km.to_numpy(dtype='float64')
    for arm in ('E_constant','F_distance_adaptive'):
        wg=v6_weights(d,g6[arm]['spec'])
        outer[arm]=a+wg*(c-a)
    outer['G_nested_selected']=outer[g6['G_nested_selected']].to_numpy()
    cal=g7['calibration']
    for arm,selected in g7['selected'].items():
        wg=v7.w_for(d,a,c,selected['spec'],cal['q75_inner_disagreement'],
                    cal['q80_inner_base_prediction'])
        outer[arm]=a+wg*(c-a)
    wk=v7.w_for(d,a,c,FIXED_NO2_SPEC,cal['q75_inner_disagreement'],
                cal['q80_inner_base_prediction'])
    outer['K_NO2_frozen_risk']=a+wk*(c-a)
    outer['q90_training']=cal['q90_training_observed']
    outer['pollutant']=pollutant
    outer=outer[['pollutant','scheme','fold','istasyon_id','il','tarih','gozlem',
                 'nearest_training_km',*MODELS,'q90_training']]
    if not np.isfinite(outer[['gozlem','nearest_training_km',*MODELS,'q90_training']].to_numpy(dtype='float64')).all():
        raise RuntimeError('Outer contains nonfinite values')
    metrics={k:v7.metrics(outer.gozlem.to_numpy(),outer[k].to_numpy()) for k in MODELS}
    metadata={**base_meta,'n_test':len(outer),'n_inner':len(train_ix),
              'v6_gate':g6,'v7_gate':g7,'no2_frozen_h':FIXED_NO2_SPEC,
              'outer_metrics':metrics}
    # Save prediction first, then marker. An interrupted write must be diagnosed.
    atomic_csv(outer,output)
    metadata['file_sha256']=sha256(output)
    atomic_json(metadata,marker)
    print(f'COMPLETE {pollutant} {scheme} outer {fold}: A_R2={metrics["A_base"]["R2"]:.4f}, '
          f'H_R2={metrics["H_risk_guarded"]["R2"]:.4f}, '
          f'K_R2={metrics["K_NO2_frozen_risk"]["R2"]:.4f}',flush=True)


def run_pollutant(args,pollutant):
    here=Path(__file__).resolve().parent
    work=args.out/pollutant
    work.mkdir(parents=True,exist_ok=True)
    sig=signature_for(args,pollutant,here)
    sp=work/'run_signature_v8.json'
    if sp.is_file():
        if json.loads(sp.read_text(encoding='utf-8'))!=json.loads(json.dumps(sig)):
            raise RuntimeError('Run signature mismatch in '+str(work)+'; use new directory')
    else:atomic_json(sig,sp)
    features=json.loads((here/'ozellikler.json').read_text(encoding='utf-8'))
    if len(features)!=132 or len(set(features))!=132:
        raise RuntimeError('Frozen original 132 predictors were not found')
    if any(f in original.KIRLETICILER for f in features):
        raise RuntimeError('Target pollutant present among predictors')
    print(f'LOAD {pollutant} panel...',flush=True)
    raw=load_data(args.panel,pollutant,features)
    print(f'{pollutant}: {len(raw):,} station-days, '
          f'{raw.istasyon_id.nunique()} stations, {raw.il.nunique()} provinces',flush=True)
    X=raw[features].astype('float32')
    y=np.log1p(raw[pollutant].to_numpy(dtype='float64'))
    kom=original.Komsuluk(raw,pollutant)
    data=raw[['istasyon_id','il','tarih',pollutant]].copy()
    del raw
    gc.collect()
    for scheme in SCHEMES:
        kat=original.katlar(data,scheme,10)
        if set(np.unique(kat))!=set(range(10)):
            raise RuntimeError('Missing outer fold assignments')
        for fold in range(10):
            run_fold(args,pollutant,scheme,fold,work,data,X,y,kom,kat,
                     sp)
    print(f'POLLUTANT COMPLETE: {pollutant}',flush=True)


def main():
    ap=argparse.ArgumentParser(description='v8 frozen multipollutant spatial transfer experiment')
    ap.add_argument('--panel',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--pollutants',default='PM10,SO2,O3')
    ap.add_argument('--trees',type=int,default=1000)
    ap.add_argument('--threads',type=int,default=6)
    args=ap.parse_args()
    if not 1<=args.threads<=128 or not 1<=args.trees<=10000:
        raise ValueError('Invalid number of threads/trees')
    selected=[x.strip() for x in args.pollutants.split(',')]
    if not selected or len(set(selected))!=len(selected) or any(x not in POLLUTANTS for x in selected):
        raise ValueError('Allowed pollutants: PM10,SO2,O3')
    for p in selected:run_pollutant(args,p)
    print('REQUESTED POLLUTANTS COMPLETED:',','.join(selected),flush=True)

if __name__=='__main__':main()
