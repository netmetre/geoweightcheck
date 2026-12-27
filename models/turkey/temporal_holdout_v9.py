# -*- coding: utf-8 -*-
"""v9 frozen risk-gate OUT-OF-TIME + OUT-OF-GEOGRAPHY validation.

Only measurements from SOURCE (historical-training) stations can contribute to
same-day IDW. Test-station / test-province pollutant measurements never enter
training, inner validation, calibration or IDW source columns.
This is conditional same-day spatial mapping, NOT future-ahead forecasting.
"""
import argparse
import gc
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd

import cbs_modelleme_original as original
import risk_gate_v7_frozen as v7
import transfer_v8_frozen as v8

VERSION='v9.0-frozen-prospective-geotemporal'
POLLUTANTS=('NO2','PM10','SO2','O3')
SCHEMES=('istasyon','il')
ARMS=('A_base','C_idw')
MODELS=v8.MODELS
HISTORY_END='2026-07-26'
HOLDOUT_START='2026-08-01'
HOLDOUT_END='2026-10-31'
GROUP_FOLDS=4
GROUP_TEST_FOLD=0
INNER_FOLDS=3
MIN_HOLDOUT_DAYS=75
MIN_HOLDOUT_LAST='2026-10-20'


def _ensure(cond,msg):
    if not cond: raise RuntimeError(msg)


def sha(path): return v8.sha256(path)


def raw_future(fp,pollutant,features):
    sat=original.UYDU
    base=set(features)-{'doy_sin','doy_cos',*[s+'_eksik' for s in sat]}
    cols=sorted(base|{'istasyon_id','il','tarih',pollutant,'yilin_gunu',*sat})
    raw=v8.read_parquet_any(fp,cols)
    raw['tarih']=v8.datetime_fix(raw['tarih'])
    raw.loc[raw.modis_aod550>=3,'modis_aod550']=np.nan
    for c in raw:
        if c.startswith('yapilasma_oran_'): raw[c]=raw[c].clip(upper=1.)
    raw['doy_sin']=np.sin(2*np.pi*raw.yilin_gunu/365.25)
    raw['doy_cos']=np.cos(2*np.pi*raw.yilin_gunu/365.25)
    for s in sat: raw[s+'_eksik']=raw[s].isna().astype('int8')
    _ensure(raw['tarih'].notna().all(),'Future panel contains invalid dates')
    _ensure(raw['tarih'].ge(HOLDOUT_START).all() and raw['tarih'].le(HOLDOUT_END).all(),
            'Future panel must be 2026-08-01 through 2026-10-31 ONLY. Do not mix history.')
    raw=raw.loc[raw[pollutant].notna()].copy()
    _ensure(len(raw)>0,'Future panel has no usable '+pollutant+' readings')
    _ensure(not raw[pollutant].lt(0).any(),'Invalid negative readings')
    _ensure(not raw.duplicated(['istasyon_id','tarih']).any(),'Duplicated future station/date')
    _ensure(set(features).issubset(raw.columns),'Frozen 132 predictors missing')
    _ensure(raw[['lon','lat']].notna().all().all(),'Missing future coordinates')
    return raw.reset_index(drop=True)



def load_historical_v9(panel, pollutant, features):
    """Read frozen historical observations without modifying the frozen v8 module.

    v8.load_data intentionally covers PM10/SO2/O3 only. NO2 historically used
    the same 132-predictor preprocessing and >= MIN_GUN station eligibility,
    but v8 rejects the pollutant name before reading its values.
    Keep the v8 path unchanged for its three original pollutants and apply
    an equivalent preprocessing path only to NO2.
    """
    if pollutant != 'NO2':
        return v8.load_data(panel, pollutant, features)
    sat = original.UYDU
    base = set(features) - {'doy_sin', 'doy_cos', *(x + '_eksik' for x in sat)}
    columns = sorted(base | {'istasyon_id', 'il', 'tarih', 'NO2', 'yilin_gunu', *sat})
    data = v8.read_parquet_any(panel, columns=columns)
    data['tarih'] = v8.datetime_fix(data['tarih'])
    data.loc[data['modis_aod550'] >= 3, 'modis_aod550'] = np.nan
    for column in data.columns:
        if column.startswith('yapilasma_oran_'):
            data[column] = data[column].clip(upper=1.0)
    data['doy_sin'] = np.sin(2 * np.pi * data.yilin_gunu / 365.25)
    data['doy_cos'] = np.cos(2 * np.pi * data.yilin_gunu / 365.25)
    for column in sat:
        data[column + '_eksik'] = data[column].isna().astype('int8')
    data = data.loc[data['NO2'].notna()].copy()
    enough = data.groupby('istasyon_id')['NO2'].transform('count') >= original.MIN_GUN
    data = data.loc[enough].reset_index(drop=True)
    if not set(features).issubset(data.columns):
        raise RuntimeError('Missing predictors: ' + str(set(features)-set(data.columns)))
    if data['NO2'].lt(0).any():
        raise RuntimeError('Negative values for log1p target: NO2')
    if data.duplicated(['istasyon_id', 'tarih']).any():
        raise RuntimeError('Duplicate station-day rows')
    if data.groupby('istasyon_id')['il'].nunique().max() > 1:
        raise RuntimeError('A station is assigned to multiple provinces')
    if data[['lon', 'lat']].isna().any().any():
        raise RuntimeError('Missing coordinates')
    if data['istasyon_id'].nunique() < 10 or data['il'].nunique() < 10:
        raise RuntimeError('Too few geographic groups for 10-fold CV')
    return data

def prepare_data(history, future, pollutant, features, strict=True):
    h=load_historical_v9(history,pollutant,features)
    _ensure(h.tarih.le(HISTORY_END).all(),
            'Historical panel includes dates after 2026-07-26; historical snapshot must stay frozen')
    _ensure(h.tarih.min().strftime('%Y-%m-%d')<='2019-02-01','Historical time span unexpectedly short')
    f=raw_future(future,pollutant,features)
    days=f.tarih.dt.normalize().nunique()
    if strict:
        _ensure(days>=MIN_HOLDOUT_DAYS,f'Future {pollutant} covers only {days} days; need >=75')
        _ensure(f.tarih.max()>=pd.Timestamp(MIN_HOLDOUT_LAST),
                f'Future {pollutant} ends before {MIN_HOLDOUT_LAST}')
    both=pd.concat([h,f],ignore_index=True)
    _ensure(not both.duplicated(['istasyon_id','tarih']).any(),'History and future overlap')
    _ensure((both.groupby('istasyon_id')['il'].nunique()<=1).all(),'Station province changed across periods')
    coords=both.groupby('istasyon_id')[['lon','lat']].agg(['min','max'])
    delta=np.maximum(coords['lon']['max']-coords['lon']['min'],
                     coords['lat']['max']-coords['lat']['min'])
    _ensure((delta<=.02).all(),'Station coordinates changed by >.02 degrees')
    _ensure(len(features)==132 and not (set(features)&set(POLLUTANTS)),
            'Frozen features invalid / target contamination')
    return both,len(h),days


def build_split(data,n_history,scheme):
    hist=data.iloc[:n_history]
    fold=original.katlar(hist,scheme,GROUP_FOLDS)
    key='istasyon_id' if scheme=='istasyon' else 'il'
    held=set(hist.loc[fold==GROUP_TEST_FOLD,key].astype(str))
    anchors=set(hist.loc[fold!=GROUP_TEST_FOLD,'istasyon_id'].astype(str))
    _ensure(len(anchors)>=10,'Too few anchor stations')
    train=np.flatnonzero(fold!=GROUP_TEST_FOLD)
    # By construction, all test indices are future ONLY and from held-out groups.
    future=data.iloc[n_history:]
    test_selector=future[key].astype(str).isin(held)
    # New stations not present historically are eligible only in station+time test.
    if scheme=='istasyon':test_selector|=~future.istasyon_id.astype(str).isin(set(hist.istasyon_id.astype(str)))
    test=np.flatnonzero(test_selector.to_numpy())+n_history
    _ensure(len(test)>0,'No future test observations in '+scheme+' heldout groups')
    _ensure(not set(data.iloc[test].istasyon_id.astype(str))&anchors,
            'Holdout stations are part of the IDW anchor network (LEAK)')
    if scheme=='il':
        _ensure(not set(data.iloc[train].il.astype(str))&set(data.iloc[test].il.astype(str)),
                'Province overlap between train and test (LEAK)')
    _ensure(data.iloc[train].tarih.max()<=pd.Timestamp(HISTORY_END),'Training includes future dates (LEAK)')
    _ensure(data.iloc[test].tarih.min()>=pd.Timestamp(HOLDOUT_START),'Test includes historical dates (LEAK)')
    _ensure(data.iloc[test].istasyon_id.nunique()>=5,'Fewer than five evaluation stations')
    return train,test,anchors,held


def check_observation_coverage(data,n_history,anchors,test,pollutant,strict=True):
    future=data.iloc[n_history:]
    source=future.loc[future.istasyon_id.astype(str).isin(anchors)]
    src_counts=source.groupby(source.tarih.dt.normalize()).istasyon_id.nunique()
    test_days=data.iloc[test].tarih.dt.normalize()
    nn=test_days.map(src_counts).fillna(0)
    good=float((nn>=10).mean())
    if strict:
        _ensure(good>=.90,
                f'{pollutant}: only {good:.1%} held-out target rows have >=10 observed same-day anchors')
    return {'n_test':int(len(test)),'n_test_stations':int(data.iloc[test].istasyon_id.nunique()),
            'n_test_provinces':int(data.iloc[test].il.nunique()),
            'n_anchor_stations_historical':len(anchors),
            'n_source_station_days_future':int(len(source)),
            'share_test_rows_10plus_same_day_anchors':good}


def saved_meta(fp,mp,required):
    if fp.exists()!=mp.exists():raise RuntimeError('Partial checkpoint pair: '+str(fp))
    if not fp.exists():return None
    marker=json.loads(mp.read_text(encoding='utf-8'))
    if any(marker.get(k)!=v for k,v in required.items()) or marker.get('sha256')!=sha(fp):
        raise RuntimeError('Checkpoint metadata/hash mismatch: '+str(fp))
    return marker


def create_signature(args,pollutant,here):
    files=['cbs_modelleme_original.py','risk_gate_v7_frozen.py',
           'transfer_v8_frozen.py','temporal_holdout_v9.py','ozellikler.json']
    hashes={x:sha(here/x) for x in files}
    hashes.update({'historical_panel':sha(args.history),'future_panel':sha(args.future)})
    return {'version':VERSION,'pollutant':pollutant,'history_end':HISTORY_END,
            'holdout_start':HOLDOUT_START,'holdout_end':HOLDOUT_END,
            'strict_time_and_geography':True,'same_day_anchor_measurements_used':True,
            'forecast_without_current_monitoring':False,'group_split_folds':GROUP_FOLDS,
            'group_heldout_fold':GROUP_TEST_FOLD,'inner_folds':INNER_FOLDS,
            'trees':args.trees,'threads':args.threads,'files_sha256':hashes}


def run_one(args,pollutant,scheme,raw,n_history,kom,X,y,work,sig_path):
    sp=sha(sig_path)
    fp=work/f'{scheme}_v9_predictions.csv.gz'
    mp=work/f'{scheme}_v9_meta.json'
    ident={'version':VERSION,'pollutant':pollutant,'scheme':scheme,'signature_sha256':sp}
    done=saved_meta(fp,mp,ident)
    if done:
        print('SKIP COMPLETE:',pollutant,scheme,flush=True)
        return
    tr,te,anchors,held=build_split(raw,n_history,scheme)
    audit=check_observation_coverage(raw,n_history,anchors,te,pollutant,args.strict)
    print(f'RUN v9: {pollutant} {scheme}; history train={len(tr):,}; '
          f'future test={len(te):,}; anchors={len(anchors)}',flush=True)
    data=raw[['istasyon_id','il','tarih',pollutant]].copy()
    # INNER validation: strictly historical, spatially disjoint held-out groups.
    splits=list(v8.inner_splits(data,tr,scheme,0,n=INNER_FOLDS))
    aligned=[]
    srcids=np.asarray(kom.ist).astype(str)
    for j,trix,valix in splits:
        frames=[]
        inner_todo=[]
        for arm in ARMS:
            csv=work/f'{scheme}_inner{j}_{arm}.csv.gz'
            mark=work/f'{scheme}_inner{j}_{arm}.json'
            need={**ident,'inner_fold':j,'arm':arm,'n_val':len(valix)}
            if not saved_meta(csv,mark,need):inner_todo.append((arm,csv,mark,need))
        if inner_todo:
            train_sources=set(data.iloc[trix].istasyon_id.astype(str))
            src=np.isin(srcids,list(train_sources))
            IDW,nearest=kom.idw(src)
            idw,d=kom.satira(raw,IDW,nearest)
            _ensure(np.isfinite(d[valix]).all(),'Inner distances invalid')
            for arm,csv,mark,need in inner_todo:
                tic=time.monotonic()
                pp=v8.train_expert(X,y,trix,valix,idw,arm,args.trees,args.threads)
                f=v8.frame_prediction(data,pollutant,valix,d,pp,0,scheme,'inner',j)
                v8.atomic_csv(f,csv)
                v8.atomic_json({**need,'sha256':sha(csv),'seconds':round(time.monotonic()-tic,2)},mark)
                print('  INNER',j,arm,'seconds=',round(time.monotonic()-tic,1),flush=True)
            del IDW,idw,d
            gc.collect()
        for arm in ARMS:
            frames.append(v8.read_expert(work/f'{scheme}_inner{j}_{arm}.csv.gz'))
        aligned.append(v8.align_experts(frames[0],frames[1],valix))
    inner=pd.concat(aligned,ignore_index=True)
    _ensure(len(inner)==len(tr) and not inner.row_ix.duplicated().any(),
            'Inner held-out validation alignment mismatch')
    g6=v8.fit_v6(inner)
    g7=v7.fit_gates(inner)
    q=g7['calibration']
    del inner
    gc.collect()
    experts=[]
    missing=[]
    for arm in ARMS:
        csv=work/f'{scheme}_future_expert_{arm}.csv.gz'
        mark=work/f'{scheme}_future_expert_{arm}.json'
        need={**ident,'arm':arm,'n_val':len(te)}
        if not saved_meta(csv,mark,need):missing.append((arm,csv,mark,need))
    if missing:
        src=np.isin(srcids,list(anchors))
        IDW,nearest=kom.idw(src)
        idw,d=kom.satira(raw,IDW,nearest)
        _ensure(np.isfinite(d[te]).all(),'Invalid nearest anchor distance')
        idw_eval=idw[te]
        if args.strict:
            _ensure(np.isfinite(idw_eval).mean()>=.90,
                    f'Too many test rows without contemporaneous anchor IDW for {pollutant}')
        for arm,csv,mark,need in missing:
            tic=time.monotonic()
            pp=v8.train_expert(X,y,tr,te,idw,arm,args.trees,args.threads)
            f=v8.frame_prediction(data,pollutant,te,d,pp,0,scheme,'outer')
            v8.atomic_csv(f,csv)
            v8.atomic_json({**need,'sha256':sha(csv),'seconds':round(time.monotonic()-tic,2)},mark)
            print('  OUTER',arm,'seconds=',round(time.monotonic()-tic,1),flush=True)
        del IDW,idw,d
    for arm in ARMS:
        experts.append(v8.read_expert(work/f'{scheme}_future_expert_{arm}.csv.gz'))
    out=v8.align_experts(experts[0],experts[1],te)
    a=out.A_base.to_numpy(float);c=out.C_idw.to_numpy(float)
    dist=out.nearest_training_km.to_numpy(float)
    for arm in ('E_constant','F_distance_adaptive'):
        out[arm]=a+v8.v6_weights(dist,g6[arm]['spec'])*(c-a)
    out['G_nested_selected']=out[g6['G_nested_selected']].to_numpy()
    for arm,selection in g7['selected'].items():
        weight=v7.w_for(dist,a,c,selection['spec'],q['q75_inner_disagreement'],q['q80_inner_base_prediction'])
        out[arm]=a+weight*(c-a)
    wk=v7.w_for(dist,a,c,v8.FIXED_NO2_SPEC,
                q['q75_inner_disagreement'],q['q80_inner_base_prediction'])
    out['K_NO2_frozen_risk']=a+wk*(c-a)
    out['q90_training']=q['q90_training_observed']
    out['pollutant']=pollutant
    out['scheme']=scheme
    out=out[['pollutant','scheme','istasyon_id','il','tarih','gozlem',
             'nearest_training_km',*MODELS,'q90_training']]
    _ensure(out.tarih.ge(HOLDOUT_START).all() and out.tarih.le(HOLDOUT_END).all(),
            'Future heldout predictions outside frozen period')
    _ensure(np.isfinite(out[['gozlem','nearest_training_km',*MODELS]].to_numpy(float)).all(),
            'Nonfinite future predictions')
    audit.update({'n_train_rows':int(len(tr)),
                  'history_start':str(data.iloc[tr].tarih.min().date()),
                  'history_end':str(data.iloc[tr].tarih.max().date()),
                  'test_start':str(out.tarih.min()),'test_end':str(out.tarih.max()),
                  'n_future_days_evaluated':int(out.tarih.nunique()),
                  'heldout_group_count':int(len(held)),
                  'heldout_group_SHA256':hashlib.sha256('|'.join(sorted(held)).encode()).hexdigest()})
    report={'version':VERSION,**ident,'n_train':len(tr),'n_test':len(te),
            'assessment':audit,'selected_gates':g7,'v6_gates':g6,
            'NO2_frozen_risk_spec':v8.FIXED_NO2_SPEC,
            'model_metrics':{m:v7.metrics(out.gozlem,out[m]) for m in MODELS},
            'sha256':None}
    v8.atomic_csv(out,fp)
    report['sha256']=sha(fp)
    v8.atomic_json(report,mp)
    print('COMPLETE v9',pollutant,scheme,'A_MAE=',round(report['model_metrics']['A_base']['MAE'],3),
          'H_MAE=',round(report['model_metrics']['H_risk_guarded']['MAE'],3),flush=True)


def run(args):
    here=Path(__file__).resolve().parent
    feat=json.loads((here/'ozellikler.json').read_text(encoding='utf-8'))
    _ensure(len(feat)==132 and len(set(feat))==132,'Frozen predictor list changed')
    _ensure(args.history.is_file() and args.future.is_file(),'Missing history or future parquet')
    _ensure(args.history.resolve()!=args.future.resolve(),'History and future files must be separate')
    _ensure(args.trees>0 and args.threads>0,'Invalid trees or threads')
    selected=[x.strip() for x in args.pollutants.split(',')]
    _ensure(selected and len(set(selected))==len(selected) and all(x in POLLUTANTS for x in selected),
            'Pollutants must be NO2,PM10,SO2,O3')
    for pollutant in selected:
        work=args.out/pollutant
        work.mkdir(parents=True,exist_ok=True)
        s=create_signature(args,pollutant,here)
        sig_path=work/'run_signature_v9.json'
        if sig_path.is_file():
            _ensure(json.loads(sig_path.read_text(encoding='utf-8'))==json.loads(json.dumps(s)),
                    'Run signature changed: use NEW output directory; do not mix runs')
        else:v8.atomic_json(s,sig_path)
        df,n_history,days=prepare_data(args.history,args.future,pollutant,feat,args.strict)
        print(f'{pollutant}: history={n_history:,}; future usable={len(df)-n_history:,}; '
              f'future days={days}; stations={df.istasyon_id.nunique()}',flush=True)
        X=df[feat].astype('float32')
        y=np.log1p(df[pollutant].to_numpy(float))
        kom=original.Komsuluk(df,pollutant)
        for scheme in SCHEMES:
            run_one(args,pollutant,scheme,df,n_history,kom,X,y,work,sig_path)
        print('POLLUTANT COMPLETE:',pollutant,flush=True)
        del df,X,y,kom
        gc.collect()
    print('TRAINING COMPLETE:',','.join(selected),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--history',type=Path,required=True)
    ap.add_argument('--future',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--pollutants',default='NO2,PM10,SO2,O3')
    ap.add_argument('--trees',type=int,default=1000)
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--strict',action='store_true',default=True)
    args=ap.parse_args()
    run(args)

if __name__=='__main__':main()
