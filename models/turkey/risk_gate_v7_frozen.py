# -*- coding: utf-8 -*-
"""v7: conservative, risk-aware meta-gating on FROZEN v6 inner OOF predictions.

No expert model is retrained. The meta-gate is fitted on each outer fold's
training-side inner OOF records before ANY matching outer-test file is opened.

Research caveat: the model family was proposed after inspecting v5/v6 outer
results. This nested evaluation is exploratory, NOT a new untouched holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = 'v7.0-conservative-risk-gate'
SCHEMES = ('istasyon', 'il')
EXPERTS = ('A_base', 'C_idw')

# Frozen, small, interpretable candidate grid. Do not change after outer evaluation.
CANDIDATES = ([{'kind': 'base'}]
    + [{'kind': 'constant', 'alpha': a} for a in (0.25, 0.5, 0.75)]
    + [{'kind': 'distance', 'alpha': a, 'scale_km': s, 'power': p}
       for a in (0.5, 1.) for s in (20., 40., 80.) for p in (1., 2.)]
    + [{'kind': 'risk', 'alpha': a, 'scale_km': s, 'power': 2.,
        'disagreement_penalty': g, 'upper_prediction_multiplier': r}
       for a in (0.5, 1.) for s in (40., 80.)
       for g in (0.5, 1.) for r in (0., 0.5)])

# Guardrails relative to baseline A. These are pre-specified exploratory choices.
FAR_KM = 80.
MIN_FAR_STATIONS = 10
MIN_FAR_ROWS = 1000
MAX_FAR_MAE_DEGRADATION = 0.10  # ug/m3
MAX_HIGH_MAE_DEGRADATION = 0.50  # ug/m3
MAX_HIGH_RECALL_LOSS = 0.01     # absolute proportion, 1 percentage point
MIN_BALANCED_MAE_GAIN = 0.025   # ug/m3; otherwise choose baseline
MIN_HIGH_ROWS = 1000
MIN_HIGH_STATIONS = 10

OUT_COLS = ['scheme', 'outer_fold', 'istasyon_id', 'il', 'tarih', 'gozlem',
            'nearest_training_km', 'A_base', 'C_idw', 'E_constant',
            'F_distance_adaptive', 'G_nested_selected']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def dump_json_atomic(data, path: Path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def csv_gz_atomic(data: pd.DataFrame, path: Path):
    tmp = path.with_name(path.name + '.tmp')
    data.to_csv(tmp, index=False, compression='gzip', float_format='%.12g')
    os.replace(tmp, path)


def station_balance(ids) -> np.ndarray:
    _, inverse = np.unique(np.asarray(ids).astype(str), return_inverse=True)
    count = np.bincount(inverse)
    wt = (1.0 / count[inverse]).astype('float64')
    return wt / wt.sum()


def w_for(d, a, c, spec, q_disagree, q_pred_high):
    d = np.maximum(np.asarray(d, dtype='float64'), 0.)
    a = np.asarray(a, dtype='float64')
    c = np.asarray(c, dtype='float64')
    kind = spec['kind']
    if kind == 'base':
        return np.zeros(d.size, dtype='float64')
    if kind == 'constant':
        return np.full(d.size, spec['alpha'], dtype='float64')
    gate = spec['alpha'] / (1.0 + (d / spec['scale_km']) ** spec['power'])
    if kind == 'risk':
        disagreement = np.abs(c - a) / max(q_disagree, 1e-6)
        gate = gate / (1. + spec['disagreement_penalty'] * disagreement ** 2)
        gate = gate * np.where(a >= q_pred_high,
                              spec['upper_prediction_multiplier'], 1.)
    elif kind != 'distance':
        raise ValueError('Invalid gate kind: ' + str(kind))
    return np.clip(gate, 0., 1.)


def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    e = pred - y
    total = np.sum((y - np.mean(y)) ** 2)
    return {'R2': float(1.-np.sum(e*e)/total) if total else None,
            'MAE': float(np.mean(np.abs(e))),
            'RMSE': float(np.sqrt(np.mean(e*e))),
            'MB': float(np.mean(e)), 'n': int(len(y))}


def fit_gates(inner: pd.DataFrame):
    """All hyperparameters/thresholds are calculated exclusively from INNER OOF."""
    y = inner['gozlem'].to_numpy(dtype=float)
    a = inner['A_base'].to_numpy(dtype=float)
    c = inner['C_idw'].to_numpy(dtype=float)
    d = inner['nearest_training_km'].to_numpy(dtype=float)
    ids = inner['istasyon_id'].astype(str).to_numpy()
    if not (np.isfinite(y).all() and np.isfinite(a).all()
            and np.isfinite(c).all() and np.isfinite(d).all() and (d >= 0).all()):
        raise ValueError('Nonfinite / invalid INNER OOF entries')
    q_high = float(np.quantile(y, .90))
    q_pred_high = float(np.quantile(a, .80))
    q_disagree = float(np.quantile(np.abs(c-a), .75))
    high = y >= q_high
    far = d >= FAR_KM
    high_on = bool(high.sum() >= MIN_HIGH_ROWS and np.unique(ids[high]).size >= MIN_HIGH_STATIONS)
    far_on = bool(far.sum() >= MIN_FAR_ROWS and np.unique(ids[far]).size >= MIN_FAR_STATIONS)
    wt = station_balance(ids)
    err_a = np.abs(a-y)
    basemae = float(np.sum(wt*err_a))
    # Weighted MAE by station within each specific subset, not by daily count.
    wth = station_balance(ids[high]) if high_on else None
    wtf = station_balance(ids[far]) if far_on else None
    base_high_mae = float(np.sum(wth*err_a[high])) if high_on else None
    base_far_mae = float(np.sum(wtf*err_a[far])) if far_on else None
    base_high_recall = float(np.mean(a[high]>=q_high)) if high_on else None
    records = []
    for candidate in CANDIDATES:
        w = w_for(d, a, c, candidate, q_disagree, q_pred_high)
        pred = a + w*(c-a)
        ae = np.abs(pred-y)
        value = float(np.sum(wt*ae))
        high_mae = float(np.sum(wth*ae[high])) if high_on else None
        far_mae = float(np.sum(wtf*ae[far])) if far_on else None
        high_rec = float(np.mean(pred[high]>=q_high)) if high_on else None
        passing = True
        reject = []
        if far_on and far_mae > base_far_mae + MAX_FAR_MAE_DEGRADATION + 1e-10:
            passing = False
            reject.append('far_MAE')
        if high_on and high_mae > base_high_mae + MAX_HIGH_MAE_DEGRADATION + 1e-10:
            passing = False
            reject.append('tail_MAE')
        if high_on and high_rec < base_high_recall - MAX_HIGH_RECALL_LOSS - 1e-10:
            passing = False
            reject.append('tail_recall')
        records.append({'spec': candidate, 'balanced_mae': value,
                        'high_mae': high_mae, 'high_recall': high_rec,
                        'far_mae': far_mae, 'admissible':passing,
                        'reject_reasons':reject})

    def choose(families):
        eligible = [r for r in records if r['admissible'] and r['spec']['kind'] in families]
        if not eligible:
            raise RuntimeError('Baseline candidate must always be admissible')
        # Candidate grid already orders less complex gates before more complex ones.
        # A materially small improvement must not be mistaken for a robust signal.
        winner = min(eligible, key=lambda r:r['balanced_mae'])
        if basemae - winner['balanced_mae'] < MIN_BALANCED_MAE_GAIN:
            winner = records[0]
        return winner

    selected = {
        'H_risk_guarded': choose({'base','risk'}),
        'I_distance_guarded': choose({'base','distance'}),
        'J_guarded_selector': choose({'base','constant','distance','risk'})
    }
    out = {
        'selected': selected,
        'calibration': {'q90_training_observed':q_high,
                        'q80_inner_base_prediction':q_pred_high,
                        'q75_inner_disagreement':q_disagree},
        'guardrail': {'far_km':FAR_KM,'far_enabled':far_on,'far_n':int(far.sum()),
                      'far_station_count':int(np.unique(ids[far]).size),
                      'base_far_balanced_MAE':base_far_mae,
                      'high_enabled':high_on,'high_n':int(high.sum()),
                      'high_station_count':int(np.unique(ids[high]).size),
                      'base_high_balanced_MAE':base_high_mae,
                      'base_high_recall':base_high_recall,
                      'minimum_gain':MIN_BALANCED_MAE_GAIN},
        'inner_base_station_balanced_MAE':basemae,
        'n_inner':len(y),
        'candidate_count':len(records),
        'candidate_admissible':int(sum(r['admissible'] for r in records)),
        'candidate_rejections':{r:sum(r in k['reject_reasons'] for k in records)
                                for r in ('far_MAE','tail_MAE','tail_recall')},
    }
    return out


def read_inner(v6_out: Path, scheme: str, fold: int, gate_meta: dict) -> pd.DataFrame:
    pieces = {}
    for arm in EXPERTS:
        frames = []
        for inner_fold in range(3):
            stem=f'{scheme}_outer{fold}_inner{inner_fold}_{arm}'
            path=v6_out/(stem+'.csv.gz')
            marker=v6_out/(stem+'.json')
            if not (path.is_file() and marker.is_file()):
                raise FileNotFoundError(f'Missing v6 inner checkpoint: {path}')
            m = json.loads(marker.read_text(encoding='utf-8'))
            if (m.get('scheme')!=scheme or int(m.get('outer_fold',-1))!=fold
                or int(m.get('inner_fold',-1))!=inner_fold or m.get('arm')!=arm
                or m.get('spec')!='v6.1-nested-spatial'):
                raise RuntimeError('Incompatible v6 inner metadata: '+str(marker))
            fr=pd.read_csv(path, compression='gzip', usecols=[
                'row_ix','istasyon_id','il','gozlem','tahmin',
                'nearest_training_km','inner_fold'],
                dtype={'istasyon_id':str,'il':str})
            if len(fr)!=int(m['n']) or not fr['inner_fold'].eq(inner_fold).all():
                raise RuntimeError('v6 inner checkpoint row-count/fold mismatch '+str(path))
            frames.append(fr)
        df=pd.concat(frames,ignore_index=True).sort_values('row_ix').reset_index(drop=True)
        if df.row_ix.duplicated().any() or len(df)!=int(gate_meta['n_inner_train']):
            raise RuntimeError('v6 inner OOF incomplete, duplicate, or row-count mismatch')
        pieces[arm]=df
    a=pieces['A_base']
    c=pieces['C_idw']
    for key in ('row_ix','istasyon_id','il','inner_fold'):
        if not np.array_equal(a[key].to_numpy(),c[key].to_numpy()):
            raise RuntimeError('Inner A/C alignment mismatch: '+key)
    if not np.array_equal(a['gozlem'].to_numpy(dtype='float32'),
                          c['gozlem'].to_numpy(dtype='float32')):
        raise RuntimeError('Inner A/C target mismatch')
    if not np.allclose(a.nearest_training_km,c.nearest_training_km,rtol=0,atol=1e-8):
        raise RuntimeError('Inner A/C distance mismatch')
    for groupname in ('istasyon_id', 'il'):
        if groupname=='il' and scheme!='il':continue
        if a.groupby(groupname)['inner_fold'].nunique().max()!=1:
            raise RuntimeError('Inner group leakage: '+groupname)
    result=a.drop(columns='tahmin').copy()
    result['A_base']=a.tahmin.to_numpy(dtype='float64')
    result['C_idw']=c.tahmin.to_numpy(dtype='float64')
    return result


def run_one(args, scheme: str, fold: int, signature: dict):
    out_pred=args.out/f'{scheme}_outer{fold}_v7_predictions.csv.gz'
    out_meta=args.out/f'{scheme}_outer{fold}_v7_gate.json'
    if out_pred.exists() and out_meta.exists():
        md=json.loads(out_meta.read_text(encoding='utf-8'))
        if (md.get('spec') == VERSION and md.get('scheme') == scheme and md.get('outer_fold') == fold
            and md.get('v7_signature_sha256')==sha256(args.out/'run_signature_v7.json')):
            print(f'SKIP validated: {scheme} fold {fold}',flush=True)
            return
        raise RuntimeError('Existing incompatible checkpoint: '+str(out_meta))
    if out_pred.exists()!=out_meta.exists():
        raise RuntimeError('Partial v7 output exists; do not overwrite '+str(out_pred))
    v6_meta=args.v6_out/f'{scheme}_outer{fold}_v6_gate.json'
    if not v6_meta.exists():
        raise FileNotFoundError(v6_meta)
    old_gate=json.loads(v6_meta.read_text(encoding='utf-8'))
    if (old_gate.get('spec')!='v6.1-nested-spatial'
        or old_gate.get('scheme')!=scheme or old_gate.get('outer_fold')!=fold
        or old_gate.get('inner_folds')!=3 or old_gate.get('trees')!=1000):
        raise RuntimeError('Unexpected v6 outer gate metadata: '+str(v6_meta))
    # IMPORTANT: Do not open the outer-test predictions before completing gate fitting.
    inner=read_inner(args.v6_out,scheme,fold,old_gate)
    fitted=fit_gates(inner)
    inner_station_ids=set(inner['istasyon_id'].astype(str).unique())
    inner_provinces=set(inner['il'].astype(str).unique())
    print(f'FIT INNER: {scheme} outer {fold} n={len(inner)}; '
          f'admissible={fitted["candidate_admissible"]}/{fitted["candidate_count"]}',flush=True)
    del inner
    outer_fp=args.v6_out/f'{scheme}_outer{fold}_v6_predictions.csv.gz'
    if not outer_fp.is_file():
        raise FileNotFoundError(outer_fp)
    outer=pd.read_csv(outer_fp,compression='gzip',dtype={'istasyon_id':str,'il':str})
    if (len(outer)!=int(old_gate['n_test']) or not outer.scheme.eq(scheme).all()
        or not outer.outer_fold.eq(fold).all() or outer.duplicated(['istasyon_id','tarih']).any()
        or not set(OUT_COLS).issubset(outer.columns)):
        raise RuntimeError('v6 outer prediction integrity failure: '+str(outer_fp))
    # Confirm no outer-test geographic group was used by the inner meta-learner.
    if scheme == 'istasyon' and (inner_station_ids & set(outer['istasyon_id'].astype(str).unique())):
        raise RuntimeError('LEAKAGE: outer station appears in v7 inner training')
    if scheme == 'il' and (inner_provinces & set(outer['il'].astype(str).unique())):
        raise RuntimeError('LEAKAGE: outer province appears in v7 inner training')
    d=outer['nearest_training_km'].to_numpy(dtype='float64')
    a=outer['A_base'].to_numpy(dtype='float64')
    c=outer['C_idw'].to_numpy(dtype='float64')
    cal=fitted['calibration']
    for name,entry in fitted['selected'].items():
        w=w_for(d,a,c,entry['spec'],cal['q75_inner_disagreement'],
                cal['q80_inner_base_prediction'])
        outer[name]=a+w*(c-a)
    outer['q90_training']=cal['q90_training_observed']
    output_cols=OUT_COLS+list(fitted['selected'])+['q90_training']
    outer=outer[output_cols]
    if not np.isfinite(outer.select_dtypes(include='number').to_numpy()).all():
        raise RuntimeError('Nonfinite outer test predictions')
    data={
        'spec':VERSION,'scheme':scheme,'outer_fold':fold,'n_test':len(outer),
        'v7_signature_sha256':sha256(args.out/'run_signature_v7.json'),
        'inner_summary':fitted,
        'outer_metrics':{arm:metrics(outer.gozlem,outer[arm])
                         for arm in ('A_base','E_constant','F_distance_adaptive',
                                     'H_risk_guarded','I_distance_guarded','J_guarded_selector')}
    }
    csv_gz_atomic(outer,out_pred)
    dump_json_atomic(data,out_meta)
    print(f'COMPLETE: {scheme} outer {fold} / J={data["outer_metrics"]["J_guarded_selector"]["R2"]:.4f}',flush=True)


def run_all(args):
    args.out.mkdir(parents=True,exist_ok=True)
    v6_sig=args.v6_out/'run_signature_v6.json'
    if not v6_sig.exists():
        raise FileNotFoundError('Missing v6 signature: '+str(v6_sig))
    parent=json.loads(v6_sig.read_text(encoding='utf-8'))
    if (parent.get('spec')!='v6.1-nested-spatial'
        or int(parent.get('trees',-1))!=1000
        or int(parent.get('inner_folds',-1))!=3):
        raise RuntimeError('v7 requires completed v6.1 with 1000 trees and 3 inner folds')
    v7sig={
        'spec':VERSION,
        'v6_signature_sha256':sha256(v6_sig),
        'v7_code_sha256':sha256(Path(__file__)),
        'candidate_specs':CANDIDATES,
        'guardrails':{
            'far_km':FAR_KM,'min_far_stations':MIN_FAR_STATIONS,
            'min_far_rows':MIN_FAR_ROWS,'max_far_MAE_loss':MAX_FAR_MAE_DEGRADATION,
            'max_high_MAE_loss':MAX_HIGH_MAE_DEGRADATION,
            'max_high_recall_loss':MAX_HIGH_RECALL_LOSS,
            'min_balanced_MAE_gain':MIN_BALANCED_MAE_GAIN,
            'min_high_rows':MIN_HIGH_ROWS,'min_high_stations':MIN_HIGH_STATIONS},
        'exploratory_post_v6':True,
    }
    fp=args.out/'run_signature_v7.json'
    if fp.exists():
        if json.loads(fp.read_text(encoding='utf-8'))!=v7sig:
            raise RuntimeError('v7 signature changed; do not mix run versions')
    else:
        dump_json_atomic(v7sig,fp)
    for scheme in SCHEMES:
        for fold in range(10):
            run_one(args,scheme,fold,v7sig)
    print('ALL 20 V7 FOLDS COMPLETED',flush=True)


def main():
    p=argparse.ArgumentParser(description='v7 risk-guard meta-gating: no model refitting')
    p.add_argument('--v6-out',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    run_all(args)


if __name__=='__main__':
    main()
