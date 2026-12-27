# -*- coding: utf-8 -*-
"""v9: prospective period scorecards and province-cluster paired bootstrap."""
import argparse
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from temporal_holdout_v9 import MODELS,POLLUTANTS,SCHEMES,VERSION,sha
from risk_gate_v7_frozen import metrics

COMPARISONS=(('H_risk_guarded','A_base'),('C_idw','A_base'),
             ('I_distance_guarded','A_base'),('J_guarded_selector','A_base'),
             ('K_NO2_frozen_risk','A_base'),('E_constant','A_base'),
             ('F_distance_adaptive','A_base'),('H_risk_guarded','I_distance_guarded'),
             ('H_risk_guarded','F_distance_adaptive'))


def bootstrap(df,delta,nboot,seed=2026):
    t=pd.DataFrame({'province':df.il.astype(str),'station':df.istasyon_id.astype(str),
                    'delta':np.asarray(delta,dtype=float)})
    grouped=t.groupby('province',sort=True).delta.agg(['sum','count'])
    st=t.groupby(['province','station']).delta.mean().reset_index()
    stg=st.groupby('province',sort=True).delta.agg(['sum','count']).reindex(grouped.index)
    s=grouped['sum'].to_numpy(); n=grouped['count'].to_numpy()
    ss=stg['sum'].to_numpy(); sn=stg['count'].to_numpy()
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(s),size=(nboot,len(s)))
    res=s[idx].sum(axis=1)/n[idx].sum(axis=1)
    res_st=ss[idx].sum(axis=1)/sn[idx].sum(axis=1)
    obs=float(s.sum()/n.sum())
    centered=res-obs
    # Approximate two-sided p from a centered cluster-bootstrap null distribution.
    approx_p=float((1+np.count_nonzero(np.abs(centered)>=abs(obs)))/(nboot+1))
    return {'mae_advantage':obs,'ci95_lower':float(np.quantile(res,.025)),
            'ci95_upper':float(np.quantile(res,.975)),
            'station_equal_advantage':float(ss.sum()/sn.sum()),
            'station_ci95_lower':float(np.quantile(res_st,.025)),
            'station_ci95_upper':float(np.quantile(res_st,.975)),
            'bootstrap_approx_p':approx_p,'province_clusters':int(len(s)),
            'n_bootstrap':nboot}


def holm_adjust(pvalues):
    p=np.asarray(pvalues,dtype=float)
    order=np.argsort(p)
    out=np.empty(len(p)); running=0.
    for k,i in enumerate(order):
        running=max(running,(len(p)-k)*p[i]);out[i]=min(running,1.)
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--pollutants',default='NO2,PM10,SO2,O3')
    ap.add_argument('--boot',type=int,default=2000)
    args=ap.parse_args()
    if not 100<=args.boot<=100000:raise ValueError('Bootstrap count must be 100 to 100000')
    selected=[x.strip() for x in args.pollutants.split(',')]
    if len(set(selected))!=len(selected) or not selected or any(x not in POLLUTANTS for x in selected):
        raise ValueError('Invalid pollutant list')
    args.out.mkdir(parents=True,exist_ok=True)
    met=[]; intervals=[];highs=[];bins=[];gates=[];sts=[];audits=[]
    for pol in selected:
        path=args.input/pol
        sp=path/'run_signature_v9.json'
        if not sp.exists():raise FileNotFoundError(sp)
        s=json.loads(sp.read_text(encoding='utf-8'))
        if s['version']!=VERSION or s['pollutant']!=pol:raise RuntimeError('Invalid experiment signature')
        for scheme in SCHEMES:
            fp=path/f'{scheme}_v9_predictions.csv.gz'
            mp=path/f'{scheme}_v9_meta.json'
            if not fp.exists() or not mp.exists():raise RuntimeError(f'INCOMPLETE: {pol} {scheme}')
            md=json.loads(mp.read_text(encoding='utf-8'))
            if (md['version']!=VERSION or md['pollutant']!=pol or md['scheme']!=scheme
                or md['signature_sha256']!=sha(sp) or md['sha256']!=sha(fp)):
                raise RuntimeError('Invalid holdout SHA/signature')
            df=pd.read_csv(fp,compression='gzip',dtype={'istasyon_id':str,'il':str})
            if (len(df)!=md['n_test'] or df.duplicated(['istasyon_id','tarih']).any()
                or not df.tarih.ge('2026-08-01').all() or not df.tarih.le('2026-10-31').all()
                or not np.isfinite(df[['gozlem','q90_training','nearest_training_km',*MODELS]].to_numpy(float)).all()):
                raise RuntimeError('Invalid predictions '+str(fp))
            obs=df.gozlem.to_numpy(float)
            a=metrics(obs,df['A_base'].to_numpy(float))['MAE']
            for model in MODELS:
                r=metrics(obs,df[model].to_numpy(float))
                met.append({'pollutant':pol,'scheme':scheme,'model':model,**r,
                            'MAE_pct_delta_vs_A':float(100*(r['MAE']-a)/a)})
            for candidate,baseline in COMPARISONS:
                delta=np.abs(df[baseline].to_numpy(float)-obs)-np.abs(df[candidate].to_numpy(float)-obs)
                rr=bootstrap(df,delta,args.boot,seed=2026+len(intervals))
                intervals.append({'pollutant':pol,'scheme':scheme,
                                  'candidate':candidate,'baseline':baseline,**rr})
            df['bin']=pd.cut(df.nearest_training_km,[0,20,40,80,160,np.inf],
                             right=False,labels=['0-20','20-40','40-80','80-160','160+'])
            for b,fr in df.groupby('bin',observed=True):
                entry={'pollutant':pol,'scheme':scheme,'distance_km':str(b),
                       'n_rows':len(fr),'n_stations':fr.istasyon_id.nunique(),
                       'n_provinces':fr.il.nunique()}
                for arm in MODELS:entry[arm+'_MAE']=float(np.mean(np.abs(fr[arm]-fr.gozlem)))
                bins.append(entry)
            threshold=df.q90_training.to_numpy(float)
            true_high=obs>=threshold
            for model in MODELS:
                pred=df[model].to_numpy(float)
                highs.append({'pollutant':pol,'scheme':scheme,'model':model,
                              'training_based_threshold':'historical_inner_OOF_q90',
                              'n_true_high':int(true_high.sum()),
                              'high_recall':float(np.mean(pred[true_high]>=threshold[true_high])) if true_high.any() else np.nan,
                              'high_MAE':float(np.mean(np.abs(pred[true_high]-obs[true_high]))) if true_high.any() else np.nan,
                              'high_mean_bias':float(np.mean(pred[true_high]-obs[true_high])) if true_high.any() else np.nan})
            for (sid,province),ss in df.groupby(['istasyon_id','il'],sort=True):
                row={'pollutant':pol,'scheme':scheme,'istasyon_id':sid,'il':province,
                     'n':len(ss),'nearest_training_km_median':float(ss.nearest_training_km.median())}
                for model in MODELS:row[model+'_MAE']=float(np.mean(np.abs(ss[model]-ss.gozlem)))
                sts.append(row)
            gc=md['selected_gates']['selected']
            gg={'pollutant':pol,'scheme':scheme,'n_future_rows':len(df),
                'n_future_stations':df.istasyon_id.nunique(),
                'n_future_provinces':df.il.nunique(),
                'future_start':df.tarih.min(),'future_end':df.tarih.max()}
            for arm,sel in gc.items():gg[arm+'_kind']=sel['spec']['kind'];gg[arm+'_spec']=json.dumps(sel['spec'],sort_keys=True)
            gates.append(gg)
            audits.append({'pollutant':pol,'scheme':scheme,**md['assessment']})
            print('ANALYZED v9:',pol,scheme,len(df),flush=True)
    pr=pd.DataFrame(intervals)
    mask=(pr.scheme=='il')&(pr.candidate=='H_risk_guarded')&(pr.baseline=='A_base')
    holm=pr.loc[mask,['pollutant','bootstrap_approx_p']].copy()
    holm['holm_adjusted_approx_p']=holm_adjust(holm.bootstrap_approx_p)
    results={
        'metrics_v9.csv':pd.DataFrame(met),
        'paired_bootstrap_v9.csv':pr,
        'primary_holm_v9.csv':holm,
        'high_values_v9.csv':pd.DataFrame(highs),
        'distance_bins_v9.csv':pd.DataFrame(bins),
        'gates_v9.csv':pd.DataFrame(gates),
        'station_metrics_v9.csv':pd.DataFrame(sts),
        'audit_v9.csv':pd.DataFrame(audits)}
    for name,df in results.items():df.to_csv(args.out/name,index=False,encoding='utf-8-sig')
    status={'status':'COMPLETE','version':VERSION,'targets':selected,
        'independent_future_dates_after_method_development':True,
        'external_station_network_independent':False,
        'time_horizon':'2026-08-01 to 2026-10-31',
        'test_station_observations_as_IDW_source':False,
        'same_day_anchor_measurements_as_IDW_source':True,
        'is_forecasting_without_current_observations':False,
        'model_changed_after_future_observations':False,
        'primary':'H vs A province+future MAE improvement; clustered bootstrap; four-target Holm correction',
        'note':'Model family has been studied in v5-v8; the new dates are temporally untouched only if user confirms no future-period target data informed model development. Geography/network is not wholly external.'}
    (args.out/'run_status_v9.json').write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf-8')
    z=args.out/'temporal_holdout_v9_analiz_sonuclari.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in list(results)+['run_status_v9.json']:
            archive.write(args.out/name,arcname=name)
    print('STATUS: COMPLETE',flush=True)
    print('SHARE ZIP:',z,flush=True)

if __name__=='__main__':main()
