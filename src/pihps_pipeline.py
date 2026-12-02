"""Prapemrosesan kausal PIHPS. Semua split memakai TANGGAL TARGET.

H+1 = pengamatan hari kerja berikutnya yang tercatat (bukan +1 hari kalender).
Alpha dipasang berdasarkan train awal; eta=0.5 ditetapkan dari evaluasi development.
MAD tiap baris menggunakan 90 RETURN SEBELUM baris itu; epsilon dan scaler fold-training only.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

KEY = ['provinsi', 'komoditas']
FEATURES = ['r_t','r_lag1','r_lag2','r_lag3','r_lag5','r_lag10',
            'r_ma5','r_ma10','r_std5','r_std10','mu90_t','sigma90_t',
            'gap_prev_days','weekday_sin','weekday_cos','month_sin','month_cos']


def root_path():
    return Path(__file__).resolve().parents[1]


def load_config():
    return json.loads((root_path()/'config.json').read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def threshold_logreturn(mu, sd, alpha, eta_pct):
    """Return dan sigma dalam 100*ln(price ratio); eta dalam % harga sederhana."""
    return np.maximum(np.maximum(0.0, np.asarray(mu)+np.asarray(alpha)*np.asarray(sd)),
                      100*np.log1p(float(eta_pct)/100))


def mad_previous(values, w):
    """Untuk indeks i, jendela tepat r[i-w:i], tidak termasuk r_i."""
    a=np.asarray(values,dtype=np.float64)
    m=np.full(len(a),np.nan); d=np.full(len(a),np.nan)
    if len(a)<=w: return m,d
    mat=sliding_window_view(a,w)[:-1]
    # Nilai return pertama NaN => jendela pertama belum valid.
    med=np.median(mat,axis=1)
    deviation=np.median(np.abs(mat-med[:,None]),axis=1)
    m[w:]=med;d[w:]=deviation
    return m,d


def alpha_training(samples, cfg):
    tab=samples.loc[samples.tanggal_target<=pd.Timestamp(cfg['alpha_training_end'])]
    assert len(tab)>0
    records=[]
    for commodity, group in tab.groupby('komoditas',sort=True):
        mu=group.mu90_t.to_numpy();sd=group.sigma90_t.to_numpy();r=group.r_next.to_numpy()
        grid=[]
        for a in cfg['alpha_grid']:
            prevalence=float(np.mean(r>threshold_logreturn(mu,sd,a,0)))
            # tie: choose larger alpha, never test set selection
            grid.append((abs(prevalence-cfg['alpha_target_positive']),-float(a),prevalence))
        error,neg_a,prev=min(grid)
        records.append(dict(komoditas=commodity,alpha_c=-neg_a,
                            prevalence_calibration=prev,n_train=len(group)))
    return pd.DataFrame(records)


def prepare():
    cfg=load_config(); base=root_path(); folder=base/'data'/'processed';folder.mkdir(parents=True,exist_ok=True)
    raw_path=base/cfg['source_file'];assert raw_path.exists(),f'CSV tidak ditemukan: {raw_path}'
    raw=pd.read_csv(raw_path,parse_dates=['tanggal'])
    cols=['tanggal','provinsi','komoditas','harga']
    assert all(c in raw for c in cols),f'Kolom wajib {cols}'
    assert raw[cols].notna().all().all(),'Ada NA pada kolom wajib'
    assert np.isfinite(raw.harga).all() and raw.harga.gt(0).all(),'Harga tidak valid'
    assert not raw.duplicated(['tanggal']+KEY).any(),'Duplikat tanggal/seri'
    all_rows=len(raw)
    if cfg['weekday_only']: raw=raw.loc[raw.tanggal.dt.dayofweek<5].copy()
    f=raw.sort_values(KEY+['tanggal'],kind='mergesort').reset_index(drop=True)
    f['row_id']=np.arange(len(f),dtype=np.int64)
    f['seri_id']=f.groupby(KEY,sort=False).ngroup().astype('int32')
    f['posisi']=f.groupby(KEY,sort=False).cumcount().astype('int32')
    g=f.groupby(KEY,sort=False)
    f['prev_price']=g.harga.shift(1)
    f['r_t']=100*np.log(f.harga/f.prev_price)
    f['tanggal_target']=g.tanggal.shift(-1)
    f['r_next']=g.r_t.shift(-1)
    f['gap_prev_days']=(f.tanggal-g.tanggal.shift(1)).dt.days.astype(float)
    f['gap_target_days']=(f.tanggal_target-f.tanggal).dt.days.astype(float)
    r=f.groupby(KEY,sort=False)['r_t']
    w=int(cfg['rolling_window']);L=int(cfg['lookback'])
    f['mu90_t']=r.transform(lambda x:x.rolling(w,min_periods=w).mean())
    f['sigma90_t']=r.transform(lambda x:x.rolling(w,min_periods=w).std(ddof=1))
    for lag in (1,2,3,5,10): f[f'r_lag{lag}']=r.shift(lag)
    for n in (5,10):
        f[f'r_ma{n}']=r.transform(lambda x:x.rolling(n,min_periods=n).mean())
        f[f'r_std{n}']=r.transform(lambda x:x.rolling(n,min_periods=n).std(ddof=1))
    dow=f.tanggal.dt.dayofweek.to_numpy();month=f.tanggal.dt.month.to_numpy()
    f['weekday_sin']=np.sin(2*np.pi*dow/7)
    f['weekday_cos']=np.cos(2*np.pi*dow/7)
    f['month_sin']=np.sin(2*np.pi*(month-1)/12)
    f['month_cos']=np.cos(2*np.pi*(month-1)/12)
    med=np.full(len(f),np.nan);mad=np.full(len(f),np.nan)
    for indices in f.groupby(KEY,sort=False).indices.values():
        ids=np.asarray(indices);m,d=mad_previous(f.loc[ids,'r_t'].to_numpy(),w)
        med[ids]=m;mad[ids]=d
    f['median_prev90']=med
    f['mad_prev90']=mad
    f['scale_prev90']=1.4826*f.mad_prev90
    f['deviation']=f.r_t-f.median_prev90
    f['window_start_row_id']=f.row_id-(L-1)
    # Semua baris dari jendela, bukan hanya anchor, harus punya nilai valid
    required=f[FEATURES+['median_prev90','scale_prev90','deviation']].notna().all(axis=1)
    # The rolling grouping trick below counts consecutive valid positions in each series.
    valid_run=required.groupby(f.seri_id).transform(
        lambda x:x.astype(int).groupby((~x).cumsum()).cumsum())
    eligible=(f.posisi.ge(w+L)&valid_run.ge(L)&
              f[['r_next','tanggal_target','mu90_t','sigma90_t']].notna().all(axis=1))
    s=f.loc[eligible,['row_id','window_start_row_id','seri_id']+KEY+['posisi','tanggal','tanggal_target',
                  'gap_target_days','r_next','mu90_t','sigma90_t']].copy()
    s=s.rename(columns={'row_id':'anchor_row_id','tanggal':'tanggal_input_akhir'})
    assert len(s)>0 and (s.tanggal_target>s.tanggal_input_akhir).all()
    assert (s.anchor_row_id-s.window_start_row_id).eq(L-1).all()
    alpha=alpha_training(s,cfg)
    alpha_map=alpha.set_index('komoditas').alpha_c.to_dict()
    s['alpha_c']=s.komoditas.map(alpha_map)
    s['threshold_h1']=threshold_logreturn(s.mu90_t,s.sigma90_t,s.alpha_c,cfg['main_eta_percent'])
    s['label_h1']=(s.r_next>s.threshold_h1).astype('int8')
    dev_end=pd.Timestamp(cfg['development_end'])
    s['partition']=np.where(s.tanggal_target<=dev_end,'development','test')
    # Embedding IDs fixed on first training data; unknown reserved ID=0.
    first=s[s.tanggal_target<=pd.Timestamp(cfg['alpha_training_end'])]
    vocab={col:{v:i+1 for i,v in enumerate(sorted(first[col].unique()))} for col in KEY}
    for col in KEY:
        f[f'{col}_id']=f[col].map(vocab[col]).fillna(0).astype('int16')
        s[f'{col}_id']=s[col].map(vocab[col]).fillna(0).astype('int16')
    assert s.provinsi_id.min()>0 and s.komoditas_id.min()>0
    # Sanity: index windows do not cross series. Full length checked in audit/preflight.
    end_ids=s.anchor_row_id.to_numpy(dtype=np.int64)
    begin_ids=s.window_start_row_id.to_numpy(dtype=np.int64)
    assert np.all(f.seri_id.to_numpy()[begin_ids]==s.seri_id.to_numpy())
    assert np.all(f.seri_id.to_numpy()[end_ids]==s.seri_id.to_numpy())
    assert not s.duplicated(KEY+['tanggal_target']).any()
    f.to_csv(folder/'feature_rows.csv.gz',index=False,compression='gzip')
    s.to_csv(folder/'samples_all.csv.gz',index=False,compression='gzip')
    alpha.to_csv(folder/'alpha_initial.csv',index=False)
    write_json(folder/'vocab.json',vocab)
    write_json(folder/'metadata.json',{
        'raw_sha256':sha256(raw_path),'n_raw':all_rows,'n_weekdays':len(f),'n_samples':len(s),
        'n_series':int(f.seri_id.nunique()),'n_features':len(FEATURES),'features':FEATURES,
        'first_price':str(f.tanggal.min().date()),'last_price':str(f.tanggal.max().date()),
        'alpha_cutoff':cfg['alpha_training_end'],'dev_end':cfg['development_end'],
        'label_eta_pct':cfg['main_eta_percent'],'note':'H+1 next observed weekday; no interpolation',
    })
    summary=s.groupby('partition').agg(samples=('label_h1','size'),positives=('label_h1','sum'),
                                     prevalence=('label_h1','mean'),
                                     start=('tanggal_target','min'),end=('tanggal_target','max'))
    summary.to_csv(folder/'summary_splits.csv')
    print(f'CSV -> feature rows: {len(f):,}, samples: {len(s):,}; development/test by target date')
    print(summary.to_string())
    return f,s


def ensure_prepared():
    root=root_path()/'data'/'processed'
    for n in ['feature_rows.csv.gz','samples_all.csv.gz','alpha_initial.csv','metadata.json','vocab.json']:
        if not (root/n).exists(): raise FileNotFoundError(f'{root/n} tidak ada. Jalankan notebook 01 terlebih dahulu.')
    return root


def load_prepared():
    path=ensure_prepared()
    f=pd.read_csv(path/'feature_rows.csv.gz',parse_dates=['tanggal','tanggal_target'])
    s=pd.read_csv(path/'samples_all.csv.gz',parse_dates=['tanggal_input_akhir','tanggal_target'])
    return f,s


def fold_tables(samples, fold, cfg):
    if fold=='FINAL':
        tr=samples[samples.tanggal_target<=pd.Timestamp(cfg['development_end'])].copy()
        va=samples[samples.tanggal_target.between(cfg['test_start'],cfg['test_end'])].copy()
    else:
        spec=cfg['folds'][fold]
        tr=samples[samples.tanggal_target<=pd.Timestamp(spec['train_end'])].copy()
        va=samples[samples.tanggal_target.between(spec['val_start'],spec['val_end'])].copy()
    assert len(tr) and len(va) and tr.tanggal_target.max()<va.tanggal_target.min()
    return tr.reset_index(drop=True),va.reset_index(drop=True)


def windows(samples,L=30):
    ids=samples.window_start_row_id.to_numpy(dtype=np.int32)[:,None]+np.arange(L,dtype=np.int32)
    assert np.array_equal(ids[:,-1],samples.anchor_row_id.to_numpy())
    return ids


def fit_fold(frame,samples,fold,cfg=None,write=True):
    cfg=cfg or load_config(); tr,va=fold_tables(samples,fold,cfg)
    all_idx=windows(tr,int(cfg['lookback']));unique=np.unique(all_idx.ravel())
    values=frame.loc[unique,FEATURES].to_numpy(dtype=np.float64)
    assert np.isfinite(values).all(),'Features train nonfinite'
    mu=values.mean(axis=0);sd=values.std(axis=0);sd[sd<1e-12]=1
    scaler={'fold':fold,'train_max_target':str(tr.tanggal_target.max().date()),
            'n_input_unique':len(unique),'features':FEATURES,
            'mean':mu.tolist(),'std':sd.tolist()}
    eps=[];min_floor=float(cfg['epsilon_min'])
    train_f=frame.loc[unique].copy()
    # Non-zero return fallback computed from training input rows only.
    positive_global=np.abs(train_f.loc[train_f.r_t.ne(0),'r_t'].to_numpy(dtype=float))
    global_q=float(np.quantile(positive_global,cfg['epsilon_quantile'])) if len(positive_global) else min_floor
    for commodity in sorted(frame.komoditas.unique()):
        t=train_f[train_f.komoditas.eq(commodity)]
        p=t[t.scale_prev90.gt(0)]
        n_province=int(p.provinsi.nunique())
        n_month=int(p.tanggal.dt.to_period('M').nunique())
        if len(p)>=cfg['epsilon_min_positive_n'] and n_province>=cfg['epsilon_min_provinces'] and n_month>=cfg['epsilon_min_months']:
            proposed=float(np.quantile(p.scale_prev90.to_numpy(),cfg['epsilon_quantile']))
            rule='Q25_positive_MAD_scale'
        else:
            nonzero=np.abs(t.loc[t.r_t.ne(0),'r_t'].to_numpy(dtype=float))
            if len(nonzero)>=cfg['epsilon_min_positive_n']:
                proposed=float(np.quantile(nonzero,cfg['epsilon_quantile']));rule='Q25_nonzero_return_commodity'
            else:
                proposed=global_q;rule='Q25_nonzero_return_global_train'
        eps.append({'fold':fold,'komoditas':commodity,'epsilon':max(min_floor,proposed),
                    'source':rule,'n_positive_MAD':len(p),
                    'n_province_positive_MAD':n_province,'n_month_positive_MAD':n_month,
                    'n_nonzero_return':int(t.r_t.ne(0).sum())})
    eps=pd.DataFrame(eps)
    if write:
        folder=root_path()/'data'/'processed'/'fold_parameters';folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/f'scaler_{fold}.json',scaler)
        eps.to_csv(folder/f'epsilon_{fold}.csv',index=False)
    return scaler,eps


def audit_preflight(frame,samples,fold,cfg=None):
    cfg=cfg or load_config();tr,va=fold_tables(samples,fold,cfg)
    all_series=frame.seri_id.to_numpy()
    all_dates=frame.tanggal.to_numpy(dtype='datetime64[ns]')
    checks=[]
    for split,table in [('train',tr),('validation_or_test',va)]:
        arr=windows(table,int(cfg['lookback']))
        assert np.all(arr>=0) and np.all(arr<len(frame))
        assert np.all(all_series[arr]==table.seri_id.to_numpy()[:,None])
        assert np.array_equal(all_dates[arr[:,-1]],table.tanggal_input_akhir.to_numpy(dtype='datetime64[ns]'))
        assert np.all(all_dates[arr[:,-1]]<table.tanggal_target.to_numpy(dtype='datetime64[ns]'))
        assert np.all(np.diff(all_dates[arr],axis=1)>np.timedelta64(0,'ns'))
        assert np.isfinite(frame.loc[np.unique(arr),FEATURES+['scale_prev90','deviation']].to_numpy(dtype=np.float64)).all()
        checks.append({'fold':fold,'split':split,'n':len(table),'positive_share':float(table.label_h1.mean()),
                       'status':'PASS'})
    assert np.isin(samples.label_h1.unique(),[0,1]).all()
    assert tr.tanggal_target.max()<va.tanggal_target.min()
    assert np.allclose(samples.threshold_h1.to_numpy(),threshold_logreturn(
        samples.mu90_t,samples.sigma90_t,samples.alpha_c,cfg['main_eta_percent']))
    assert np.array_equal(samples.label_h1.to_numpy(),(samples.r_next>samples.threshold_h1).astype('int8'))
    return pd.DataFrame(checks)


def label_sensitivity(samples,cfg=None):
    """Hanya memakai development; alpha sebelumnya dibekukan pada train awal."""
    cfg=cfg or load_config();d=samples[samples.tanggal_target<=pd.Timestamp(cfg['development_end'])].copy()
    rows=[];comm=[]
    for eta in cfg['sensitivity_eta_percent']:
        lbl=(d.r_next>threshold_logreturn(d.mu90_t,d.sigma90_t,d.alpha_c,eta)).astype('int8')
        working=d.assign(lab=lbl)
        for split,g in [('train_initial',working[working.tanggal_target<=pd.Timestamp(cfg['alpha_training_end'])]),
                        ('validation_development',working[working.tanggal_target>pd.Timestamp(cfg['alpha_training_end'])])]:
            by_series=g.groupby(KEY).lab.sum()
            rows.append(dict(eta_percent=eta,split=split,n=len(g),positives=int(g.lab.sum()),
                             prevalence=float(g.lab.mean()),
                             series_zero=int((by_series==0).sum()),
                             series_less_than_5=int((by_series<5).sum())))
            for commodity,grp in g.groupby('komoditas'):
                comm.append(dict(eta_percent=eta,split=split,komoditas=commodity,
                                 n=len(grp),positives=int(grp.lab.sum()),prevalence=float(grp.lab.mean())))
    return pd.DataFrame(rows),pd.DataFrame(comm)
