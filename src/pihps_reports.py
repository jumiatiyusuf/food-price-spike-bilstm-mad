"""Pelaporan hasil development saja, paired comparisons, dan grafik siap artikel."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,precision_recall_curve,confusion_matrix
from .pihps_pipeline import root_path,load_config,load_prepared,label_sensitivity


def validation_summary():
    cfg=load_config();base=root_path()/'outputs'/'development'; base.mkdir(parents=True,exist_ok=True)
    expected=[(m,f,int(seed)) for m in cfg['models'] for f in cfg['folds'] for seed in cfg['seeds']]
    records=[]
    for m,f,s in expected:
        fp=base/'runs'/f'{m}_{f}_seed{s}'/'metrics.json'
        if fp.exists():
            v=json.loads(fp.read_text());assert v['mode']=='development'
            records.append(v)
        else:records.append({'model':m,'fold':f,'seed':s,'status':'pending'})
    runs=pd.DataFrame(records).sort_values(['model','fold','seed'])
    runs.to_csv(base/'table_runs_all.csv',index=False)
    done=runs[runs.status.eq('completed')].copy()
    group_keys=['model','fold']; metrics=['ap','f1','precision','recall','mcc','roc_auc','val_bce']
    if len(done):
        summary=done.groupby(group_keys)[metrics].agg(['count','mean','std'])
        summary.columns=['_'.join(x) for x in summary.columns.to_flat_index()]
        summary.reset_index().to_csv(base/'table_metrics_by_fold.csv',index=False)
        overall=done.groupby('model')[metrics].agg(['count','mean','std'])
        overall.columns=['_'.join(x) for x in overall.columns.to_flat_index()]
        overall.reset_index().to_csv(base/'table_metrics_by_model.csv',index=False)
        # Model/fold/seed paired: never compare validation targets without matching labels
        piv=done.pivot_table(index=['fold','seed'],columns='model',values='ap')
        differences=[]
        for a,b in [('M1','M2'),('M2','M3'),('M3','M4'),('M1','M4')]:
            if a in piv and b in piv:
                subset=piv[[a,b]].dropna()
                for (fold,seed), row in subset.iterrows():
                    differences.append({'fold':fold,'seed':seed,'baseline':a,'challenger':b,
                                        'AP_baseline':row[a],'AP_challenger':row[b],
                                        'delta_AP':row[b]-row[a]})
        pd.DataFrame(differences).to_csv(base/'table_paired_delta_AP.csv',index=False)
    print(f'Runs selesai {len(done)}/{len(expected)}. Belum selesai: {len(expected)-len(done)}')
    return runs,done


def plot_eda():
    cfg=load_config();root=root_path();out=root/'outputs'/'figures';out.mkdir(parents=True,exist_ok=True)
    f,s=load_prepared()
    d=s[s.tanggal_target<=pd.Timestamp(cfg['development_end'])]
    mad=f[f.tanggal<=pd.Timestamp(cfg['development_end'])].copy()
    mad=mad[mad.mad_prev90.notna()]
    mad_stat=mad.groupby('komoditas').agg(n=('mad_prev90','size'),n_zero=('mad_prev90',lambda x:int(x.eq(0).sum())))
    mad_stat['pct_mad_zero']=100*mad_stat.n_zero/mad_stat.n
    mad_stat.to_csv(out/'table_mad_zero_by_commodity.csv')
    label=d.groupby('komoditas').agg(samples=('label_h1','size'),positives=('label_h1','sum'))
    label['pct_positive']=100*label.positives/label.samples
    label.to_csv(out/'table_labels_by_commodity_development.csv')
    for table,col,title,file in [
      (mad_stat,'pct_mad_zero','MAD = 0 per komoditas (development)','fig_mad_zero.png'),
      (label,'pct_positive','Prevalensi label positif H+1 (development)','fig_positive_labels.png')]:
        a=table.sort_values(col)
        fig,ax=plt.subplots(figsize=(9,5.2))
        ax.barh(a.index,a[col].to_numpy())
        ax.set_xlabel('Persentase (%)');ax.set_title(title)
        fig.tight_layout();fig.savefig(out/file,dpi=180);plt.close(fig)
    sensitivity,com=label_sensitivity(s,cfg)
    sensitivity.to_csv(out/'table_label_sensitivity.csv',index=False)
    com.to_csv(out/'table_label_sensitivity_commodity.csv',index=False)
    print('Grafik EDA dan tabel sensitivitas di',out)
    return mad_stat,label


def plot_training_and_pr(model='M1',fold='F1',seed=42):
    root=root_path();run=root/'outputs'/'development'/'runs'/f'{model}_{fold}_seed{seed}'
    if not (run/'history.csv').exists():
        print('Belum ada training run:',run);return
    history=pd.read_csv(run/'history.csv')
    figs=root/'outputs'/'figures';figs.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,4.8))
    ax.plot(history.epoch,history.val_unweighted_bce,label='Validation BCE (unweighted)')
    ax.set_xlabel('Epoch');ax.set_ylabel('Validation BCE');ax.legend()
    fig.tight_layout();fig.savefig(figs/f'{model}_{fold}_seed{seed}_validation_loss.png',dpi=180);plt.close(fig)
    pred_path=run/'validation_predictions.csv.gz'
    if pred_path.exists():
        pr=pd.read_csv(pred_path)
        prec,rec,_=precision_recall_curve(pr.label_h1,pr.probability)
        fig,ax=plt.subplots(figsize=(6.5,5))
        ax.plot(rec,prec,label='AP = %.4f'%average_precision_score(pr.label_h1,pr.probability))
        ax.axhline(pr.label_h1.mean(),linestyle='--',label='Prevalensi positif')
        ax.set_xlabel('Recall');ax.set_ylabel('Precision');ax.set_title('Precision–Recall Curve')
        ax.legend();fig.tight_layout()
        fig.savefig(figs/f'{model}_{fold}_seed{seed}_PR_curve.png',dpi=180);plt.close(fig)
    return run


def article_manifest():
    root=root_path();cfg=load_config()
    meta=json.loads((root/'data'/'processed'/'metadata.json').read_text())
    docs=root/'docs';docs.mkdir(parents=True,exist_ok=True)
    lines=[
       '# Catatan metode dan reproduksibilitas (otomatis)',
       '', '## Dataset dan definisi target',
       f"- Sumber: `{cfg['source_file']}` (SHA256 `{meta['raw_sha256']}`).",
       f"- Data utama: {'Senin–Jumat' if cfg['weekday_only'] else 'semua tanggal'}, tidak menginterpolasi harga.",
       f"- Jumlah seri: {meta['n_series']}; sampel berlabel: {meta['n_samples']}; lookback: {cfg['lookback']} observasi.",
       '- H+1 adalah pengamatan hari kerja berikutnya, bukan esok kalender.',
       f"- Label: `r_next > max(0, mu90 + alpha_c*sigma90, 100*ln(1+{cfg['main_eta_percent']}/100))`.",
       f"- Alpha: train awal sampai {cfg['alpha_training_end']}; grid {cfg['alpha_grid']} (target prevalensi kalibrasi {cfg['alpha_target_positive']}).",
       '- MAD: median(|return historis - median historis|) dari 90 return sebelum titik input, skala 1.4826*MAD.',
       '- Epsilon: Q25 MAD positif per komoditas dari input TRAIN fold; fallback return nonnol atau global TRAIN.',
       '', '## Model, validasi, dan pelaporan',
       '- M1: 2-layer BiLSTM; M2: attention; M3: MAD-guided attention; M4: M3 + epsilon volatility floor.',
       '- BiLSTM baseline adalah adaptasi arsitektur Handrian et al. (2026), bukan replikasi protokol horizon 14 hari.',
       f"- Pembagian pengembangan sampai {cfg['development_end']}; test mulai {cfg['test_start']}.",
       '- Setiap fold mempunyai scaler training sendiri. AP adalah metrik utama (average_precision_score).',
       '- Hasil dari smoke test tidak boleh dilaporkan sebagai hasil penelitian.',
       '- Nilai ambang 0.5% dan epsilon merupakan keputusan operasional dengan keterbatasan validitas eksternal.',
       '', '## Potensi keterbatasan',
       '- Pola harga berulang dapat berasal dari harga stabil maupun carry-forward; data sumber perlu diverifikasi.',
       '- Label adaptif adalah aturan statistik, belum diverifikasi dengan peristiwa ekonomi independen.',
       '- Sampel waktu/provinsi saling bergantung; lima seed bukan replikasi independen pada dataset baru.',
    ]
    (docs/'METODE_OTOMATIS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Metode otomatis:',docs/'METODE_OTOMATIS.md')
