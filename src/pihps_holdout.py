"""FINAL HOLDOUT — disengaja dipisah. Hanya jalankan setelah 80 run development selesai.
Jangan tuning dari test. M1-M4 dilatih dengan seluruh development dan jumlah epoch
berdasarkan epoch terbaik (median empat fold untuk model dan seed yang sama).
"""
import json
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from .pihps_pipeline import root_path,load_config,load_prepared,write_json,sha256,audit_preflight
from .pihps_train import FoldData,make_model,seed_all,gpu_device,evaluate,metric_report


def validate_development_complete():
    cfg=load_config();out=root_path()/'outputs'/'development'/'runs'
    missing=[]; epochs={}
    actual_hash=sha256(root_path()/'config.json')
    for model in cfg['models']:
        for seed in cfg['seeds']:
            best=[]
            for fold in cfg['folds']:
                fp=out/f'{model}_{fold}_seed{seed}'/'metrics.json'
                if not fp.exists():missing.append(f'{model}/{fold}/{seed}');continue
                config_file=out/f'{model}_{fold}_seed{seed}'/'run_config.json'
                if not config_file.exists() or json.loads(config_file.read_text()).get('config_sha256')!=actual_hash:
                    missing.append(f'{model}/{fold}/{seed}:config_sha_mismatch');continue
                m=json.loads(fp.read_text())
                if m.get('status')!='completed' or m.get('mode')!='development':
                    missing.append(f'{model}/{fold}/{seed}:status');continue
                best.append(int(m['best_epoch']))
            if len(best)==len(cfg['folds']):
                epochs[(model,int(seed))]=int(np.clip(round(float(np.median(best))),1,cfg['train']['max_epochs']))
    if missing:
        raise RuntimeError('Holdout DITUTUP sampai semua 80 run development selesai. Belum lengkap: '+', '.join(missing[:12]))
    return epochs


def final_test(confirm=False):
    if not confirm:
        raise RuntimeError('Untuk membuka evaluasi final, tulis CONFIRM_FINAL_TEST=True pada notebook 05 setelah validasi selesai.')
    cfg=load_config();root=root_path(); epochs=validate_development_complete()
    out=root/'outputs'/'holdout';out.mkdir(parents=True,exist_ok=True)
    confighash=sha256(root/'config.json')
    lockpath=out/'experiment_lock.json'
    lock={'config_sha256':confighash,'selected_epochs':{f'{m}_seed{s}':k for (m,s),k in epochs.items()},
          'selection_basis':'median best validation epoch across 4 folds; determined before holdout',
          'classification_threshold':cfg['train']['classification_threshold']}
    if lockpath.exists():
        previous=json.loads(lockpath.read_text())
        if previous!=lock:raise RuntimeError('Konfigurasi lock berubah; jangan menyesuaikan protokol setelah test dibuka.')
    else:write_json(lockpath,lock)
    frame,samples=load_prepared()
    audit_preflight(frame,samples,'FINAL',cfg)
    device=gpu_device();torch.set_num_threads(int(cfg['train']['cpu_threads']))
    final_records=[]
    for model_name in cfg['models']:
        for seed in cfg['seeds']:
            run=out/'runs'/f'{model_name}_seed{seed}';run.mkdir(parents=True,exist_ok=True)
            meta=run/'metrics.json'
            if meta.exists():
                final_records.append(json.loads(meta.read_text()));continue
            seed_all(seed)
            fd=FoldData(frame,samples,'FINAL',model_name,cfg)
            model=make_model(model_name,frame,cfg).to(device)
            c=cfg['train']
            opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
            pos=int(fd.train.label_h1.sum());neg=len(fd.train)-pos
            loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(max(1,neg)/max(1,pos),device=device,dtype=torch.float32))
            epmax=epochs[(model_name,int(seed))]
            for ep in range(1,epmax+1):
                gen=torch.Generator().manual_seed(seed*10000+ep)
                loader=DataLoader(fd.ds_tr,batch_size=c['batch_size'],shuffle=True,generator=gen,
                                  num_workers=0,pin_memory=device.type=='cuda')
                model.train();t_loss=0;n=0
                for x,p,comm,g,y in loader:
                    x=x.to(device);p=p.to(device);comm=comm.to(device);g=g.to(device);y=y.to(device)
                    opt.zero_grad(set_to_none=True)
                    logits=model(x,p,comm,g)
                    loss=loss_fn(logits,y);loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip']);opt.step()
                    t_loss+=loss.item()*len(y);n+=len(y)
                print(f'FINAL {model_name} seed{seed} epoch {ep}/{epmax} loss={t_loss/n:.4f}',flush=True)
            loader=DataLoader(fd.ds_val,batch_size=c['eval_batch_size'],shuffle=False,num_workers=0)
            unweighted_bce,y,p=evaluate(model,loader,device)
            result=metric_report(y,p,threshold=c['classification_threshold'])
            result.update(model=model_name,seed=int(seed),training_epochs=int(epmax),
                          n_train=len(fd.train),n_test=len(fd.val),test_bce=float(unweighted_bce),
                          mode='holdout',status='completed')
            write_json(meta,result)
            pred=fd.val[['seri_id','provinsi','komoditas','tanggal_input_akhir','tanggal_target','label_h1','anchor_row_id']].copy()
            pred['probability']=p
            pred.to_csv(run/'test_predictions.csv.gz',index=False,compression='gzip')
            torch.save({'model':copy.deepcopy(model.state_dict()),'model_name':model_name,'seed':seed,
                        'training_epochs':epmax,'scaler':fd.scaler,'epsilon':fd.epsilon_by_commodity,
                        'config_sha256':confighash},run/'checkpoint_final.pt')
            final_records.append(result)
    tab=pd.DataFrame(final_records).sort_values(['model','seed'])
    tab.to_csv(out/'table_holdout_runs.csv',index=False)
    metrics=['ap','f1','precision','recall','mcc','roc_auc','brier']
    tab.groupby('model')[metrics].agg(['mean','std']).to_csv(out/'table_holdout_models.csv')
    by_commodity=[]
    for row in tab.itertuples():
        fp=out/'runs'/f'{row.model}_seed{row.seed}'/'test_predictions.csv.gz'
        a=pd.read_csv(fp)
        for commodity,g in a.groupby('komoditas'):
            if g.label_h1.nunique()==2:
                ap=float(__import__('sklearn.metrics',fromlist=['average_precision_score']).average_precision_score(g.label_h1,g.probability))
            else:ap=float('nan')
            by_commodity.append({'model':row.model,'seed':row.seed,'commodity':commodity,
                                 'n':len(g),'n_positive':int(g.label_h1.sum()),'ap':ap})
    pd.DataFrame(by_commodity).to_csv(out/'table_holdout_by_commodity.csv',index=False)
    print('Holdout selesai. Angka test tidak dipakai untuk mengubah model.',out)
    return tab
