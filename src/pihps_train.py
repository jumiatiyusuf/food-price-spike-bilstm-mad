"""Validasi fold+seed M1-M4. Checkpoint resume dan log artikel.
PERHATIAN: validation != test; test hanya di notebook 05.
"""
from __future__ import annotations
import copy
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import (average_precision_score,precision_score,recall_score,
  f1_score,matthews_corrcoef,confusion_matrix,roc_auc_score,brier_score_loss)
from .pihps_pipeline import (FEATURES,root_path,load_config,load_prepared,fold_tables,
     fit_fold,windows,write_json,sha256,audit_preflight)
from .pihps_models import PriceBiLSTM


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends,'cudnn'):
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False


def gpu_device():
    if torch.cuda.is_available():return torch.device('cuda')
    if getattr(torch.backends,'mps',None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def guide_transform(frame,variant,epsmap,cfg):
    """Return two channels sign*ln(1+min(|z|,clip)) and ln(1+effective_scale)."""
    if variant not in ['M3','M4']: return None
    scl=frame.scale_prev90.to_numpy(dtype='float64')
    min_floor=float(cfg['epsilon_min'])
    if variant=='M3':
        den=np.maximum(scl,min_floor)
    else:
        if epsmap is None:raise ValueError('M4 memerlukan epsilon train-fold')
        floor=frame.komoditas.map(epsmap).to_numpy(dtype='float64')
        if not np.isfinite(floor).all():raise AssertionError('epsilon missing')
        den=np.maximum(scl,floor)
    z=frame.deviation.to_numpy(dtype='float64')/den
    clip=float(cfg['attention_z_clip'])
    u=np.sign(z)*np.log1p(np.minimum(np.abs(z),clip))
    v=np.log1p(den)
    out=np.stack([u,v],axis=1)
    # Baris awal yang memiliki riwayat tak cukup akan NaN, tetapi tidak pernah masuk window.
    return np.nan_to_num(out,nan=0.0,posinf=0.0,neginf=0.0).astype('float32')


class WindowDataset(Dataset):
    def __init__(self,features,indices,table,guidance=None):
        self.x=features;self.idx=np.asarray(indices,dtype='int32')
        self.guide=guidance
        self.y=table.label_h1.to_numpy(dtype='float32')
        self.p=table.provinsi_id.to_numpy(dtype='int64')
        self.c=table.komoditas_id.to_numpy(dtype='int64')
    def __len__(self):return len(self.y)
    def __getitem__(self,i):
        idx=self.idx[i]
        guide=self.guide[idx] if self.guide is not None else np.zeros((len(idx),2),dtype='float32')
        return (torch.from_numpy(self.x[idx]),torch.tensor(self.p[i]),
                torch.tensor(self.c[i]),torch.from_numpy(guide),torch.tensor(self.y[i]))


class FoldData:
    def __init__(self,frame,samples,fold,variant,cfg):
        self.cfg=cfg;self.fold=fold;self.variant=variant
        self.train,self.val=fold_tables(samples,fold,cfg)
        self.scaler,self.eps=fit_fold(frame,samples,fold,cfg)
        self.epsilon_by_commodity=self.eps.set_index('komoditas').epsilon.to_dict()
        raw=frame[FEATURES].to_numpy(dtype='float64')
        mu=np.array(self.scaler['mean']);sd=np.array(self.scaler['std'])
        self.x=np.nan_to_num((raw-mu)/sd,nan=0.0).astype('float32')
        self.guide=guide_transform(frame,variant,self.epsilon_by_commodity,cfg)
        tr_idx=windows(self.train,cfg['lookback']);val_idx=windows(self.val,cfg['lookback'])
        assert np.isfinite(raw[np.unique(np.concatenate([tr_idx.ravel(),val_idx.ravel()]))]).all()
        assert np.isfinite(self.x[tr_idx]).all() and np.isfinite(self.x[val_idx]).all()
        if self.guide is not None:
            assert np.isfinite(self.guide[tr_idx]).all() and np.isfinite(self.guide[val_idx]).all()
        self.ds_tr=WindowDataset(self.x,tr_idx,self.train,self.guide)
        self.ds_val=WindowDataset(self.x,val_idx,self.val,self.guide)


def make_model(variant,frame,cfg):
    c=cfg['train']
    return PriceBiLSTM(variant,n_features=len(FEATURES),
          n_provinces=int(frame.provinsi_id.max()),n_commodities=int(frame.komoditas_id.max()),
          hidden=int(c['hidden_size']),n_layers=int(c['n_layers']),
          dropout=float(c['dropout']),attention_dim=int(c['attention_dim']))


def metric_report(y,p,threshold=0.5):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    assert len(y)==len(p) and np.isfinite(p).all()
    b=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,b,labels=[0,1]).ravel()
    return {'n':int(len(y)),'positive_n':int(y.sum()),'positive_prevalence':float(y.mean()),
        'ap':float(average_precision_score(y,p)) if len(np.unique(y))>1 else None,
        'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))>1 else None,
        'precision':float(precision_score(y,b,zero_division=0)),
        'recall':float(recall_score(y,b,zero_division=0)),
        'f1':float(f1_score(y,b,zero_division=0)),
        'mcc':float(matthews_corrcoef(y,b)),
        'brier':float(brier_score_loss(y,p)),
        'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'threshold':float(threshold)}


def evaluate(model,dataloader,device):
    model.eval();loss_sum=0;n=0;preds=[];truth=[]
    with torch.no_grad():
        for x,p,c,g,y in dataloader:
            x=x.to(device);p=p.to(device);c=c.to(device);g=g.to(device);y=y.to(device)
            logits=model(x,p,c,g)
            loss_sum+=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='sum').item()
            n+=len(y);preds.append(torch.sigmoid(logits).cpu().numpy());truth.append(y.cpu().numpy())
    return loss_sum/n,np.concatenate(truth),np.concatenate(preds)


def training_run(model_name,fold,seed,smoke=False,force=False):
    cfg=load_config();root=root_path();out=root/'outputs'/('smoke' if smoke else 'development')
    run=out/'runs'/f'{model_name}_{fold}_seed{seed}'
    run.mkdir(parents=True,exist_ok=True)
    current_hash=sha256(root/'config.json')
    existing_conf=run/'run_config.json'
    if existing_conf.exists():
        old=json.loads(existing_conf.read_text())
        if old.get('config_sha256')!=current_hash and not force:
            raise RuntimeError('CONFIG BERUBAH sejak run sebelumnya: jangan campur hasil konfigurasi berbeda')
    finished=run/'metrics.json'
    if finished.exists() and not force:
        prior=json.loads(finished.read_text())
        if prior.get('mode')==('smoke' if smoke else 'development'):
            print('Skip completed:',run);return prior
    frame,samples=load_prepared()
    metadata=json.loads((root/'data'/'processed'/'metadata.json').read_text())
    if metadata['label_eta_pct']!=cfg['main_eta_percent']:
        raise RuntimeError('Label dataset tidak sinkron dengan config.json: jalankan ulang preprocessing')
    audit_preflight(frame,samples,fold,cfg)
    seed_all(int(seed))
    thread=int(cfg['train']['cpu_threads'])
    if thread>0:torch.set_num_threads(thread)
    device=gpu_device()
    fd=FoldData(frame,samples,fold,model_name,cfg)
    tr=fd.ds_tr;va=fd.ds_val
    if smoke:
        rng=np.random.default_rng(int(seed));a=rng.choice(len(tr),min(256,len(tr)),replace=False)
        b=rng.choice(len(va),min(128,len(va)),replace=False)
        tr=torch.utils.data.Subset(tr,a.tolist());va=torch.utils.data.Subset(va,b.tolist())
    c=cfg['train'];batch=int(c['batch_size']);ev_batch=int(c['eval_batch_size'])
    val_loader=DataLoader(va,batch_size=ev_batch,shuffle=False,num_workers=0)
    model=make_model(model_name,frame,cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    # weighted BCE from true train partition (never val/test); cap prevents extremely unbalanced gradient
    npos=int(fd.train.label_h1.sum());nneg=len(fd.train)-npos
    pos_weight=torch.tensor(max(1,nneg)/max(1,npos),device=device,dtype=torch.float32)
    criterion=nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_bce=float('inf');best_epoch=0;stale=0;history=[];start=1
    latest=run/'checkpoint_latest.pt';best=run/'checkpoint_best.pt'
    max_epochs=1 if smoke else int(c['max_epochs'])
    if latest.exists() and not force:
        ck=torch.load(latest,map_location=device,weights_only=False)
        assert ck['fold']==fold and ck['model_name']==model_name and ck['seed']==seed
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        best_bce=ck['best_bce'];best_epoch=ck['best_epoch'];stale=ck['stale']
        history=ck['history'];start=ck['epoch']+1
        torch.set_rng_state(ck['torch_rng'])
        if device.type=='cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
        print('Resume',run,'epoch',start)
    write_json(run/'run_config.json',{'model':model_name,'fold':fold,'seed':seed,'mode':'smoke' if smoke else 'development',
        'config':cfg,'config_sha256':current_hash,'device':str(device),'train_target_end':str(fd.train.tanggal_target.max().date()),
        'validation_target_start':str(fd.val.tanggal_target.min().date()),
        'n_train':len(fd.train),'n_val':len(fd.val),
        'source_sha256':json.loads((root/'data/processed/metadata.json').read_text())['raw_sha256']})
    for ep in range(start,max_epochs+1):
        t0=time.time();model.train();train_sum=0;seen=0
        # Seed per epoch makes data order reproducible on resume
        gen=torch.Generator().manual_seed(int(seed)*10000+ep)
        train_loader=DataLoader(tr,batch_size=batch,shuffle=True,generator=gen,num_workers=0,
                                pin_memory=device.type=='cuda')
        for x,p,co,g,y in train_loader:
            x=x.to(device);p=p.to(device);co=co.to(device);g=g.to(device);y=y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x,p,co,g)
            loss=criterion(logits,y)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip']);optimizer.step()
            train_sum+=loss.item()*len(y);seen+=len(y)
        vb,yy,pp=evaluate(model,val_loader,device)
        ap=float(average_precision_score(yy,pp)) if np.unique(yy).size==2 else float('nan')
        changed=vb<best_bce-c['min_delta']
        if changed:
            best_bce=vb;best_epoch=ep;stale=0
            torch.save({'model':copy.deepcopy(model.state_dict()),'epoch':ep,'fold':fold,
                        'model_name':model_name,'seed':seed,'scaler':fd.scaler,
                        'epsilon':fd.epsilon_by_commodity,'config':cfg},best)
        else:stale+=1
        history.append({'epoch':ep,'train_weighted_bce':train_sum/seen,'val_unweighted_bce':vb,
                        'val_ap':ap,'best_epoch':best_epoch,'seconds':time.time()-t0})
        pd.DataFrame(history).to_csv(run/'history.csv',index=False)
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                    'epoch':ep,'best_epoch':best_epoch,'best_bce':best_bce,
                    'stale':stale,'history':history,'seed':seed,'fold':fold,
                    'model_name':model_name,'torch_rng':torch.get_rng_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None},latest)
        print(f'{model_name}/{fold}/seed{seed} epoch {ep}/{max_epochs} '
              f'train={train_sum/seen:.4f} valBCE={vb:.4f} AP={ap:.4f} '
              f'best={best_epoch} ({time.time()-t0:.1f}s)',flush=True)
        if stale>=int(c['patience']):break
    if not best.exists():raise RuntimeError('Best checkpoint tidak ada')
    ck=torch.load(best,map_location=device,weights_only=False)
    model.load_state_dict(ck['model'])
    final_bce, y, p=evaluate(model,val_loader,device)
    m=metric_report(y,p,c['classification_threshold'])
    m.update(model=model_name,fold=fold,seed=int(seed),mode='smoke' if smoke else 'development',
             status='completed',best_epoch=best_epoch,n_epochs_run=len(history),
             val_bce=float(final_bce),n_train=len(fd.train),n_validation=len(fd.val))
    write_json(finished,m)
    if not smoke:
        pred=fd.val[['seri_id','provinsi','komoditas','tanggal_input_akhir',
                      'tanggal_target','label_h1','anchor_row_id']].copy()
        pred['probability']=p
        pred.to_csv(run/'validation_predictions.csv.gz',index=False,compression='gzip')
    return m


def run_grid(models=None,folds=None,seeds=None,smoke=False):
    cfg=load_config()
    models=models or cfg['models'];folds=folds or list(cfg['folds']);seeds=seeds or cfg['seeds']
    results=[]
    for m in models:
        for f in folds:
            for sd in seeds:
                results.append(training_run(m,f,sd,smoke=smoke))
    return pd.DataFrame(results)
