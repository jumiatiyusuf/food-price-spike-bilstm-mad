"""Pemeriksaan sebelum eksperimen penuh. Jalankan: python -m src.selftest."""
import numpy as np
from .pihps_pipeline import (load_config,load_prepared,mad_previous,threshold_logreturn,
                             audit_preflight,fit_fold,windows,FEATURES)
from .pihps_train import FoldData,make_model
import torch


def run_all():
    cfg=load_config();a=np.arange(1.,103.)
    median,mad=mad_previous(a,90)
    assert np.isnan(median[:90]).all()
    assert np.isclose(median[90],np.median(a[:90]))
    b=a.copy();b[90]=1e20
    mb,db=mad_previous(b,90)
    assert np.isclose(median[90],mb[90]) and np.isclose(mad[90],db[90]),'MAD memakai return saat ini!'
    assert threshold_logreturn(0,0,0.5,0.5)>0
    frame,samples=load_prepared()
    assert len(FEATURES)==17
    assert (samples.tanggal_target>samples.tanggal_input_akhir).all()
    assert samples.tanggal_target.max() > np.datetime64(cfg['development_end'])
    for fold in cfg['folds']:
        tab=audit_preflight(frame,samples,fold,cfg)
        assert (tab.status=='PASS').all()
        scaler,eps=fit_fold(frame,samples,fold,cfg)
        assert all(eps.epsilon.gt(0))
        print(fold,': lulus, train mean fitur pertama',round(scaler['mean'][0],6))
    fd=FoldData(frame,samples,'F1','M4',cfg)
    batch=torch.utils.data.DataLoader(fd.ds_tr,batch_size=3).__iter__().__next__()
    x,p,c,g,y=batch
    assert x.shape==(3,30,17) and g.shape==(3,30,2)
    for model_id in cfg['models']:
        torch.manual_seed(1)
        model=make_model(model_id,frame,cfg)
        z,w=model(x,p,c,g,return_weights=True)
        assert z.shape==(3,) and torch.isfinite(z).all()
        if model_id!='M1':
            assert w.shape==(3,30) and torch.allclose(w.sum(dim=1),torch.ones(3),atol=1e-5)
        print(model_id,'forward PASS')
    print('SEMUA PEMERIKSAAN LULUS. Tidak ada test digunakan untuk melatih atau memilih parameter.')

if __name__=='__main__':run_all()
