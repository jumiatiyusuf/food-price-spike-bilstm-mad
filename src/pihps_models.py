"""M1 BiLSTM; M2 Temporal Attention; M3 MAD-guided; M4 MAD+Volatility Floor.
Semua berbagi encoder BiLSTM dan head identik, label target sama.
"""
import torch
from torch import nn


class PriceBiLSTM(nn.Module):
    def __init__(self, variant, n_features=17, n_provinces=34, n_commodities=10,
                 hidden=64, n_layers=2, dropout=.30, attention_dim=64):
        super().__init__()
        if variant not in {'M1','M2','M3','M4'}:raise ValueError(variant)
        self.variant=variant
        self.emb_p=nn.Embedding(n_provinces+1,8,padding_idx=0)
        self.emb_c=nn.Embedding(n_commodities+1,4,padding_idx=0)
        self.lstm=nn.LSTM(n_features+12,hidden,num_layers=n_layers,batch_first=True,
                          bidirectional=True,dropout=dropout if n_layers>1 else 0)
        if variant!='M1':
            self.attn_h=nn.Linear(2*hidden,attention_dim)
            self.attn_a=nn.Linear(attention_dim,1,bias=False)
            if variant in {'M3','M4'}:
                self.attn_guide=nn.Linear(2,attention_dim,bias=False)
        self.head=nn.Sequential(nn.Linear(2*hidden,64),nn.ReLU(),
                                nn.Dropout(dropout),nn.Linear(64,1))

    def forward(self,x,province,commodity,guide=None,return_weights=False):
        assert x.ndim==3
        seq=x.shape[1]
        p=self.emb_p(province).unsqueeze(1).expand(-1,seq,-1)
        c=self.emb_c(commodity).unsqueeze(1).expand(-1,seq,-1)
        inp=torch.cat((x,p,c),dim=-1)
        out,(h_n,_) = self.lstm(inp)
        weights=None
        if self.variant=='M1':
            # h_n[-2] dan [-1] = final state forward/backward lapisan TERAKHIR
            context=torch.cat((h_n[-2],h_n[-1]),dim=-1)
        else:
            score=self.attn_h(out)
            if self.variant in {'M3','M4'}:
                if guide is None or guide.shape[:2]!=x.shape[:2] or guide.shape[-1]!=2:
                    raise ValueError('M3/M4 mensyaratkan guidance tensor (B, lookback, 2)')
                score=score+self.attn_guide(guide)
            weights=torch.softmax(self.attn_a(torch.tanh(score)).squeeze(-1),dim=1)
            context=(out*weights.unsqueeze(-1)).sum(dim=1)
        logits=self.head(context).squeeze(-1)
        return (logits,weights) if return_weights else logits
