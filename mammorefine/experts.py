import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn


class LesionReader(nn.Module):
    def __init__(self,local,hidden=3584,width=128):
        super().__init__()
        self.local=local
        self.norm=nn.LayerNorm(hidden)
        self.projection=nn.Linear(hidden,width)
        self.queries=nn.Parameter(torch.randn(2,width)/math.sqrt(width))
        self.evidence_norm=nn.LayerNorm(width)
        self.classifier=nn.Parameter(torch.randn(2,width)/math.sqrt(width))
        self.bias=nn.Parameter(torch.zeros(2))

    def forward(self, tokens):
        return lesions(self, tokens, False)


class ViewReader(LesionReader):
    def __init__(self, hidden=3584, width=128):
        super().__init__(False,hidden,width)
        self.relation=nn.Parameter(torch.randn(2,4,width)/(4*width)**.5)

    def forward(self, tokens):
        return lesions(self, tokens, True)


def lesions(model,tokens,view):
    count = tokens.shape[2]//2
    values = fn.gelu(model.projection(model.norm(tokens.float())))
    if not view:
        local = torch.einsum('bskd,fd->bsfk',model.evidence_norm(values),model.classifier)+model.bias[None,None,:,None]
        weights = torch.einsum('fd,bskd->bsfk',model.queries,values).log_softmax(-1)
        return torch.logsumexp(local+weights,dim=-1)
    values = values.reshape(-1,2,2,count,128)
    weights = torch.einsum('fd,bsvkd->bsvfk',model.queries,values).softmax(-1)
    cc,mlo = model.evidence_norm(torch.einsum('bsvfk,bsvkd->bsvfd',weights,values)).unbind(2)
    joint = torch.stack((cc,mlo,cc*mlo,(cc-mlo).abs()),dim=-2)
    return torch.einsum('bsfrd,frd->bsf',joint,model.relation)+torch.einsum('bsfd,fd->bsf',(cc+mlo)/2,model.classifier)+model.bias


def routing(draft, votes):
    local, cross = votes
    baseline = np.where(local==cross,local,draft)
    masks = np.stack([draft & ~baseline, ~draft & baseline, local ^ cross])
    np.testing.assert_array_equal(masks.sum(0), (draft!=local) | (draft!=cross))
    return baseline,masks
