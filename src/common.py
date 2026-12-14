"""Shared simulation/model code. FFT x-update adapted from Galaxy-Deconv (MIT).
All inference inputs: corrected observation, estimated noise and independent PSF.
Truth coordinates/support are used exclusively by training losses/evaluation.
"""
import json, os, random, time, hashlib
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
from scipy.signal import fftconvolve
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'configs/experiment.json').read_text('utf-8'))
def save_json(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False,
        default=lambda v: v.item() if isinstance(v,np.generic) else v.tolist()), 'utf-8')
def seed_all(seed=CFG['seed']):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def pupil_psf(defocus=0., astig=0., osamp=4, radius=10):
    """Fraunhofer PSF, circular pupil; coefficients in waves, 4x oversampled."""
    n=256; yy,xx=np.mgrid[:n,:n]-n//2
    r=np.hypot(xx,yy)/32.; theta=np.arctan2(yy,xx)
    wave=defocus*(2*r*r-1)+astig*r*r*np.cos(2*theta)
    pupil=(r<=1)*np.exp(2j*np.pi*wave)
    psf=np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil))))**2
    # Odd fine grid centered on the optical axis, coarse pixels centered on it.
    q=radius*osamp+osamp//2
    psf=psf[n//2-q:n//2+q,n//2-q:n//2+q]
    # Even fine grid: align optical centre to the central detector pixel, not
    # to one fine subpixel. Symmetrization implements the half-subpixel centre.
    psf=(psf+psf[::-1,::-1])/2
    return (psf/psf.sum()).astype('float32')

def integrate_psf(fine, dy=0., dx=0.):
    o=CFG['oversampling']
    shifted=ndi.shift(fine,(dy*o,dx*o),order=1,mode='constant',prefilter=False)
    n=fine.shape[0]//o
    p=shifted.reshape(n,o,n,o).sum((1,3))
    # Finite detector PSF support; retained flux is recorded in unit checks.
    return p.astype('float32')

def render_stars(coords, fluxes, fine, size=64):
    out=np.zeros((size,size),np.float32)
    for (y,x),f in zip(coords,fluxes):
        iy,ix=int(np.floor(y+.5)),int(np.floor(x+.5))
        p=integrate_psf(fine,y-iy,x-ix); r=p.shape[0]//2
        ya,yb=max(0,iy-r),min(size,iy+r+1); xa,xb=max(0,ix-r),min(size,ix+r+1)
        out[ya:yb,xa:xb] += f*p[ya-iy+r:yb-iy+r,xa-ix+r:xb-ix+r]
    return out

def preprocess(corrected):
    # No clean background/mask/coordinates enter this routine.
    bg=ndi.median_filter(corrected,size=13,mode='reflect')
    residual=(corrected-bg).astype(np.float32)
    hp=corrected-ndi.gaussian_filter(corrected,1.,mode='reflect')
    sigma=float(np.median(np.abs(hp-np.median(hp)))/.67448975/0.8725)
    return residual/100., max(sigma/100.,.005), bg

def otf(k, shape):
    h,w=k.shape[-2:]; p=F.pad(k,(0,shape[-1]-w,0,shape[-2]-h))
    return torch.fft.rfft2(torch.roll(p,(-h//2+1,-w//2+1),(-2,-1)))

def convolve(x,k):
    return torch.fft.irfft2(torch.fft.rfft2(x)*otf(k,x.shape),s=x.shape[-2:])

class Unrolled(nn.Module):
    """4 scaled-ADMM steps, shared residual prior, positivity, ideal-PSF output.
    Reference frequency update: Galaxy-Deconv XUpdateGaussian. Rewritten scaled
    dual, no alpha/subnet/ResUNet; rho is dimensionless positive regularization.
    Images have a 16px guard band; FFT operator is circular (explicit limitation).
    """
    def __init__(self, ideal):
        super().__init__(); c=CFG['channels']; self.steps=CFG['unroll_steps']
        self.prior=nn.Sequential(nn.Conv2d(2,c,3,padding=1),nn.ReLU(),
            nn.Conv2d(c,c,3,padding=1),nn.ReLU(),nn.Conv2d(c,1,3,padding=1))
        nn.init.zeros_(self.prior[-1].weight); nn.init.zeros_(self.prior[-1].bias)
        self.logrho=nn.Parameter(torch.full((self.steps,),-3.))
        self.logtau=nn.Parameter(torch.tensor(.5))
        self.register_buffer('ideal',torch.tensor(ideal)[None,None])
    def forward(self,y,k,sigma):
        H=otf(k,y.shape); Y=torch.fft.rfft2(y); ht=H.conj(); hh=H.abs()**2
        z=torch.relu(y); u=torch.zeros_like(y)
        s=sigma.reshape(-1,1,1,1).expand_as(y)
        for i in range(self.steps):
            rho=F.softplus(self.logrho[i])+1e-4
            x=torch.fft.irfft2((ht*Y+rho*torch.fft.rfft2(z-u))/(hh+rho),s=y.shape[-2:])
            v=x+u
            z=torch.relu(v + self.prior(torch.cat((v,s),1)) - F.softplus(self.logtau)*s)
            u=u+x-z
        return torch.clamp(convolve(z,self.ideal),min=0)

def tensor_batch(d,idx,device='cuda',kernel='k'):
    return [torch.from_numpy(d[n][idx]).to(device) for n in ['y',kernel,'sigma','target','coords','valid']]

def load_data(split):
    d=np.load(ROOT/'data'/f'{split}.npz')
    return {k:d[k] for k in d.files}

def loss_fn(pred,target,coords,valid,variant):
    # Background contributes as well as target; weighted reconstruction avoids
    # the all-zero solution for sparse fields without using truth at inference.
    rec=((pred-target).square()*(1+8*(target>.02))).mean()
    zero=pred.sum()*0.; ec=zero; cent=zero; flux=zero
    b,_,h,w=pred.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=pred.device),torch.arange(w,device=pred.device),indexing='ij')
    union=torch.zeros_like(pred[:,0],dtype=torch.bool)
    denom=valid.sum().clamp_min(1)
    for j in range(coords.shape[1]):
        cy=coords[:,j,0,None,None]; cx=coords[:,j,1,None,None]
        ay=torch.round(cy); ax=torch.round(cx)
        big=((yy-ay).abs()<=8)&((xx-ax).abs()<=8)
        small=((yy-ay).abs()<=1)&((xx-ax).abs()<=1)
        loc=((yy-ay).abs()<=4)&((xx-ax).abs()<=4)
        mask=valid[:,j]
        pp=pred[:,0]; tt=target[:,0]
        ps=(pp*big).sum((1,2)); ts=(tt*big).sum((1,2))
        ec=ec+(((pp*small).sum((1,2))/(ps+1e-5)-(tt*small).sum((1,2))/(ts+1e-5)).square()*mask).sum()/denom
        mass=(pp*loc).sum((1,2))+1e-5
        py=(pp*loc*yy).sum((1,2))/mass; px=(pp*loc*xx).sum((1,2))/mass
        # True pixel-integrated reference moment, not a different output peak.
        tm=(tt*loc).sum((1,2))+1e-5
        ty=(tt*loc*yy).sum((1,2))/tm; tx=(tt*loc*xx).sum((1,2))/tm
        cent=cent+(((py-ty).square()+(px-tx).square())/4*mask).sum()/denom
        flux=flux+(((ps-ts)/(ts+1)).square()*mask).sum()/denom
        union|=big & (mask[:,None,None]>0)
    fp=(pred[:,0]*(~union)).mean()
    weights={'recon':(0,0,0),'full':(.08,.02,.2),'no_ec':(0,.02,.2),
             'no_cent':(.08,0,.2),'no_fp':(.08,.02,0)}[variant]
    total=rec+.015*flux if variant!='recon' else rec
    total=total+weights[0]*ec+weights[1]*cent+weights[2]*fp
    return total,dict(rec=float(rec.detach()),ec=float(ec.detach()),cent=float(cent.detach()),fp=float(fp.detach()))
