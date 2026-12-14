"""Inference on an independently calibrated 64x64 observation, no truth inputs."""
import argparse
from common import *

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('observation',help='64x64 calibrated electron-count .npy')
    ap.add_argument('--kernel',help='independently measured, odd square PSF .npy')
    ap.add_argument('--fallback',action='store_true',help='explicitly use simulated middle PSF, unvalidated on real optics')
    ap.add_argument('--output',default='results/restored_signal_e.npy'); a=ap.parse_args()
    if not a.kernel and not a.fallback:ap.error('provide --kernel, or explicitly select --fallback')
    obs=np.load(a.observation).astype(np.float32)
    if obs.shape!=(64,64):ap.error('this model expects a 64x64 crop')
    p=np.load(ROOT/'data/psfs.npz'); k=np.load(a.kernel).astype(np.float32) if a.kernel else p['estimated'][1]
    if k.ndim!=2 or k.shape[0]%2!=1 or k.shape[1]%2!=1 or k.sum()<=0:ap.error('invalid PSF')
    k=np.maximum(k,0); k/=k.sum(); y,s,_=preprocess(obs)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=Unrolled(p['ideal']).to(device); ck=torch.load(ROOT/'weights/full.pt',map_location=device,weights_only=False)
    net.load_state_dict(ck['state_dict']); net.eval()
    with torch.no_grad():z=net(torch.tensor(y[None,None],device=device),torch.tensor(k[None,None],device=device),torch.tensor([s],device=device)).cpu().numpy()[0,0]*100
    np.save(a.output,z); print(a.output,'estimated_noise_e',s*100,'PSF','fallback' if a.fallback else a.kernel)

if __name__=='__main__':main()
