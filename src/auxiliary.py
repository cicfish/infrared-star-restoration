import csv
from common import *
from evaluate import predict, detect, write_csv
import cv2

def main():
    seed_all(); rng=np.random.default_rng(CFG['seed']+44)
    cal=np.load(ROOT/'data/calibration.npz'); rows=[]
    for sky in [35,70,140]:
        for noise in CFG['noise_e']:
            observations=cal['gain']*rng.poisson(sky,(48,64,64))+cal['bias']+rng.normal(0,noise,(48,64,64))
            corr=(observations-cal['bhat'])/cal['ghat']
            estimated=np.array([preprocess(c)[1]*100 for c in corr])
            empirical=float(np.std(corr,axis=0,ddof=1).mean())
            rows.append(dict(sky_e=sky,read_noise_e=noise,mad_estimate_e=float(estimated.mean()),
                 repeated_empirical_std_e=empirical,theory_std_e=float(np.sqrt(sky+noise**2)),relative_error=float(estimated.mean()/empirical-1)))
    write_csv(ROOT/'results/noise_validation.csv',rows)
    # Original DN scale remains arbitrary, no real photometric calibration.
    psfs=np.load(ROOT/'data/psfs.npz'); locked=json.loads((ROOT/'configs/locked_evaluation.json').read_text())
    names=(ROOT/'data/raw/test.txt').read_text().split(); data={k:[] for k in ['y','k','sigma','target','coords','valid','meta']}; masks=[]
    for name in names:
        raw=ROOT/'data/raw'; ip=raw/'images'/f'{name}.png'; mp=raw/'masks'/f'{name}_pixels0.png'
        im=cv2.imdecode(np.frombuffer(ip.read_bytes(),np.uint8),0); mask=cv2.imdecode(np.frombuffer(mp.read_bytes(),np.uint8),0)
        if im.shape!=mask.shape or min(im.shape)<64 or not (mask>0).any():continue
        labels,n=ndi.label(mask>0)
        cy,cx=ndi.center_of_mass(mask>0,labels,1)
        top=int(np.clip(round(cy)-32,0,im.shape[0]-64)); left=int(np.clip(round(cx)-32,0,im.shape[1]-64))
        crop=im[top:top+64,left:left+64].astype(np.float32)
        y,s,_=preprocess(crop); masks.append(mask[top:top+64,left:left+64]>0)
        values=dict(y=y[None],k=psfs['estimated'][1][None],sigma=np.float32(s),target=np.zeros((1,64,64),np.float32),
                 coords=np.zeros((2,2),np.float32),valid=np.zeros(2,np.float32),meta=name)
        for k,v in values.items():data[k].append(v)
    data={k:np.array(v) for k,v in data.items()}; outputs={m:predict(data,m,locked) for m in ['observed','smooth','full']}
    metrics=[]
    for method,out in outputs.items():
        for i,(im,mask) in enumerate(zip(out,masks)):
            det=detect(im,data['sigma'][i],locked['thresholds'][method]); allowed=ndi.binary_dilation(mask,iterations=3)
            hit=0; fp=0
            for y,x in det:
                iy,ix=np.clip(np.rint([y,x]).astype(int),0,63)
                if allowed[iy,ix]:hit=1
                else:fp+=1
            metrics.append(dict(method=method,source=str(data['meta'][i]),crop_hit=hit,off_mask_peaks=fp,n_detected=len(det)))
    write_csv(ROOT/'results/real_sirst_auxiliary.csv',metrics)
    np.savez_compressed(ROOT/'results/real_sirst_outputs.npz',**outputs,masks=np.array(masks),inputs=data['y'][:,0])
    source_noise=[]
    for split in ['train','val','test']:
        # Reconstruct proxy original grayscale crop noise estimate, before synthetic scale.
        with open(ROOT/'data/crop_manifest.csv',encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['split']!=split:continue
                ip=ROOT/'data/raw/images'/f"{r['source']}.png"; im=cv2.imdecode(np.frombuffer(ip.read_bytes(),np.uint8),0)
                y,x=int(r['y']),int(r['x']); patch=im[y:y+64,x:x+64].astype(float)
                # Remove a fitted plane, then high-frequency MAD. Texture can bias upward.
                yy,xx=np.mgrid[:64,:64]; X=np.stack([np.ones(4096),yy.ravel(),xx.ravel()],1)
                trend=(X@np.linalg.lstsq(X,patch.ravel(),rcond=None)[0]).reshape(64,64)
                hp=patch-trend-ndi.gaussian_filter(patch-trend,1)
                mad=np.median(np.abs(hp-np.median(hp)))/.67448975/.8725
                source_noise.append(dict(split=split,source=r['source'],background=r['kind'],mad_dn=float(mad)))
    write_csv(ROOT/'results/source_noise.csv',source_noise)
    save_json(ROOT/'results/auxiliary_summary.json',{'noise_validation_max_relative_error':float(max(abs(r['relative_error']) for r in rows)),
        'real_crops':len(masks),'real_metrics':{m:{'crop_hit_rate':float(np.mean([r['crop_hit'] for r in metrics if r['method']==m])),
          'off_mask_peaks_per_crop':float(np.mean([r['off_mask_peaks'] for r in metrics if r['method']==m]))} for m in outputs},
        'limitations':'Real SIRST labels are target support only. Synthetic fallback PSF has no real calibration. Mask-centered crops are a conditional auxiliary check, not full-image detection or recovery truth.'})
    print('AUXILIARY FINISHED',len(masks),flush=True)

if __name__=='__main__':main()
