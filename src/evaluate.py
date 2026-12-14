"""Locked detection/metrics. Validation is the only tuning set.
EC windows centre on truth solely for evaluation. Detections use image alone.
SNR conservative denominator=max(output-ring std,input-ring std), with all
nonpositive/zero-variance cases invalid and counted as not reaching 15 dB.
"""
import csv, itertools
from scipy.optimize import linear_sum_assignment
from skimage.restoration import richardson_lucy
from common import *

METHODS=['observed','smooth','wiener','rl','recon','no_ec','no_cent','no_fp','full']

def predict(d,method,params):
    if method in ['recon','no_ec','no_cent','no_fp','full'] or method.startswith('full_'):
        p=np.load(ROOT/'data/psfs.npz'); net=Unrolled(p['ideal']).cuda()
        ck=torch.load(ROOT/'weights'/f"{method if method in METHODS else 'full'}.pt",map_location='cuda',weights_only=False)
        net.load_state_dict(ck['state_dict']); net.eval(); outputs=[]
        ks=d['k'].copy(); yy=d['y']
        if method=='full_true':
            ks=np.stack([p['true'][json.loads(m)['psf']][None] for m in d['meta']])
        if method=='full_mismatch':
            ks=np.stack([p['estimated'][(json.loads(m)['psf']+1)%3][None] for m in d['meta']])
        if method=='full_uncalibrated': yy=d['raw_y']
        with torch.no_grad():
            for i in range(0,len(yy),64):
                z=net(torch.tensor(yy[i:i+64],device='cuda'),torch.tensor(ks[i:i+64],device='cuda'),torch.tensor(d['sigma'][i:i+64],device='cuda'))
                outputs.append(z.cpu().numpy())
        return np.concatenate(outputs)[:,0]
    p=np.load(ROOT/'data/psfs.npz'); out=[]
    for y,k in zip(d['y'][:,0],d['k'][:,0]):
        if method=='observed': z=y
        elif method=='smooth': z=ndi.gaussian_filter(y,.7)
        elif method=='wiener':
            H=otf(torch.tensor(k)[None,None],y.shape)[0,0].numpy(); Y=np.fft.rfft2(y)
            z=np.fft.irfft2(H.conj()*Y/(np.abs(H)**2+params['wiener_balance']),s=y.shape).real
            z=fftconvolve(np.maximum(z,0),p['ideal'],mode='same')
        elif method=='rl':
            z=richardson_lucy(np.maximum(y,0),k,num_iter=params['rl_iterations'],clip=False)
            z=fftconvolve(z,p['ideal'],mode='same')
        out.append(z.astype(np.float32))
    return np.stack(out)

def detect(im,sigma,q):
    maxima=(im==ndi.maximum_filter(im,size=5,mode='constant'))&(im>max(q*sigma,.025))
    maxima[:12]=False; maxima[-12:]=False; maxima[:,:12]=False; maxima[:,-12:]=False
    peaks=np.argwhere(maxima)
    coords=[]
    for y,x in peaks:
        win=im[y-3:y+4,x-3:x+4]; base=np.median(np.r_[win[0],win[-1],win[1:-1,0],win[1:-1,-1]])
        w=np.maximum(win-base,0); yy,xx=np.mgrid[y-3:y+4,x-3:x+4]
        if w.sum()>0: coords.append([(w*yy).sum()/w.sum(),(w*xx).sum()/w.sum()])
    return np.array(coords).reshape(-1,2)

def match(det,coords):
    if len(det)==0 or len(coords)==0:return []
    dist=np.linalg.norm(det[:,None]-coords[None],axis=2)
    cost=dist.copy(); cost[cost>CFG['match_radius_px']]=1e6
    a,b=linear_sum_assignment(cost)
    return [(int(i),int(j),float(dist[i,j])) for i,j in zip(a,b) if dist[i,j]<=CFG['match_radius_px']]

def detector_score(d,out,q):
    tp=fp=ng=0
    for im,s,c,v in zip(out,d['sigma'],d['coords'],d['valid']):
        c=c[v>0]; det=detect(im,s,q); m=match(det,c)
        tp+=len(m); fp+=len(det)-len(m); ng+=len(c)
    return dict(tp=tp,fp=fp,gt=ng,f1=2*tp/max(tp+fp+ng,1))

def ring(im,coord,allcoords):
    yy,xx=np.mgrid[:im.shape[0],:im.shape[1]]
    y,x=coord; rr=(yy-y)**2+(xx-x)**2; mask=(rr>=100)&(rr<=169)
    for cy,cx in allcoords:
        if abs(cy-y)+abs(cx-x)>1e-4:mask&=((yy-cy)**2+(xx-cx)**2>81)
    return im[mask]

def per_star(im,ref,input_im,c,allc,flux):
    y,x=np.floor(c+.5).astype(int)
    r=ring(im,c,allc); ir=ring(input_im,c,allc)
    bg=float(np.mean(r)); ibg=float(np.mean(ir)); std=float(np.std(r,ddof=1)); istd=float(np.std(ir,ddof=1))
    # Same annulus, same nonnegative background-subtracted convention, fixed windows.
    a=np.maximum(im[y-8:y+9,x-8:x+9]-bg,0)
    t=ref[y-8:y+9,x-8:x+9]; total=float(a.sum()); rt=float(t.sum())
    ec3=float(a[7:10,7:10].sum()/total) if total>1e-8 else None
    ec5=float(a[6:11,6:11].sum()/total) if total>1e-8 else None
    ec_ref=float(t[7:10,7:10].sum()/rt)
    peak=float(im[y-1:y+2,x-1:x+2].max()-bg)
    denom=max(std,istd)
    snr=float(20*np.log10(peak/denom)) if peak>0 and denom>1e-8 else None
    native_snr=float(20*np.log10(peak/std)) if peak>0 and std>1e-8 else None
    return dict(ec3=ec3,ec5=ec5,ec_ref=ec_ref,ec_abs_error=abs(ec3-ec_ref) if ec3 is not None else None,
       energy_valid=int(total>1e-8),flux_error=(total-rt)/rt,flux_abs_error=abs(total-rt)/rt,
       snr_db=snr,native_snr_db=native_snr,snr15=int(snr is not None and snr>=15),snr_valid=int(snr is not None),
       output_ring_std=std,input_ring_std=istd)

def evaluate(d,outputs,locked,tag):
    samples=[]; stars=[]; positions=[]
    for method,out in outputs.items():
        q=locked['thresholds'].get(method,locked['thresholds']['full'])
        for i,(im,sig,c,v) in enumerate(zip(out,d['sigma'],d['coords'],d['valid'])):
            m=json.loads(d['meta'][i]); c=c[v>0]; det=detect(im,sig,q); pairs=match(det,c)
            dist=[p[2] for p in pairs]
            sample=dict(method=method,**m,tp=len(pairs),fp=len(det)-len(pairs),gt=len(c),
                  sq_error=sum(t*t for t in dist),blank=int(len(c)==0),ndet=len(det))
            samples.append(sample)
            for j,coord in enumerate(c):
                metrics=per_star(im,d['target'][i,0],d['y'][i,0],coord,c,0)
                matched=[a for a,b,_ in pairs if b==j]
                row=dict(method=method,**m,star=j,matched=int(bool(matched)),**metrics)
                if matched:
                    pos=det[matched[0]]; row.update(dy=float(pos[0]-coord[0]),dx=float(pos[1]-coord[1]))
                    if 'group' in m:positions.append(dict(method=method,group=m['group'],repeat=m['repeat'],y=float(pos[0]),x=float(pos[1])))
                stars.append(row)
    write_csv(ROOT/'results'/f'{tag}_samples.csv',samples)
    write_csv(ROOT/'results'/f'{tag}_stars.csv',stars)
    if positions:write_csv(ROOT/'results/repeat_positions.csv',positions)
    return samples,stars

def write_csv(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(p,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def summarize(samples,stars,fields=()):
    groups={}; rows=[]
    for s in samples:
        key=tuple(s[f] for f in ('method',*fields)); groups.setdefault(key,[]).append(s)
    for key,ss in groups.items():
        st=[r for r in stars if tuple(r[f] for f in ('method',*fields))==key]
        isolated=[r for r in st if r['scene'] in ['single','weak']]
        tp=sum(s['tp'] for s in ss); fp=sum(s['fp'] for s in ss); gt=sum(s['gt'] for s in ss)
        def mean(k,sub=isolated):
            a=[r[k] for r in sub if r.get(k) is not None]
            return float(np.mean(a)) if a else None
        row=dict(zip(('method',*fields),key)); blank=[s for s in ss if s['blank']]
        row.update(n_images=len(ss),n_stars=gt,n_isolated=len(isolated),tp=tp,fp=fp,recall=tp/gt if gt else None,
          fdr=fp/(tp+fp) if tp+fp else None,centroid_rmse=(sum(s['sq_error'] for s in ss)/tp)**.5 if tp else None,
          bias_y=mean('dy',[r for r in st if r['matched']]),bias_x=mean('dx',[r for r in st if r['matched']]),
          blank_fp_per_image=sum(s['fp'] for s in blank)/len(blank) if blank else None,
          ec3=mean('ec3'),ec5=mean('ec5'),ec_ref=mean('ec_ref'),ec_abs_error=mean('ec_abs_error'),
          invalid_energy=sum(1-r['energy_valid'] for r in isolated),flux_abs_error=mean('flux_abs_error'),
          snr_median=float(np.median([r['snr_db'] for r in isolated if r['snr_db'] is not None])) if isolated else None,
          snr15_rate=mean('snr15'),snr_invalid=sum(1-r['snr_valid'] for r in isolated))
        rows.append(row)
    return rows

def main():
    seed_all(); val=load_data('val'); test=load_data('test')
    params={'wiener_balance':.03,'rl_iterations':15}; tuning=[]
    # Tune traditional regularization on shared validation reconstruction criterion.
    for method,key,values in [('wiener','wiener_balance',[.01,.03,.1]),('rl','rl_iterations',[8,15,25])]:
        best=(1e99,None)
        for value in values:
            par=dict(params,**{key:value}); out=predict(val,method,par)
            mse=float(np.mean((out-val['target'][:,0])**2*(1+8*(val['target'][:,0]>.02))))
            tuning.append(dict(method=method,parameter=key,value=value,val_mse=mse))
            if mse<best[0]:best=(mse,value)
        params[key]=best[1]
    locked=dict(params,thresholds={},threshold_rule='max(q * observation_MAD_sigma, 0.025), 5x5 maxima, 7x7 moments',
      match_radius_px=CFG['match_radius_px'],ec_windows=[3,5,17],snr='20log10((3x3 peak-output ring mean)/max(output ring std,input ring std)), annulus r=10..13; invalid fails 15dB',
      tuned_only_on='val',tuning=tuning)
    for method in METHODS:
        out=predict(val,method,params)
        scores=[dict(q=q,**detector_score(val,out,q)) for q in [1,1.5,2,2.5,3,4,5,6]]
        locked['thresholds'][method]=max(scores,key=lambda s:s['f1'])['q']
        locked.setdefault('validation_detection',{})[method]=scores
    save_json(ROOT/'configs/locked_evaluation.json',locked)
    print('LOCKED',json.dumps(locked['thresholds']),flush=True)
    outputs={}
    for m in METHODS+['full_true','full_mismatch','full_uncalibrated']:
        outputs[m]=predict(test,m,locked); print('PREDICT',m,flush=True)
    np.savez_compressed(ROOT/'results/test_outputs.npz',**outputs)
    samples,stars=evaluate(test,outputs,locked,'test')
    summary=summarize(samples,stars); write_csv(ROOT/'results/summary.csv',summary)
    for fields in [('noise',),('exposure',),('psf',),('background',),('scene',),('noise','exposure'),('psf','noise','exposure','background')]:
        write_csv(ROOT/'results'/('group_'+'_'.join(fields)+'.csv'),summarize(samples,stars,fields))
    repeat=load_data('repeat'); ro={m:predict(repeat,m,locked) for m in ['observed','smooth','wiener','rl','recon','full']}
    evaluate(repeat,ro,locked,'repeat')
    # Reload equivalence proves final checkpoint can be used in a fresh model.
    sub={k:v[:8] for k,v in test.items()}; check=predict(sub,'full',locked)
    maxerr=float(np.abs(check-outputs['full'][:8]).max())
    assert maxerr<1e-5
    save_json(ROOT/'results/reload_regression.json',dict(n=8,max_abs=maxerr,passed=True))
    save_json(ROOT/'results/summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
