import zipfile, hashlib, itertools, csv
from common import *
import cv2

def calibration(rng):
    n=64; gain=np.clip(1+rng.normal(0,.045,(n,n)),.8,1.2)
    bias=100+rng.normal(0,2,(n,n))
    dark=bias+rng.normal(0,3,(32,n,n))
    flat=gain*rng.poisson(600,(32,n,n))+bias+rng.normal(0,3,(32,n,n))
    bhat=dark.mean(0); ghat=(flat.mean(0)-bhat)/600
    # Independent validation flats, not reused for estimating maps.
    v=gain*rng.poisson(600,(16,n,n))+bias+rng.normal(0,3,(16,n,n))
    corrected=(v-bhat)/ghat
    # Spatial response error of mean validation flat; photon noise remains.
    stats={'dark_frames':32,'flat_frames':32,'flat_e':600,'validation_frames':16,
      'bias_rmse_adu':float(np.sqrt(np.mean((bhat-bias)**2))),
      'gain_rmse':float(np.sqrt(np.mean((ghat-gain)**2))),
      'before_flat_spatial_rmse_e':float(np.sqrt(np.mean((v.mean(0)-100-600)**2))),
      'after_flat_spatial_rmse_e':float(np.sqrt(np.mean((corrected.mean(0)-600)**2)))}
    np.savez_compressed(ROOT/'data/calibration.npz',gain=gain,bias=bias,bhat=bhat,ghat=ghat)
    save_json(ROOT/'results/calibration.json',stats)
    return gain,bias,bhat,ghat

def main():
    seed_all(); rng=np.random.default_rng(CFG['seed'])
    raw=ROOT/'data/raw'
    for name in ['images','masks']:
        with zipfile.ZipFile(raw/f'{name}.zip') as z:
            for f in z.namelist():
                if f.startswith(name+'/') and f.endswith('.png'):
                    target=raw/f; target.parent.mkdir(exist_ok=True)
                    target.write_bytes(z.read(f))
    gain,bias,bhat,ghat=calibration(rng)
    fine=[pupil_psf(a,b) for a,b in zip(CFG['defocus_waves'],CFG['astigmatism_waves'])]
    ideal_f=pupil_psf(); ideal=integrate_psf(ideal_f)
    true=np.stack([integrate_psf(f) for f in fine])
    # Independent bright calibration star, 64 exposures per PSF. Centred optics
    # and known pixel scale available; no test image truth is supplied.
    estimated=[]
    for p in true:
        obs=rng.poisson(p*200000+60,(64,*p.shape))+rng.normal(0,3,(64,*p.shape))
        e=np.maximum(obs.mean(0)-60,0); estimated.append(e/e.sum())
    estimated=np.array(estimated,dtype=np.float32)
    np.savez(ROOT/'data/psfs.npz',fine=np.stack(fine),ideal_f=ideal_f,ideal=ideal,true=true,estimated=estimated)
    pools={}; manifest=[]; splits={}; global_hash={}; duplicates=[]; skipped=[]
    for split in ['train','val','test']:
        names=(raw/f'{split}.txt').read_text().split()
        pools[split]=[]; splits[split]=[]
        for name in names:
            ip=raw/'images'/f'{name}.png'; mp=raw/'masks'/f'{name}_pixels0.png'
            im=cv2.imdecode(np.frombuffer(ip.read_bytes(),dtype=np.uint8),0)
            mask=cv2.imdecode(np.frombuffer(mp.read_bytes(),dtype=np.uint8),0)
            if im is None or mask is None or im.shape!=mask.shape:
                skipped.append([split,name,'image/mask dimension mismatch']); continue
            sha=hashlib.sha256(ip.read_bytes()).hexdigest()
            if sha in global_hash:
                duplicates.append([split,name,global_hash[sha]]); continue
            global_hash[sha]=[split,name]; splits[split].append(name)
            excluded=ndi.binary_dilation(mask>0,iterations=14)
            candidates=[]
            if min(im.shape)<64:
                skipped.append([split,name,'image smaller than 64px']); continue
            for _ in range(100):
                y=int(rng.integers(0,im.shape[0]-64+1)); x=int(rng.integers(0,im.shape[1]-64+1))
                if excluded[y:y+64,x:x+64].any(): continue
                crop=im[y:y+64,x:x+64].astype(np.float32)
                # Texture from real imagery; synthetic e- scale, no photon interpretation.
                score=float(np.std(crop-ndi.gaussian_filter(crop,3)))
                candidates.append((score,y,x,crop))
            if not candidates:
                skipped.append([split,name,'no mask-free 64px crop after dilation']); continue
            candidates.sort(key=lambda t:t[0])
            for kind,item in zip(['flat','complex'],[candidates[0],candidates[-1]]):
                score,y,x,crop=item
                # Fixed scale retains real spatial structure; amplitude is simulated.
                bg=70+np.clip((crop-np.median(crop))*.32,-40,70)
                pools[split].append((bg,name,kind,y,x,score))
                manifest.append(dict(split=split,source=name,sha256=sha,kind=kind,y=y,x=x,score=score))
    save_json(ROOT/'data/source_splits.json',splits)
    save_json(ROOT/'results/data_audit.json',{'source_counts':{k:len(v) for k,v in splits.items()},'duplicates_removed':duplicates,
       'paired_verified':sum(len(v) for v in splits.values()),'skipped_for_background':skipped,
       'background_sources_used':{k:len(v)//2 for k,v in pools.items()},'target_mask_dilation_px':14,'cross_split_hash_overlap':0,
       'sequence_ids_available':False,'note':'Official source image split; exact duplicates removed. Sequence-level correlation cannot be excluded.'})
    with open(ROOT/'data/crop_manifest.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=manifest[0]); w.writeheader(); w.writerows(manifest)
    save_json(ROOT/'results/psf_audit.json',{'sum_ideal':float(ideal.sum()),'sum_degraded':true.sum((1,2)).tolist(),
        'calibration_kernel_l1':np.abs(true-estimated).sum((1,2)).tolist(),
        'ideal_ec3':float(ideal[9:12,9:12].sum()/ideal[2:19,2:19].sum()),
        'degraded_ec3':[float(p[9:12,9:12].sum()/p[2:19,2:19].sum()) for p in true],
        'denominator17_encircled':true[:,2:19,2:19].sum((1,2)).tolist()})
    def make(split,conditions):
        nonlocal rng
        arr={k:[] for k in ['y','raw_y','target','k','sigma','coords','valid','meta','bg','observed','flux','signal']}
        for i,cond in enumerate(conditions):
            noise_rng=rng
            if split=='test':
                # Paired robustness: identical source/crop, star positions and
                # unexposed flux across PSF/noise/exposure for each scene slot.
                rng=np.random.default_rng(CFG['seed']+5000+(0 if cond[3]=='flat' else 100)+i%CFG['test_per_condition'])
            pi,noise,exp,kind,scene=cond
            candidates=[p for p in pools[split] if p[2]==kind]
            bg,name,kind,top,left,score=candidates[int(rng.integers(len(candidates)))]
            ns=0 if scene=='blank' else (2 if scene=='multi' else 1)
            coords=[]; flux=[]
            while len(coords)<ns:
                pos=rng.uniform(18,46,2)
                if any(np.linalg.norm(pos-c)<11 for c in coords): continue
                coords.append(pos)
                weak=scene=='weak' or rng.random()<.25
                flux.append(float(rng.uniform(350,800) if weak else rng.uniform(900,3000))*exp)
            target=render_stars(coords,flux,ideal_f); signal=render_stars(coords,flux,fine[pi])
            clean=np.maximum(exp*bg+signal,0)
            rng=noise_rng
            photons=rng.poisson(clean); obs=gain*photons+bias+rng.normal(0,noise,clean.shape)
            corr=(obs-bhat)/ghat
            y,sig,bgest=preprocess(corr); ry,_,_=preprocess(obs-100)
            cp=np.zeros((2,2),np.float32); vp=np.zeros(2,np.float32); fp=np.zeros(2,np.float32)
            if ns: cp[:ns]=coords; vp[:ns]=1; fp[:ns]=flux
            vals={'y':y[None],'raw_y':ry[None],'target':target[None]/100,'k':estimated[pi][None],
                  'sigma':np.float32(sig),'coords':cp,'valid':vp,'bg':bg,'observed':corr,
                  'flux':fp,'signal':signal/100,
                  'meta':json.dumps(dict(id=i,source=name,top=top,left=left,psf=pi,noise=noise,exposure=exp,background=kind,scene=scene))}
            for k,v in vals.items():arr[k].append(v)
        np.savez_compressed(ROOT/'data'/f'{split}.npz',**{k:np.array(v) for k,v in arr.items()})
        print(split,len(conditions),flush=True)
    scenes=['single','single','single','weak','multi','blank']
    for split,n in [('train',CFG['train_n']),('val',CFG['val_n'])]:
        conditions=[(int(rng.integers(3)),float(rng.choice(CFG['noise_e'])),float(rng.choice(CFG['exposures'])),
                     str(rng.choice(['flat','complex'])),str(rng.choice(scenes))) for _ in range(n)]
        make(split,conditions)
    conditions=[(p,float(n),float(e),b,s) for p,n,e,b in itertools.product(range(3),CFG['noise_e'],CFG['exposures'],['flat','complex']) for s in scenes*(CFG['test_per_condition']//6)]
    make('test',conditions)
    # 24 independently sampled fields, 12 repeated noise frames; fixed coordinates,
    # flux and background in each group. Inference preprocessing repeated each time.
    test=load_data('test'); candidates=[i for i,m in enumerate(test['meta']) if json.loads(m)['scene'] in ['single','weak']]
    ids=[candidates[i] for i in np.linspace(0,len(candidates)-1,24).astype(int)]
    rep={k:[] for k in ['y','k','sigma','target','coords','valid','meta']}
    for group,i in enumerate(ids):
        m=json.loads(test['meta'][i]); bg=test['bg'][i]*m['exposure']; signal=test['signal'][i]*100
        for repeat in range(12):
            obs=gain*rng.poisson(np.maximum(bg+signal,0))+bias+rng.normal(0,m['noise'],bg.shape)
            y,s,_=preprocess((obs-bhat)/ghat)
            values=dict(y=y[None],k=test['k'][i],sigma=np.float32(s),target=test['target'][i],coords=test['coords'][i],valid=test['valid'][i],meta=json.dumps(dict(m,group=group,repeat=repeat)))
            for k,v in values.items():rep[k].append(v)
    np.savez_compressed(ROOT/'data/repeat.npz',**{k:np.array(v) for k,v in rep.items()})

if __name__=='__main__': main()
