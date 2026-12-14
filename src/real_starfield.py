import sys
from pathlib import Path
import os
root=Path(__file__).resolve().parents[1]
os.chdir(root)
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
import numpy as np
p=Path('data/2mass')
from scipy.spatial import cKDTree
from common import preprocess,Unrolled,ndi,torch
from evaluate import match
import json,csv,hashlib
out=Path('results/实测星图');out.mkdir(exist_ok=True,parents=True)
im,h=fits.getdata(p/'ji0120021.fits.gz',header=True)
im=im.astype('f4')
assert im.shape==(1024,512) and np.isfinite(im[16:560,16:496]).all()
w=WCS(h,naxis=2)
# PSF calibration from a disjoint part of the same frame. No catalogue inputs.
yy,xx=np.mgrid[-10:11,-10:11];rad=np.hypot(yy,xx)
stamps=[]
for y,x in np.argwhere((im==ndi.maximum_filter(im,11))&(im-h['SKYVAL']>100)&(im-h['SKYVAL']<1200)):
 if not (600<=y<990 and 25<=x<487):continue
 patch=im[y-10:y+11,x-10:x+11].copy()
 if not np.isfinite(patch).all():continue
 patch-=np.median(patch[rad>=8])
 if patch[rad>=6].max()>.12*patch[10,10]:continue
 mass=np.maximum(patch,0)*(rad<=4)
 shift=[-(axis*mass).sum()/mass.sum() for axis in [yy,xx]]
 stamps.append(ndi.shift(patch,shift,order=3)/mass.sum())
assert len(stamps)>8,len(stamps)
k=np.maximum(np.median(stamps,axis=0),0)*np.clip((9-rad)/3,0,1)
k=(k/k.sum()).astype('f4')
np.save(out/'psf.npy',k)
print('PSF',len(stamps),k.max(),k[10,6:15])
# Keep central 32x32 per patch to avoid circular convolution boundaries.
locs=[(y,x) for y in range(32,544,32) for x in range(32,480,32)]
raw=np.stack([im[y-16:y+48,x-16:x+48] for y,x in locs])
scale=9/np.median([preprocess(a)[1]*100 for a in raw])
data=[preprocess(a*scale) for a in raw]
a=np.stack([r[0] for r in data]);s=np.array([r[1] for r in data],dtype='f4')
device='cuda' if torch.cuda.is_available() else 'cpu'
net=Unrolled(np.load('data/psfs.npz')['ideal']).to(device)
ck=torch.load('weights/full.pt',map_location=device,weights_only=False)
net.load_state_dict(ck['state_dict']);net.eval()
with torch.no_grad():
 b=np.concatenate([net(torch.tensor(a[i:i+32,None],device=device),torch.tensor(k[None,None],device=device),torch.tensor(s[i:i+32],device=device)).cpu().numpy()[:,0] for i in range(0,len(a),32)])
def tile(data):
 return data[:,16:48,16:48].reshape(16,14,32,32).transpose(0,2,1,3).reshape(512,448)
sig=tile(np.broadcast_to(s[:,None,None],a.shape))
obs,res=[tile(x) for x in (a,b)]
assert np.isfinite(res).all() and res.max()>0
print('inference',device,scale,np.percentile(s,[0,50,100]),obs.max(),res.max())
np.savez_compressed(out/'field.npz',raw=im[32:544,32:480],observed=obs*100/scale,full=res*100/scale,sigma=sig*100/scale)
head=w[32:544,32:480].to_header()
for arr,name in [(obs,'observed'),(res,'full')]:
 fits.writeto(out/(name+'.fits'),arr*100/scale,head,overwrite=True)
# Catalogue matched only after inference, using the survey's astrometric solution.
t=Table.read(p/'psc.tbl',format='ascii.ipac')
x,y=w.all_world2pix(t['ra'],t['dec'],0)
coords=np.array([y-32,x-32]).T
flag=lambda field,choices:np.array([str(z)[0] in choices for z in t[field]])
real=flag('ph_qual','ABCD')&flag('cc_flg','0')
hq=flag('ph_qual','A')&flag('cc_flg','0')&flag('rd_flg','2')
inside=((coords>=16)&(coords<np.array(obs.shape)-16)).all(axis=1)
valid=inside&hq
dist=cKDTree(coords[real]).query(coords,k=2)[0][:,1]
isol=valid&(dist>=12)
def peak_detection(arr,q):
 pks=np.argwhere((arr==ndi.maximum_filter(arr,5))&(arr>np.maximum(sig*q,.025)))
 pos=[]
 for y,x in pks:
  if min(y,x)<5 or y>=arr.shape[0]-5 or x>=arr.shape[1]-5:continue
  r=arr[y-3:y+4,x-3:x+4]
  base=np.median(np.r_[r[0],r[-1],r[1:-1,0],r[1:-1,-1]])
  pos.append(np.array(ndi.center_of_mass(np.maximum(r-base,0)))+[y-3,x-3])
 catidx=np.flatnonzero(real&((coords>=0)&(coords<np.array(obs.shape))).all(axis=1))
 pairs=match(np.array(pos),coords[catidx])
 return {int(catidx[j]):d for i,j,d in pairs}
def ec(arr,y,x):
 sub=arr[y-13:y+14,x-13:x+14]
 rr=np.hypot(*np.mgrid[-13:14,-13:14])
 bg=sub[(rr>=10)&(rr<=13)].mean()
 win=np.maximum(sub[5:22,5:22]-bg,0)
 return float(win[7:10,7:10].sum()/win.sum()) if win.sum()>1e-7 else np.nan
locked=json.load(open('configs/locked_evaluation.json'))['thresholds']
m0=peak_detection(obs,locked['observed']);m1=peak_detection(res,locked['full']);m2=peak_detection(obs,6)
faint_limit=np.percentile(np.asarray(t['j_m'])[valid],75)
faint=valid&(np.asarray(t['j_m'])>=faint_limit)
def counts(mask):
 return dict(n=int(mask.sum()),before=int(sum(mask[i] for i in m0)),after=int(sum(mask[i] for i in m1)),lost=int(sum(mask[i] for i in set(m0)-set(m1))),gained=int(sum(mask[i] for i in set(m1)-set(m0))))
with open(out/'faint.csv','w',encoding='utf-8-sig',newline='') as f:
 writer=csv.writer(f);writer.writerow(['id','x','y','j','ph_qual','before','after','before_6sigma'])
 for i in np.flatnonzero(faint):
  writer.writerow([str(t['designation'][i]),coords[i,1],coords[i,0],t['j_m'][i],str(t['ph_qual'][i])[0],int(i in m0),int(i in m1),int(i in m2)])
rows=[]
for i in np.flatnonzero(valid):
 y,x=np.rint(coords[i]).astype(int)
 rows.append(dict(id=str(t['designation'][i]),j=float(t['j_m'][i]),x=coords[i,1],y=coords[i,0],nearest=dist[i],isolated=int(isol[i]),observed_err=m0.get(i,np.nan),full_err=m1.get(i,np.nan),ec_obs=ec(obs,y,x),ec_full=ec(res,y,x)))
with open(out/'stars.csv','w',encoding='utf-8-sig',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
paired=[r for r in rows if r['isolated'] and np.isfinite(r['observed_err']+r['full_err']+r['ec_obs']+r['ec_full'])]
print('paired',len(paired))
sums=dict(device=device,psf_count=len(stamps),scale=float(scale),num=len(rows),isolated=int(isol.sum()),paired=len(paired),matches=[int(sum(valid[i] for i in m)) for m in (m0,m1,m2)],lost=int(sum(valid[i] for i in set(m0)-set(m1))),gained=int(sum(valid[i] for i in set(m1)-set(m0))))
for col in ('observed_err','full_err','ec_obs','ec_full'):sums[col]=float(np.median([r[col] for r in paired]))
sums['files']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [p/'ji0120021.fits.gz',p/'psc.tbl',Path('weights/full.pt')]}
sums['faint']=counts(faint);sums['faint_limit']=float(faint_limit);print(sums)
(out/'metrics.json').write_text(json.dumps(sums,indent=2),encoding='utf8')
