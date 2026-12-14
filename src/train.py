import argparse, csv, platform
from common import *

def unit_checks():
    seed_all(); p=np.load(ROOT/'data/psfs.npz'); k=torch.tensor(p['estimated'][0])[None,None].cuda()
    delta=torch.zeros(1,1,21,21,device='cuda'); delta[:,:,10,10]=1
    x=torch.zeros(1,1,64,64,device='cuda'); x[:,:,23,39]=1
    identity=convolve(x,delta)
    y=convolve(x,k)
    e=float((identity-x).abs().max()); peak=np.unravel_index(y[0,0].argmax().item(),(64,64))
    assert e<1e-5 and peak==(23,39),(e,peak)
    net=Unrolled(p['ideal']).cuda(); z=net(y,k,torch.tensor([.1],device='cuda'))
    z.square().mean().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
    # Circular boundary is tested, including an off-centre impulse near the edge.
    edge=torch.roll(x,(-22,-38),(-2,-1)); er=convolve(edge,k)
    assert abs(float(er.sum())-1)<1e-5
    blank=net(torch.zeros_like(x),k,torch.tensor([.1],device='cuda'))
    coords=[[31.27,29.73]]; image=render_stars(coords,[1000],p['ideal_f'])
    yy,xx=np.mgrid[:64,:64]; mass=image.sum()
    moment=np.array([(image*yy).sum()/mass,(image*xx).sum()/mass])
    error=float(np.linalg.norm(moment-np.array(coords[0])))
    assert error<.1 and abs(mass/1000-1)<.002,(error,mass)
    save_json(ROOT/'results/unit_checks.json',dict(identity_max_abs=e,offcentre_peak=list(peak),
       edge_flux=float(er.sum()),pixel_integration_flux=float(mass),centroid_error_px=error,
       backward_finite=True,blank_initial_peak=float(blank.max()),boundary='circular FFT; 18px scene guard; edges explicitly excluded'))
    print('unit_checks PASS',flush=True)

def main(variants):
    seed_all(); unit_checks()
    p=np.load(ROOT/'data/psfs.npz'); train=load_data('train'); val=load_data('val')
    n=len(train['y']); logs=[]
    env={'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,
         'gpu':torch.cuda.get_device_name(0),'numpy':np.__version__,'seed':CFG['seed'],
         'deterministic_cudnn':True,'threads':4}
    save_json(ROOT/'results/environment.json',env)
    for variant in variants:
        seed_all(); net=Unrolled(p['ideal']).cuda(); opt=torch.optim.Adam(net.parameters(),lr=CFG['learning_rate'])
        best=float('inf'); start=time.perf_counter(); rng=np.random.default_rng(CFG['seed'])
        for ep in range(CFG['epochs']):
            net.train(); order=rng.permutation(n); losses=[]
            for off in range(0,n,CFG['batch_size']):
                idx=order[off:off+CFG['batch_size']]; y,k,s,t,c,v=tensor_batch(train,idx)
                pred=net(y,k,s); loss,parts=loss_fn(pred,t,c,v,variant)
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
                losses.append(float(loss.detach()))
            net.eval(); vals=[]
            with torch.no_grad():
                for off in range(0,len(val['y']),64):
                    y,k,s,t,c,v=tensor_batch(val,slice(off,off+64)); pred=net(y,k,s)
                    # Shared validation selection criterion: signal-weighted MSE.
                    vals.append(float(((pred-t).square()*(1+8*(t>.02))).mean()))
            vl=float(np.mean(vals)); elapsed=time.perf_counter()-start
            row=dict(variant=variant,epoch=ep+1,train_loss=float(np.mean(losses)),val_weighted_mse=vl,elapsed_s=elapsed,**parts)
            logs.append(row)
            if vl<best:
                best=vl; torch.save(dict(state_dict=net.state_dict(),variant=variant,epoch=ep+1,val_score=vl,config=CFG),ROOT/'weights'/f'{variant}.pt')
            print(json.dumps(row),flush=True)
            with open(ROOT/'results/training.csv','w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=logs[0]); w.writeheader(); w.writerows(logs)
        print('FINISHED',variant,'best',best,'seconds',elapsed,flush=True)
    torch.cuda.empty_cache()

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--variants',nargs='+',default=['recon','no_ec','no_cent','no_fp','full'])
    main(ap.parse_args().variants)
