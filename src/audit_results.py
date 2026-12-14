"""Post-evaluation arithmetic and uncertainty audit, without tuning models.
Retains originally locked EC and adds explicitly labelled sensitivity analysis
for positive-noise bias. No threshold, model or checkpoint is changed.
"""
import csv
from common import *
from evaluate import write_csv,ring

def read_csv(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    d=load_data('test'); o=np.load(ROOT/'results/test_outputs.npz'); rows=[]
    for method in o.files:
        for i,(im,coords,v) in enumerate(zip(o[method],d['coords'],d['valid'])):
            m=json.loads(d['meta'][i])
            if m['scene'] not in ['single','weak']:continue
            c=coords[0]; y,x=np.floor(c+.5).astype(int)
            r=ring(im,c,coords[v>0]); bg=r.mean(); noise_bias=float(np.maximum(r-bg,0).mean())
            a=np.maximum(im[y-8:y+9,x-8:x+9]-bg,0)
            total=float(a.sum()-289*noise_bias); small=float(a[7:10,7:10].sum()-9*noise_bias)
            ec=small/total if total>1e-8 else None
            valid=int(ec is not None and 0<=ec<=1)
            signal=d['signal'][i]; sig_total=float(signal[y-8:y+9,x-8:x+9].sum())
            sig_ec=float(signal[y-1:y+2,x-1:x+2].sum()/sig_total)
            rows.append(dict(method=method,**m,field=f"{m['background']}_{i%CFG['test_per_condition']}",
               positive_noise_bias=noise_bias,total_debiased=total,ec3_debiased=ec,
               debiased_valid=valid,ec3_clean_degraded=sig_ec))
    write_csv(ROOT/'results/energy_bias_sensitivity.csv',rows)
    # Jointly valid observations/full form an explicitly conditional sensitivity
    # subset. Report its denominator; invalid weak fields remain in primary EC.
    index={(r['method'],r['id']):r for r in rows}
    paired=[i for m,i in index if m=='full' and index['full',i]['debiased_valid'] and index['observed',i]['debiased_valid']]
    subset={m:float(np.mean([index[m,i]['ec3_debiased'] for i in paired])) for m in ['observed','full']}
    st=read_csv(ROOT/'results/test_stars.csv'); primary=[]
    sidx={(r['method'],int(r['id'])):r for r in st if r['scene'] in ['single','weak']}
    paired_ec_ids=[i for m,i in sidx if m=='full' and sidx[m,i]['ec3'] and sidx['observed',i]['ec3']]
    paired_primary={m:float(np.mean([float(sidx[m,i]['ec3']) for i in paired_ec_ids])) for m in ['observed','full']}
    for m in ['observed','full']:
        fields={}
        for r in st:
            if r['method']==m and r['scene'] in ['single','weak'] and int(r['id']) in paired_ec_ids:
                key=f"{r['background']}_{int(r['id'])%CFG['test_per_condition']}"
                fields.setdefault(key,[]).append(float(r['ec3']))
        primary.append(fields)
    keys=sorted(set(primary[0])&set(primary[1])); field_count=len(keys)
    delta=np.array([np.mean(primary[1][k])-np.mean(primary[0][k]) for k in keys])
    rng=np.random.default_rng(44); boots=np.mean(rng.choice(delta,(5000,len(delta))),1)
    positions=read_csv(ROOT/'results/repeat_positions.csv'); jit=[]
    for m in sorted(set(r['method'] for r in positions)):
        groups={}
        for r in positions:
            if r['method']==m:groups.setdefault(int(r['group']),[]).append([float(r['y']),float(r['x'])])
        vals=[]
        for g,xy in groups.items():
            if len(xy)>=6:
                arr=np.array(xy); variance=np.var(arr,axis=0,ddof=1)
                vals.append(float(np.sqrt(variance.sum())))
                jit.append(dict(method=m,group=g,n_matched=len(xy),radial_std=float(np.sqrt(variance.sum()))))
    write_csv(ROOT/'results/jitter_groups.csv',jit)
    summary={m:{'groups':sum(r['method']==m for r in jit),'mean_radial_std':float(np.mean([r['radial_std'] for r in jit if r['method']==m]))} for m in sorted(set(r['method'] for r in jit))}
    jidx={(r['method'],r['group']):r['radial_std'] for r in jit}
    common_groups=[g for m,g in jidx if m=='full' and ('observed',g) in jidx]
    paired_jitter={m:float(np.mean([jidx[m,g] for g in common_groups])) for m in ['observed','full']}
    frame_idx={(r['method'],int(r['group']),int(r['repeat'])):np.array([float(r['y']),float(r['x'])]) for r in positions}
    frame_keys=[(g,r) for m,g,r in frame_idx if m=='full' and ('observed',g,r) in frame_idx]
    frame_groups=sorted(set(g for g,r in frame_keys)); frame_stds={m:[] for m in ['observed','full']}
    for g in frame_groups:
        keys=[(gg,r) for gg,r in frame_keys if gg==g]
        if len(keys)<2:continue
        for m in frame_stds:
            xy=np.array([frame_idx[m,gg,r] for gg,r in keys])
            frame_stds[m].append(float(np.sqrt(np.var(xy,axis=0,ddof=1).sum())))
    save_json(ROOT/'results/audit_statistics.json',dict(primary_ec_delta=float(delta.mean()),
       cluster_bootstrap95= np.quantile(boots,[.025,.975]).tolist(),unique_isolated_fields=field_count,
       paired_primary_n=len(paired_ec_ids),paired_primary=paired_primary,
       uncertainty_note='Scene-field cluster bootstrap, 5000 draws; not training-seed or independent-source-population uncertainty.',
       debiased_paired_n=len(paired),debiased_paired_mean=subset,
       debiased_invalid={m:sum(r['method']==m and not r['debiased_valid'] for r in rows) for m in o.files},jitter=summary,
       paired_jitter_groups=len(common_groups),paired_jitter=paired_jitter,
       paired_frame_count=len(frame_keys),paired_frame_groups=len(frame_stds['full']),
       paired_frame_jitter={m:float(np.mean(v)) for m,v in frame_stds.items()},
       sensitivity_protocol='Added after initial test inspection to audit residual half-wave noise bias. Original locked EC retained; no retraining or tuning from test outcomes.'))
    # Verify exact controlled variables across every noise/PSF/exposure setting.
    controls=[]
    for kind in ['flat','complex']:
        for slot in range(CFG['test_per_condition']):
            ids=[i for i,m in enumerate(d['meta']) if json.loads(m)['background']==kind and i%CFG['test_per_condition']==slot]
            first=ids[0]; base=json.loads(d['meta'][first]); errors=[]
            for i in ids:
                m=json.loads(d['meta'][i]); assert all(m[k]==base[k] for k in ['source','top','left','scene'])
                assert np.allclose(d['coords'][i],d['coords'][first])
                errors.append(float(np.max(np.abs(d['target'][i]/m['exposure']-d['target'][first]/base['exposure']))))
            controls.append(dict(background=kind,slot=slot,conditions=len(ids),max_unexposed_truth_error=max(errors)))
    write_csv(ROOT/'results/controlled_variables.csv',controls)
    # Aggregates must exactly reproduce the saved summary counts.
    samples=read_csv(ROOT/'results/test_samples.csv'); summary_csv=read_csv(ROOT/'results/summary.csv')
    for r in summary_csv:
        ss=[s for s in samples if s['method']==r['method']]
        assert sum(int(s['tp']) for s in ss)==int(r['tp'])
        assert sum(int(s['fp']) for s in ss)==int(r['fp'])
    save_json(ROOT/'results/numeric_checks.json',dict(controlled_fields=len(controls),conditions_per_field=27,
       csv_aggregate_counts_match=True))
    print('AUDIT PASS',json.dumps(subset),'n',len(paired),'jitter',json.dumps(summary),flush=True)

if __name__=='__main__':main()
