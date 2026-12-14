import csv,statistics as st, math, collections
from pathlib import Path
def read(f):
 with open(Path(__file__).resolve().parents[1]/'results'/(f+'.csv'),encoding='utf-8-sig') as a:return list(csv.DictReader(a))
s=read('test_samples');r=read('test_stars');p=read('repeat_positions')
j={};err={};ec={}
for m in ['observed','full']:
 a=[i for i in s if i['method']==m]; b=[i for i in r if i['method']==m and i['scene'] in ('single','weak')]
 tp,fp,gt=[sum(int(i[k]) for i in a) for k in ('tp','fp','gt')]
 err[m]={(i['id'],i['star']):float(i['dx'])**2+float(i['dy'])**2 for i in r if i['method']==m and i['matched']=='1'}
 ec[m]={i['id']:float(i['ec3']) for i in b if i['ec3']}
 print('method, images, isolated, TP, FP, GT, FDR, recall, RMSE, n_EC, EC:',m,len(a),len(b),tp,fp,gt,fp/(tp+fp),tp/gt,math.sqrt(st.mean(err[m].values())),len(ec[m]),st.mean(ec[m].values()))
 for k in ['snr_db','native_snr_db']:
  v=[float(i[k]) for i in b if i[k]]
  print(k,st.median(v),len(v),sum(x>=15 for x in v))
 print('weak',sum(int(i['tp']) for i in a if i['scene']=='weak'),sum(i['scene']=='weak' for i in a))
 j[m]={(i['group'],i['repeat']):[float(i['y']),float(i['x'])] for i in p if i['method']==m}
K=j['full'].keys()&j['observed'].keys()
g=collections.Counter(i[0] for i in K)
for m in j:
 jitter=[math.sqrt(sum(st.variance(j[m][i][d] for i in K if i[0]==z) for d in [0,1])) for z in g if g[z]>=2]
 print('paired: method, groups, frames, jitter, RMSE, EC:',m,'paired',len(jitter),len(K),st.mean(jitter),math.sqrt(st.mean(err[m][k] for k in err['full'].keys()&err['observed'].keys())),st.mean(ec[m][k] for k in ec['full'].keys()&ec['observed'].keys()))
 assert len(K)==261 and len(jitter)==24
 assert round(st.mean(jitter),4)=={'observed':0.2201,'full':0.1018}[m]
 assert round(st.mean(ec[m][k] for k in ec['full'].keys()&ec['observed'].keys())*100,2)=={'observed':38.63,'full':85.28}[m]
assert len(b)==864 and sum(int(i['snr15']) for i in b)==838
assert sum(i['exposure']=='0.5' and i['snr15']=='0' for i in b)==25
assert (tp,fp,gt)==(1269,9,1296)
# Reproduce the grouped ablation table and check the false-detection counts.
m=['| 测试条件 | 集中度误差 | 去集中度项 | 质心误差 | 去质心项 | 伪星点率 | 去伪星点项 |','|---|---|---|---|---|---|---|']
for k,vs in [('psf',{'0':'轻度像差','1':'中度像差','2':'重度像差'}),('background',{'flat':'平坦背景','complex':'复杂背景'}),('exposure',{'0.5':'半倍曝光','1.0':'标准曝光','2.0':'双倍曝光'}),('noise',{'1.0':'读出噪声 1 e-','3.0':'读出噪声 3 e-','6.0':'读出噪声 6 e-'})]:
 d={(r['method'],r[k]):r for r in read('group_'+k)}
 for v,label in vs.items():
  a=[label]
  for col,model,fmt in [('ec_abs_error','no_ec','.5f'),('centroid_rmse','no_cent','.4f'),('fdr','no_fp','.2%')]:
   for method in ['full',model]:a.append(format(float(d[method,v][col]),fmt))
  m.append('| '+' | '.join(a)+' |')
print(*m,sep='\n')
d={(r['method'],r['psf'],r['noise'],r['exposure'],r['background']):int(r['fp']) for r in read('group_psf_noise_exposure_background')}
diff=[(p,n,e,b,d['no_fp',p,n,e,b],f) for (method,p,n,e,b),f in d.items() if method=='full' and f!=d['no_fp',p,n,e,b]]
print(diff)
assert len(d)==12*54 and all((p,e,b)==('2','2.0','complex') for p,n,e,b,_,_ in diff)
for kind in ('flat','complex'):
 arr=[float(r['mad_dn']) for r in read('source_noise') if r['background']==kind]
 print(kind,len(arr),st.median(arr))
for model, expected in [('full',[2,1,2]), ('no_fp',[6,1,4])]:
 assert [d[model,'2',n,'2.0','complex'] for n in ('1.0','3.0','6.0')]==expected
 assert sum(int(r['fp']) for r in s if r['method']==model)==sum(cnt for key,cnt in d.items() if key[0]==model)
sky=[row for row in read('实测星图/stars') if int(row['isolated'])]
assert len(sky)==185
assert sum(float(row['ec_full'])>float(row['ec_obs']) for row in sky)==184
for col,expected in [('ec_obs',.4356),('ec_full',.7190),('observed_err',.0938),('full_err',.1044)]:
 value=st.median(float(row[col]) for row in sky)
 print('2MASS',col,value)
 assert round(value,4)==expected
print('PASS')
