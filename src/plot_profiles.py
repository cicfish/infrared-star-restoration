from pathlib import Path
import numpy as np, json, csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]

r=root/'results'
with (r/'training.csv').open(encoding='utf-8-sig') as f: tr=list(csv.DictReader(f))
series={k:[float(v['val_weighted_mse']) for v in tr if v['variant']==k] for k in ['recon','no_ec','no_cent','no_fp','full']}
assert all(len(a)==14 for a in series.values())

d=np.load(root/'data/test.npz')
z=np.load(r/'test_outputs.npz')
sd=json.loads((r/'plot_data.json').read_text('utf8'))
def crop(i,width=17):
 y,x=np.floor(d['coords'][i,0]+.5).astype(int)
 h=width//2
 return {k:a[y-h:y+h+1,x-h:x+h+1]*100 for k,a in [('reference',d['target'][i,0]),('observed',z['observed'][i]),('smooth',z['smooth'][i]),('full',z['full'][i])]}
v=crop(sd['sample_id'])
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
font_name = next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if f in {a.name for a in font_manager.fontManager.ttflist}), 'sans-serif')
mpl.rcParams.update({'font.family':font_name,'font.size':11.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'axes.edgecolor':'#68727c','axes.labelcolor':'#202833','text.color':'#172331','xtick.color':'#273440','ytick.color':'#273440','axes.unicode_minus':False,'legend.frameon':False,'pdf.fonttype':42,'lines.solid_capstyle':'round'})
dest=r/'科研图';dest.mkdir(exist_ok=True)
def saveplot(f,name):
 f.savefig(dest/(name+'.png'),dpi=300,facecolor='white')
 f.savefig(dest/(name+'.pdf'),dpi=300,facecolor='white',metadata={'Creator':'Matplotlib','Author':''})
 plt.close(f)
def axes(ax):
 ax.grid(axis='y',lw=.65,color='#dfe4e9');ax.set_axisbelow(True);ax.tick_params(length=3,pad=5)
def label(ax,x):
 ax.set_title(x,loc='left',fontweight='bold',pad=13,fontsize=14)
blue='#0072B2';orange='#D55E00';green='#009E73';ink='#22252A';purple='#AA4499'
clr=[ink,orange,green,blue]
keys=['reference','observed','smooth','full']
names=['参考星点','原始观测','高斯平滑','完整模型']
f=plt.figure(figsize=(13.2,7.65))
xx,yy=sd['truth_coord'][::-1];px=xx-np.floor(xx+.5)+5;py=yy-np.floor(yy+.5)+5
for j,key in enumerate(keys):
 ax=f.add_axes([.054+.224*j,.585,.200,.345]);im=ax.imshow(v[key][3:14,3:14],cmap='magma',vmin=0,vmax=1200,interpolation='nearest')
 ax.add_patch(Rectangle((3.5,3.5),3,3,fill=False,linewidth=1.5,edgecolor='#30f4ed'))
 ax.plot(px,py,'+',color='#30f4ed',markersize=10,markeredgewidth=1.5);ax.axis('off')
 ax.set_title('('+chr(97+j)+')  '+names[j],fontsize=14,pad=9,fontweight='bold')
 ax.text(.5,-.106,'集中度  '+['88.8%','45.7%','46.4%','85.5%'][j],ha='center',transform=ax.transAxes,color=clr[j],fontsize=13,weight='bold')
cb=f.colorbar(im,cax=f.add_axes([.944,.585,.012,.345]),ticks=[0,300,600,900,1200]);cb.ax.tick_params(labelsize=9);cb.outline.set_visible(False)
ax=f.add_axes([.087,.128,.501,.31]);axes(ax);label(ax,'(e)  通过星点中心的水平剖面')
for j,k in enumerate(keys):
 ax.plot(np.arange(-8,9),sd['profiles'][k],linestyle=['--','--',':','-'][j],color=clr[j],label=names[j],lw=[1.95,2.15,2.25,2.5][j],marker=['','s','^','o'][j],markersize=4.4,markeredgewidth=.5,markeredgecolor='white')
ax.set(xlabel='相对位置（像素）',ylabel='信号（电子）',ylim=(-55,1210),yticks=[0,300,600,900,1200],xlim=(-8.3,8.3),xticks=np.arange(-8,9,2))
ax.legend(loc='upper right',fontsize=10.5)
ax=f.add_axes([.676,.128,.282,.31]);axes(ax);label(ax,'(f)  测试集平均集中度')
a=json.loads((r/'audit_statistics.json').read_text('utf8'));x=np.arange(2)
for j,k in enumerate(['observed','full']):
 bars=ax.bar(x+(j-.5)*.345,[a[q][k] for q in ['paired_primary','debiased_paired_mean']],.318,color=[orange,blue][j],label=['观测','完整模型'][j])
 ax.bar_label(bars,fmt=lambda v:f'{v:.2%}',padding=3,fontsize=10.3)
ax.set(ylim=(0,1.05),xticks=x,xticklabels=['固定窗口（855 对）','校正偏差（604 对）'],yticks=np.arange(0,1.01,.25));ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.tick_params(axis='x',labelsize=10.3)
ax.legend(ncol=2,loc='lower right',bbox_to_anchor=(1.03,1.012),fontsize=10,handlelength=1.25,columnspacing=1.1)
f.text(.053,.024,'样本 1057    |    上排统一显示中心 11×11 像素，色标单位为电子。青框为 3×3 窗口，十字为注入位置。集中度的分母取 17×17 窗口总能量。',fontsize=10.4,color='#455465')
saveplot(f,'01_星点恢复与灰度剖面')
f=plt.figure(figsize=(13.2,7.65))
ax=f.add_axes([.082,.594,.862,.284]);axes(ax);label(ax,'(a)  各训练配置的验证误差')
for j,k in enumerate(series):
 ax.plot(np.arange(1,15),series[k],label=['仅重建','去集中度约束','去质心约束','去伪星点惩罚','完整模型'][j],color=[ink,purple,green,orange,blue][j],linestyle=['--','-.',':','--','-'][j],marker=['s','v','^','D','o'][j],lw=2.4 if j==4 else 1.7,markersize=4.7)
ax.legend(loc='upper right',ncol=3,fontsize=10.7);ax.set(xticks=np.arange(1,15),xlim=(.7,14.3),ylabel='验证集加权均方误差',xlabel='训练轮次',ylim=(.004,.01))
with (r/'repeat_stars.csv').open(encoding='utf-8-sig') as stream:
 rows=[row for row in csv.DictReader(stream) if row['group']=='17' and row['matched']=='1']
jt={k:[float(row['dx']) for row in sorted(rows,key=lambda v:int(v['repeat'])) if row['method']==k] for k in ['observed','full']}
assert all(len(v)==12 for v in jt.values())
with (r/'group_exposure.csv').open(encoding='utf-8-sig') as zf: exp=list(csv.DictReader(zf))
for j in range(2):
 ax=f.add_axes([.082+j*.483,.131,.38,.281]);axes(ax);label(ax,['(b)  同一颗星连续 12 帧的定位误差','(c)  不同曝光下的信噪比达标率'][j])
 for u,k in enumerate(['observed','full']):
  vals=[float(item['snr15_rate']) for item in sorted(exp,key=lambda a:float(a['exposure'])) if item['method']==k] if j else jt[k]
  ax.plot(np.arange(1,len(vals)+1),vals,color=[orange,blue][u],linestyle=['--','-'][u],marker=['s','o'][u],lw=2.15,markersize=6,label=['原始观测','完整模型'][u],markeredgecolor='white',markeredgewidth=.75)
 if j:
  ax.set(xlim=(.75,3.25),xticks=[1,2,3],xticklabels=['0.5×','1×','2×'],xlabel='曝光倍率',ylim=(.8,1.012),yticks=np.arange(.8,1.01,.05),ylabel='信噪比 ≥ 15 dB 的比例')
  ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.legend(loc='lower right',fontsize=10.5)
 else:
  ax.axhline(0,color='#677885',lw=.7,zorder=0);ax.set(xticks=np.arange(1,13),ylim=(-.51,.56),xlim=(.65,12.35),xlabel='帧序号',yticks=np.arange(-.5,.51,.25),ylabel='横向误差（像素）');ax.legend(loc='upper right',ncol=2,fontsize=10.5)
f.text(.053,.025,'训练曲线保留全部 14 轮。定位示例取第 17 组，固定星点位置与曝光，仅改变噪声。每档曝光含 288 次孤立星观测，无效读数计入未达标。',fontsize=10.4,color='#455465')
saveplot(f,'02_训练与定位稳定性')
