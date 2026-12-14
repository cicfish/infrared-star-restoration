"""Display measured samples only, without spatial smoothing or fitted PSFs."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
font_name = next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if f in {a.name for a in font_manager.fontManager.ttflist}), 'sans-serif')
mpl.rcParams.update({'font.family':font_name,'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'axes.edgecolor':'#6A7886','axes.labelcolor':'#202833','text.color':'#172331','xtick.color':'#273440','ytick.color':'#273440','axes.unicode_minus':False,'legend.frameon':False,'pdf.fonttype':42})
base=Path(__file__).resolve().parents[1]

r=base/'results'
d=np.load(base/'data/test.npz'); t=np.load(r/'test_outputs.npz')
sr=json.loads((r/'plot_data.json').read_text('utf-8'))
id=sr['sample_id']
y,x=np.floor(d['coords'][id,0]+.5).astype(int)
a=[d['target'][id,0],t['observed'][id],t['smooth'][id],t['full'][id]]
colors=['#22252a','#d55e00','#009e73','#0072b2']
names=['参考星点','原始观测','高斯平滑','完整模型']
keys=['reference','observed','smooth','full']
v=[z[y-5:y+6,x-5:x+6]*100 for z in a]
for i,arr in enumerate(v):assert np.allclose(arr[5],sr['profiles'][keys[i]][3:14])
rows=list(csv.DictReader((r/'test_stars.csv').open(encoding='utf-8-sig')))
waves=[next(i for i in rows if i['method']==k and int(i['id'])==id) for k in keys[1:]]
ec=[float(waves[0]['ec_ref'])]+[float(w['ec3']) for w in waves]
dest=r/'科研图';dest.mkdir(exist_ok=True)
def save(f,name):
 f.savefig(dest/(name+'.png'),dpi=300)
 f.savefig(dest/(name+'.pdf'),dpi=300,metadata={'Author':''})

 plt.close(f)
def surface(ax,z,withticks):
 X,Y=np.meshgrid(np.arange(-5,6),np.arange(-5,6))
 ax.set_proj_type('ortho');ax.view_init(27,-55)
 ax.set(xlim=(-5,5),ylim=(-5,5),zlim=(-100,1200))
 ax.set_box_aspect((1,1,.82),zoom=.878 if withticks else 1.026)
 ax.plot_surface(X,Y,z,cmap='magma',norm=Normalize(0,1200),rstride=1,cstride=1,edgecolor='#70839c',linewidth=.43,antialiased=True,shade=False)
 if not withticks: ax.set_axis_off()
 else:
  ax.set(xticks=[-5,0,5],yticks=[0,5],zticks=([0,600,1200] if ax.get_position().x0>.6 else []))
  for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
   axis.pane.set_facecolor('#eff4f7');axis.pane.set_edgecolor('#cedae1')
   axis._axinfo['grid'].update(color='#d2dbe2',linewidth=.6)
  ax.tick_params(axis='both',pad=-4,labelsize=10)
f=plt.figure(figsize=(13.7,7.8))
for j,k in enumerate(keys):
 a=f.add_axes([.04+j*.229,.546,.208,.366])
 im=a.imshow(v[j],cmap='magma',vmin=0,vmax=1200,interpolation='nearest')
 a.add_patch(Rectangle((3.5,3.5),3,3,fill=False,ec='#23f1ed',lw=1.6))
 a.plot(sr['truth_coord'][1]-x+5,sr['truth_coord'][0]-y+5,'+',c='#23f1ed',ms=11,mew=1.8)
 a.set_title('('+chr(97+j)+')  '+names[j],color=colors[j],fontsize=16,weight='bold',pad=13)
 a.axis('off')
 a.text(.5,-.105,'集中度  '+format(ec[j],'.1%'),transform=a.transAxes,ha='center',fontsize=14,weight='bold')
 ax=f.add_axes([.018+j*.229,.099,.237,.395],projection='3d')
 surface(ax,v[j],True)

cb=f.colorbar(im,cax=f.add_axes([.949,.546,.011,.366]),ticks=[0,300,600,900,1200]);cb.ax.tick_params(labelsize=10);cb.outline.set_visible(False)
f.text(.04,.050,'测试样本 1057    |    上下两排均取相同的 11×11 像素。底面坐标为相对位置（像素），高度与颜色表示信号（电子）。',fontsize=12)
f.text(.04,.014,'青框为中心 3×3 窗口，十字标记注入位置。集中度分母取完整 17×17 窗口的能量，三维图直接连接采样值。',fontsize=11.5,color='#485665')
save(f,'03_星点与三维强度分布')
q=[np.array([(float(i['dx']),float(i['dy'])) for i in rows if i['method']==k and i['matched']=='1']) for k in ['observed','full']]
def errors(ax,j,sm=False):
 xy=q[j];color=[colors[1],colors[3]][j]
 ax.scatter(*xy.T,c=color,s=16 if sm else 11,alpha=.38,linewidths=0,clip_on=True)
 ax.axhline(0,c='#758496',lw=.7,zorder=0);ax.axvline(0,c='#758496',lw=.7,zorder=0)
 ax.set_aspect('equal',adjustable='box')
 ax.set(xlim=(-1.5,1.5),ylim=(-.8,.8),xticks=[-1,0,1] if sm else np.arange(-1.5,1.6,.5),yticks=[-.5,0,.5])
 ax.set_title(['原始观测','完整模型'][j]+f'（{len(xy):,} 颗）',color=color,fontsize=16 if sm else 15,weight='bold',pad=9)
 ax.set_xlabel('横向误差（像素）',fontsize=14 if sm else 13)
 if j==0:ax.set_ylabel('纵向误差（像素）',fontsize=14 if sm else 13)
 ax.tick_params(labelsize=12.5 if sm else 11)
 assert np.abs(xy[:,0]).max()<1.5 and np.abs(xy[:,1]).max()<.8
for sm in [False]:
 f=plt.figure(figsize=(10.5,4.03) if sm else (13.4,5.7))
 for j in range(2):
  ax=f.add_axes(([.097+j*.455,.23,.427,.61] if sm else [.074+j*.47,.258,.42,.575]))
  errors(ax,j,sm)
  if not sm:
   xy=q[j];rms=np.sqrt(np.mean((xy**2).sum(1)))
   ax.text(.5,-.347,f'质心均方根误差  {rms:.4f} 像素',ha='center',transform=ax.transAxes,fontsize=13,weight='bold')
 if sm:
  plt.close(f)
 else:
  f.text(.073,.033,'每点为一个成功匹配星点的测量位置减去注入位置，原点对应零误差。恢复前后分别统计各自的匹配集，未匹配星点计入召回率。',fontsize=11.5)
  save(f,'04_二维质心误差分布')
