from pathlib import Path
import os,json,csv
os.chdir(Path(__file__).resolve().parents[1])
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Rectangle
from matplotlib.colors import AsinhNorm
font_name = next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if f in {a.name for a in font_manager.fontManager.ttflist}), 'sans-serif')
mpl.rcParams.update({'font.family':font_name,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#99a8b5','axes.unicode_minus':False,'pdf.fonttype':42,'text.color':'#182D43','axes.labelcolor':'#33485B','xtick.color':'#344960','ytick.color':'#344960','font.size':11})
p=Path('results/实测星图')
z=np.load(p/'field.npz')
m=json.loads((p/'metrics.json').read_text())
stars=[r for r in csv.DictReader(open(p/'stars.csv',encoding='utf-8-sig')) if r['isolated']=='1']
def f(r,k):return float(r[k])
def xy(r):return [round(f(r,k)) for k in ('x','y')]
def save(fig,name):
 for ext in ('pdf','png'):fig.savefig(p/(name+'.'+ext),dpi=240,facecolor='white')
 plt.close(fig)
pair=[z['observed'],z['full']]
labels=['原始观测（扣除局部背景）','四轮深度展开恢复']
colors=['#D46B18','#0072B2']
def field(fig,rect,arr,lab):
 ax=fig.add_axes(rect)
 img=ax.imshow(arr,origin='lower',interpolation='nearest',cmap='gray',norm=AsinhNorm(linear_width=3,vmin=0,vmax=180))
 ax.set_title(lab,loc='left',fontsize=15,pad=10,fontweight='bold');ax.axis('off')
 return img,ax
def bar(fig,img,x,y,wd):
 cb=fig.colorbar(img,cax=fig.add_axes([x,y,wd,.016]),orientation='horizontal',ticks=[0,3,10,30,80,180],format='%d',extend='max')
 cb.ax.tick_params(labelsize=9,length=2)
fig=plt.figure(figsize=(13.2,9.2))
fig.text(.04,.945,'2MASS 近红外实测星场',fontsize=22,fontweight='bold')
fig.text(.96,.945,'J 波段    /    448 × 512 像素    /    1 角秒每像素',ha='right',fontsize=13)
for j,arr in enumerate(pair):
 img,ax=field(fig,[.04+j*.47,.135,.45,.738],arr,labels[j])
 ax.plot([18,78],[20,20],color='white',lw=2);ax.text(48,28,'60″',color='white',ha='center')
bar(fig,img,.06,.081,.34)
fig.text(.455,.076,'两图共用同一亮度刻度，采用反双曲正弦拉伸。',fontsize=12)
fig.text(.455,.039,'2MASS Atlas   /   ji0120021.fits.gz     ·     NASA/IPAC IRSA',fontsize=10,color='#5A6C7E')
save(fig,'01_实测星场全景')
primary=min(stars,key=lambda r:abs(f(r,'ec_obs')-m['ec_obs'])+abs(f(r,'ec_full')-m['ec_full']))
fail=min(stars,key=lambda r:f(r,'ec_full')-f(r,'ec_obs'))
print(primary,fail)
x,y=xy(primary)
l,t=max(0,min(x-56,448-112)),max(0,min(y-56,512-112))
fig=plt.figure(figsize=(13,8))
fig.text(.042,.932,'同一片星场，恢复前后有什么变化？',fontsize=21,fontweight='bold')
fig.text(.96,.934,'2MASS    /    J 波段    /    112 × 112 像素',ha='right',fontsize=12)
for j,arr in enumerate(pair):
 img,ax=field(fig,[.037+.326*j,.352,.307,.499],arr[t:t+112,l:l+112],labels[j])
 ax.add_patch(Rectangle((x-l-8.5,y-t-8.5),17,17,fill=False,ec='#41DAEE',lw=1.35))
bar(fig,img,.108,.304,.491)
fig.text(.042,.197,'青框内同一颗星的水平亮度剖面',fontsize=13,fontweight='bold')
ax=fig.add_axes([.076,.066,.55,.113])
for arr,lab,c in zip(pair,['观测','恢复'],colors):ax.plot(np.arange(-8,9),arr[y,x-8:x+9],'.-',label=lab,c=c,lw=1.8)
ax.set_xticks(range(-8,9,2));ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=10);ax.set_xlabel('相对位置（像素）',fontsize=10);ax.set_ylabel('亮度',fontsize=10)
ax.tick_params(labelsize=9);ax.grid(axis='y',alpha=.22)
n=len(stars)
inc=sum(f(r,'ec_full')>f(r,'ec_obs') for r in stars)
dec=sum(f(r,'full_err')<f(r,'observed_err') for r in stars)
up=sum(f(r,'full_err')>f(r,'observed_err') for r in stars)
fig.text(.698,.866,f'{n} 颗相对孤立星点',fontsize=15,fontweight='bold')
for h1,lab,val in [(.782,'中心 3×3 能量占比中位数',f"{m['ec_obs']:.2%} → {m['ec_full']:.2%}"),(.59,'质心到星表坐标的距离中位数',f"{m['observed_err']:.3f} → {m['full_err']:.3f} 像素")]:
 fig.text(.698,h1,lab,fontsize=12)
 fig.text(.698,h1-.074,val,fontsize=18,color='#006CA8',fontweight='bold')
fig.text(.698,.405,f'{inc} 颗星点的中心能量占比上升。\n定位偏差有 {dec} 颗减小，{up} 颗增大。',fontsize=12,linespacing=1.8)
fig.text(.698,.235,'两幅星图共用亮度刻度。\n能量占比取固定 3×3 与 17×17 窗口。\n定位对照采用同巡天点源星表。',fontsize=10.5,linespacing=1.65,color='#495E72')
fig.text(.698,.102,'青框内星点   2MASS J'+primary['id'],fontsize=10)
fig.text(.698,.061,'2MASS All-Sky Atlas    /    NASA/IPAC IRSA',fontsize=10,color='#5A6C7E')
save(fig,'02_局部星场与剖面')

fig=plt.figure(figsize=(12.2,7.4))
fig.text(.045,.924,'实测星图中的两种局限',fontsize=21,fontweight='bold')
fig.text(.955,.928,'2MASS    /    J 波段    /    同一位置前后对照',ha='right',fontsize=12)
yb,xb=np.unravel_index(pair[0][350:485,25:200].argmax(),(135,175));yb+=350;xb+=25
print(xb,yb)
for i,(x,y) in enumerate([xy(fail),(xb,yb)]):
 for j,arr in enumerate(pair):
  ax=fig.add_axes([.04+j*.24,.485-i*.395,.228,.363])
  d=16 if not i else 24
  v=arr[y-d:y+d+1,x-d:x+d+1]
  img=ax.imshow(v,origin='lower',interpolation='nearest',cmap='gray',norm=AsinhNorm(linear_width=3,vmin=0,vmax=[40,240][i]))
  ax.axis('off')
  if i==0:
   ax.add_patch(Rectangle((7.5,7.5),17,17,fill=False,ec='#48D6E4',lw=1.35))
   ax.set_title(labels[j],fontsize=13,loc='left',fontweight='bold')
fig.text(.55,.76,'个例一    中心能量占比下降',fontsize=16,fontweight='bold')
fig.text(.55,.683,f"{f(fail,'ec_obs'):.2%} → {f(fail,'ec_full'):.2%}",color='#B04A12',fontsize=18,fontweight='bold')
fig.text(.55,.56,'185 颗相对孤立星点中，只有这一颗的占比下降。\n青框标出计算总能量的 17×17 窗口。\n2MASS J'+fail['id'],fontsize=11,linespacing=1.7)
fig.text(.55,.358,'个例二    亮星周围出现额外亮斑',fontsize=16,fontweight='bold')
fig.text(.55,.198,'这里选取全景左上区域的一颗亮星。\n恢复后，亮星周围可见近似对称的亮斑。\n这些亮斑可能来自反卷积伪影，需结合其他观测核实。',linespacing=1.8,fontsize=11.5)
fig.text(.045,.035,'每行共用亮度刻度。上排显示范围为 0 至 40，下排为 0 至 240，均使用反双曲正弦拉伸。',fontsize=10,color='#506175')
save(fig,'03_弱星与亮星局限')
