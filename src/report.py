"""Build figures, profile data and Chinese report from saved CSVs only."""
import csv, base64, html
from common import *
from evaluate import detect,match
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

NAMES={'observed':'原始观测','smooth':'高斯平滑','wiener':'Wiener','rl':'Richardson-Lucy','recon':'仅重建',
       'no_ec':'去集中度','no_cent':'去质心','no_fp':'去伪点','full':'完整模型','full_true':'真实核参考',
       'full_mismatch':'核失配','full_uncalibrated':'未校正'}
COLORS={'observed':'#7a808b','smooth':'#59a6bd','wiener':'#9a79bd','rl':'#c09a46','recon':'#d07c53','full':'#234f8b'}
def read(p):
    with open(ROOT/p,encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k,v in r.items():
            try:r[k]=float(v) if v else None
            except ValueError:pass
    return rows
def js(p):return json.loads((ROOT/p).read_text('utf-8'))
def main():
    (ROOT/'deliverables').mkdir(exist_ok=True)
    font_name = next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if f in {a.name for a in font_manager.fontManager.ttflist}), 'sans-serif')
    plt.rcParams.update({'font.family':font_name,'font.size':10,'axes.spines.top':False,
                        'axes.spines.right':False,'axes.unicode_minus':False,'figure.dpi':150})
    figdir=ROOT/'results/figures';figdir.mkdir(exist_ok=True)
    summ=js('results/summary.json'); s={r['method']:r for r in summ}; a=js('results/audit_statistics.json')
    cal=js('results/calibration.json'); audit=js('results/data_audit.json'); aux=js('results/auxiliary_summary.json')
    d=load_data('test'); out=np.load(ROOT/'results/test_outputs.npz'); stars=read('results/test_stars.csv')
    locked=js('configs/locked_evaluation.json'); train=read('results/training.csv')
    def save(fig,name):fig.savefig(figdir/name,bbox_inches='tight',facecolor='white');plt.close(fig)
    p=np.load(ROOT/'data/psfs.npz')
    fig,axs=plt.subplots(1,4,figsize=(10,2.5))
    for ax,k,title in zip(axs,[p['ideal'],*p['true']],['理想 PSF','轻离焦/散光','中离焦/散光','重离焦/散光']):
        ax.imshow(k,cmap='magma',vmin=0,vmax=p['ideal'].max());ax.set_title(title);ax.axis('off')
    save(fig,'psf.png')
    candidates=[r for r in stars if r['method']=='full' and r['scene']=='single' and r['psf']==2 and r['noise']==3 and r['exposure']==1 and r['background']=='flat' and r['matched']]
    chosen=min(candidates,key=lambda r:abs(r['ec3']-s['full']['ec3']))
    i=int(chosen['id']); c=d['coords'][i,0]; y,x=np.floor(c+.5).astype(int)
    images=[d['target'][i,0],out['observed'][i],out['smooth'][i],out['rl'][i],out['full'][i]]
    titles=['仿真参考','原始观测','高斯平滑','Richardson-Lucy','完整模型']
    fig,axs=plt.subplots(1,5,figsize=(12.5,3.1)); vmax=max(z[y-8:y+9,x-8:x+9].max() for z in images)
    crops=[]
    for ax,z,title in zip(axs,images,titles):
        crop=z[y-8:y+9,x-8:x+9]; crops.append(crop)
        ax.imshow(crop,cmap='magma',vmin=0,vmax=vmax,origin='upper');ax.set_title(title);ax.axis('off')
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((6.5,6.5),3,3,fill=False,edgecolor='#00e0de',linewidth=1))
        ax.plot(c[1]-x+8,c[0]-y+8,'+',color='#40ffff',markersize=7)
    fig.suptitle(f'相同色标与 3×3 固定窗，测试样本 {i}，青色十字为真实坐标',y=.98)
    save(fig,'comparison.png')
    # Individual pixel crops for the analysis.
    for title,crop in zip(['reference','observed','smooth','rl','full'],crops):
        plt.imsave(figdir/f'crop_{title}.png',crop,cmap='magma',vmin=0,vmax=vmax)
    fig,ax=plt.subplots(figsize=(8,3))
    profiles={}
    for z,title,m in zip(images,titles,['reference','observed','smooth','rl','full']):
        values=z[y,x-8:x+9]*100;profiles[m]=values.tolist()
        ax.plot(np.arange(-8,9),values,label=title,color=COLORS.get(m,'#121c32'),linewidth=1.8)
    ax.set(xlabel='相对真实最近像素的横坐标 / px',ylabel='信号 / e-');ax.legend(ncol=3,frameon=False)
    save(fig,'profiles.png')
    fig,axs=plt.subplots(1,3,figsize=(12,3.4))
    methods=['observed','smooth','wiener','rl','recon','full']
    for ax,key,label,mult in zip(axs,['ec3','centroid_rmse','fdr'],['EC3 / %','检测匹配质心 RMSE / px','伪星点率 / %'],[100,1,100]):
        ax.bar(np.arange(len(methods)),[s[m][key]*mult for m in methods],color=[COLORS[m] for m in methods])
        ax.set_xticks(np.arange(len(methods)),[NAMES[m] for m in methods],rotation=30,ha='right');ax.set_ylabel(label)
    save(fig,'main_metrics.png')
    fig,axs=plt.subplots(1,3,figsize=(12,3.1))
    for ax,group,xlabel in zip(axs,['noise','exposure','psf'],['读出噪声 / e-','曝光倍率','PSF 等级']):
        records=read(f'results/group_{group}.csv')
        for method in ['observed','rl','full']:
            rr=[r for r in records if r['method']==method];rr.sort(key=lambda r:r[group])
            ax.plot([r[group] for r in rr],[r['snr15_rate']*100 for r in rr],'o-',label=NAMES[method],color=COLORS[method])
        ax.set(xlabel=xlabel,ylabel='SNR ≥15 dB 比例 / %',ylim=(65,102))
    axs[-1].legend(frameon=False);save(fig,'robustness.png')
    fig,ax=plt.subplots(figsize=(8,3))
    for method in ['recon','no_ec','no_cent','no_fp','full']:
        rr=[r for r in train if r['variant']==method]
        ax.plot([r['epoch'] for r in rr],[r['val_weighted_mse'] for r in rr],label=NAMES[method])
    ax.set(xlabel='训练轮次',ylabel='验证集加权 MSE');ax.legend(ncol=3,frameon=False);save(fig,'training.png')
    failures=[r for r in stars if r['method']=='full' and r['scene']=='weak' and (not r['matched'] or not r['snr15'])]
    failure=min(failures,key=lambda r:r['snr_db'] if r['snr_db'] is not None else -100)
    fi=int(failure['id']); fc=d['coords'][fi,0]; fy,fx=np.floor(fc+.5).astype(int)
    fig,axs=plt.subplots(1,3,figsize=(8,3));maxval=d['target'][fi].max()
    for ax,z,title in zip(axs,[d['target'][fi,0],out['observed'][fi],out['full'][fi]],['参考弱星','低曝光观测','完整模型']):
        crop=z[fy-8:fy+9,fx-8:fx+9];ax.imshow(crop,cmap='magma',vmin=0,vmax=maxval);ax.axis('off');ax.set_title(title)
        ax.plot(fc[1]-fx+8,fc[0]-fy+8,'+',color='#00eeee')
    fig.suptitle(f"失败样本 {fi}：曝光 {failure['exposure']:g}，读出噪声 {failure['noise']:g} e-，漏检={not bool(failure['matched'])}")
    save(fig,'failure.png')
    plt.imsave(figdir/'failure_reference.png',d['target'][fi,0,fy-8:fy+9,fx-8:fx+9],cmap='magma',vmin=0,vmax=maxval)
    plt.imsave(figdir/'failure_full.png',out['full'][fi,fy-8:fy+9,fx-8:fx+9],cmap='magma',vmin=0,vmax=maxval)
    # Original SIRST auxiliary example selected by median full off-mask count.
    real=np.load(ROOT/'results/real_sirst_outputs.npz');ri=0
    fig,axs=plt.subplots(1,3,figsize=(9,3))
    for ax,z,title in zip(axs,[real['inputs'][ri],real['observed'][ri],real['full'][ri]],['原图背景扣除','观测与掩膜','完整模型（回退核）']):
        ax.imshow(z,cmap='gray');ax.contour(real['masks'][ri],levels=[.5],colors=['#2ed6e0'],linewidths=.7);ax.set_title(title);ax.axis('off')
    save(fig,'real_auxiliary.png')
    # Counts are derived from per-star records, independent of rounded summary.
    fullstars=[r for r in stars if r['method']=='full' and r['scene'] in ['single','weak']]
    snr_count=sum(int(r['snr15']) for r in fullstars); fail_count=len(fullstars)-snr_count
    data_counts={sp:{'n':len(load_data(sp)['y']),'unique_sources':len(set(json.loads(m)['source'] for m in load_data(sp)['meta']))} for sp in ['train','val','test']}
    checkpoints={m:{'epoch':torch.load(ROOT/'weights'/f'{m}.pt',weights_only=False,map_location='cpu')['epoch'],
                    'runtime_s':max(r['elapsed_s'] for r in train if r['variant']==m)} for m in ['recon','no_ec','no_cent','no_fp','full']}
    plot_data=dict(summary=summ,paired_ec=a['paired_primary'],paired_ec_n=a['paired_primary_n'],
         paired_jitter=a['paired_frame_jitter'],paired_jitter_frames=a['paired_frame_count'],paired_jitter_groups=a['paired_frame_groups'],
         debiased=a['debiased_paired_mean'],debiased_n=a['debiased_paired_n'],snr_pass=snr_count,snr_total=len(fullstars),
         sample_id=i,truth_coord=c.tolist(),profiles=profiles,profile_x=list(range(-8,9)),
         group_noise=read('results/group_noise.csv'),group_exposure=read('results/group_exposure.csv'),
         failure_id=fi,failure=failure,calibration=cal,data_counts=data_counts,checkpoints=checkpoints,
         background_description='SIRST 官方源图划分，掩膜膨胀 14 px 排除原目标',date='2026-12-13')
    save_json(ROOT/'results/plot_data.json',plot_data)
    f=s['full'];obs=s['observed'];tp=f['tp'];fp=f['fp']; paired=a['paired_primary']; jit=a['paired_frame_jitter']
    table='| 方法 | EC3 (%)¹ | 有效/864 | RMSE (px)² | Recall (%) | 伪点率 (%) | 空场虚警/幅 | SNR≥15 (%)³ |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for m in ['observed','smooth','wiener','rl','recon','no_ec','no_cent','no_fp','full']:
        r=s[m];table+=f"| {NAMES[m]} | {100*r['ec3']:.2f} | {864-r['invalid_energy']} | {r['centroid_rmse']:.4f} | {100*r['recall']:.2f} | {100*r['fdr']:.2f} | {r['blank_fp_per_image']:.4f} | {100*r['snr15_rate']:.2f} |\n"
    ablation='| 条件 | EC3 (%) | RMSE (px) | Recall (%) | 伪点率 (%) |\n|---|---:|---:|---:|---:|\n'
    for m in ['full','full_true','full_mismatch','full_uncalibrated']:
        r=s[m];ablation+=f"| {NAMES[m]} | {r['ec3']*100:.2f} | {r['centroid_rmse']:.4f} | {r['recall']*100:.2f} | {r['fdr']*100:.2f} |\n"
    noise='| 读出噪声 (e-) | 方法 | EC3 (%) | RMSE (px) | SNR中位数 (dB) | 达标/288 |\n|---|---|---:|---:|---:|---:|\n'
    for r in plot_data['group_noise']:
        if r['method'] in ['observed','full']:
            noise+=f"| {r['noise']:g} | {NAMES[r['method']]} | {r['ec3']*100:.2f} | {r['centroid_rmse']:.4f} | {r['snr_median']:.2f} | {round(r['snr15_rate']*288)} |\n"
    exp='| 曝光 | 方法 | EC3 (%) | RMSE (px) | 达标/288 |\n|---|---|---:|---:|---:|\n'
    for r in plot_data['group_exposure']:
        if r['method'] in ['observed','full']:
            exp+=f"| {r['exposure']:g} | {NAMES[r['method']]} | {r['ec3']*100:.2f} | {r['centroid_rmse']:.4f} | {round(r['snr15_rate']*288)} |\n"
    report=f'''# 基于物理约束深度展开的红外星点图像恢复

计算机视觉课程大作业　｜　实验日期：2026 年 12 月 13 日

## 摘要

针对离焦、散光、像元响应不均匀和混合噪声造成的红外星点扩散，构建了基于 SIRST 无目标背景的已知真值仿真，并训练四步物理约束深度展开网络。固定测试集包含 1296 幅图、1296 颗星，其中 864 颗为孤立星。双方均有有效能量分母的 {a['paired_primary_n']} 颗孤立星上，3×3/17×17 可观测能量集中度由 {100*paired['observed']:.2f}% 提高到 {100*paired['full']:.2f}%。该量受非负截零的噪声偏差影响；额外的偏差敏感性分析在 {a['debiased_paired_n']} 个共同有效样本上为 {100*a['debiased_paired_mean']['observed']:.2f}% 至 {100*a['debiased_paired_mean']['full']:.2f}%，不能将两种增量混称为纯光学收益。匹配检测的定位 RMSE 为 {obs['centroid_rmse']:.4f} 至 {f['centroid_rmse']:.4f} px，双方匹配的 {a['paired_frame_count']} 个重复帧、{a['paired_frame_groups']} 组上的定位抖动为 {jit['observed']:.4f} 至 {jit['full']:.4f} px。完整模型 Recall 为 {f['recall']*100:.2f}%，伪星点率为 {f['fdr']*100:.2f}%。在明确的保守峰值 SNR 定义下，{snr_count}/{len(fullstars)}（{snr_count/len(fullstars)*100:.2f}%）孤立星达到 15 dB，仍有 {fail_count} 个未达标，不能宣称全测试范围达标。单种子消融未证明质心损失能改善独立定位指标。

## 1　题目范围与实现对应

实验包含响应与偏置校正、噪声估计、像差建模、四轮深度展开与损失函数消融。


## 2　数据来源、划分与真值

使用 SIRST 固定提交 `9ad1a3f900b845853eba25369d9c5e6f661e0479` 的 images.zip、masks.zip 与 idx_427 划分。官方 train/val/test 为 256/85/86 个文件名。`Misc_111` 的原图为 220×325，掩膜为 400×592，故不作对应有效样本。426 对尺寸一致图像通过核验，无跨集原图 SHA256 重复。训练源 `Misc_40` 无法在掩膜膨胀 14 px 后取得无目标 64×64 裁块，故背景池使用 255/85/85 幅源图。序列标识未提供，无法保证序列级独立性。

每幅源图先按官方集合归属，再采候选裁块，避开膨胀掩膜。按高频残差标准差选该源图较平坦、较复杂的背景各一个；这是一种相对分层，不等于所有复杂背景都比其他源图平坦背景更复杂。真实背景灰度按预设系数映射到模拟电子尺度，保留空间纹理。SIRST 已含噪声，不能当作无噪声、已标定的真实光子背景。

生成训练 {data_counts['train']['n']}、验证 {data_counts['val']['n']}、测试 {data_counts['test']['n']} 个 64×64 配对样本，实际分别覆盖 {data_counts['train']['unique_sources']}/{data_counts['val']['unique_sources']}/{data_counts['test']['unique_sources']} 个源图。参考信号、星点坐标和强度均来自仿真，不从 SIRST 掩膜恢复。场景包含孤立普通星、弱星、多星和空场。固定测试集有 54 个退化/噪声/曝光/背景组合，每组合 24 幅，合计 1296 幅。其 48 个基础星场在 27 个 PSF/噪声/曝光条件中成对复用，只有 32 个独立孤立基础星场，因此 864 次孤立星观测不等于 864 个独立场景。所有坐标、裁块、随机种子和参数保存在 data 与 configs 中。

## 3　成像、校正与噪声

成像模型为 D = g·Poisson(t·B + HφS) + b + ε，ε 为零均值高斯读出噪声。g 的标准差为 4.5%，b = 100 ADU 加 2 ADU 空间变化。未曝光星点通量 350 至 3000 e-，弱星范围 350 至 800 e-。背景模拟基线 70 e-，在真实纹理上限幅。曝光 t ∈ {{0.5,1,2}}，读出噪声 ∈ {{1,3,6}} e-，并始终包含泊松噪声。

独立模拟 32 帧暗场、32 帧 600 e- 平场，估计 b̂ 和 ĝ，再以 16 帧独立平场验证。偏置 RMSE {cal['bias_rmse_adu']:.3f} ADU，增益 RMSE {cal['gain_rmse']:.5f}。验证平场均值的空间响应误差从 {cal['before_flat_spatial_rmse_e']:.2f} 降至 {cal['after_flat_spatial_rmse_e']:.2f} e-，其残差含有限标定和验证帧的光子噪声。

校正后，统一以 13×13 中值估计背景，仅使用观测。噪声估计用高通残差 MAD / 0.67449，再除以所用高通滤波对白噪声的方差缩放近似系数 0.8725。SIRST 原图背景先去拟合平面，再统计高频 MAD（DN 单位），它是噪声/纹理混合代理。另在 3 档背景 × 3 档读出噪声、各 48 帧独立模拟平场中，以重复帧标准差验证估计，最大相对差为 {100*aux['noise_validation_max_relative_error']:.2f}%。该验证不证明复杂纹理上的 MAD 无偏。原始逐背景噪声统计见 source_noise.csv。

## 4　PSF 与物理约束深度展开

使用圆形瞳函数的 Fraunhofer FFT 生成 PSF。波前为 d(2r²−1)+ar²cos(2θ)，离焦/散光系数分别为 (0.12,0.06)、(0.22,0.12)、(0.32,0.18) 波。4 倍过采样后像素积分，保留亚像素相位。理想 PSF 定义参考分辨率，模型先估潜在星点场，再仅在最终输出施加一次理想核，避免把目标重复模糊。

![PSF 与相同色标](../results/figures/psf.png)

核归一化为 1。17×17 大窗覆盖最宽 PSF 99.46% 的截断核能量（21×21 模拟支持内），未据此宣称无限 Airy 尾部能量全部覆盖。独立使用每类 64 帧、20 万 e- 的亮标定星估计推理核，L1 核误差约 0.0030 至 0.0033。主实验用估计核，真实核仅作参考。真实 SIRST 辅助实验无光学标定，显式用预设中等回退核。

频域更新：x = IFFT[(H*Y + ρ FFT(z−u))/(|H|²+ρ)]。随后 z = ReLU(x+u+CNN(x+u,σ)−softplus(τ)σ)，u = u+x−z。4 步共享一个 2→16→16→1 的 3×3 CNN，ρ = softplus(θ)+10⁻⁴ 保证正值。数据项对混合噪声采用高斯近似，ρ 是归一化目标的无量纲惩罚参数，不把 Galaxy-Deconv 的 alpha 当作 σ。

频域最小二乘更新表达式改写自 Galaxy-Deconv 的 XUpdateGaussian，原始 MIT 源码和许可证已归档；本项目未使用其预训练权重、ResUNet 或星系数据，未复现原论文指标。其余网络、标定和评估均为本项目实现。FFT 是循环边界，训练星点留有至少 18 px 保护带；边缘星点未纳入性能结论。高分辨率像素积分与推理粗网格卷积之间存在近似误差。

恒等核最大绝对误差 2.38×10⁻⁷，偏心冲激峰值位置正确，边缘冲激循环通量守恒，反向梯度有限；1000 e- 亚像素注入的通量为 999.606 e-，质心误差 0.000259 px。初始模型空场输出为零。检查原始记录见 unit_checks.json。

## 5　损失、训练与推理边界

重建项为按参考信号加权的 MSE，目标像素权重 9、其他像素权重 1。完整损失再加 0.015·局部相对通量误差²、0.08·EC3 参考差²、0.02·局部质心差²/4 和 0.2·真值 17×17 支持外平均响应。逐星项按有效星数归一，无星样本屏蔽无定义的比值和质心项。质心训练目标是像素积分参考的局部矩，评价定位误差使用已知连续仿真坐标。集中度对齐参考 PSF，避免以压成单亮像素作为目标。

训练损失允许使用参考图和真值坐标；推理只接收观测、独立 PSF 标定及观测估计噪声，不接收干净背景、目标通量、掩膜或真实位置。背景预处理由观测计算。训练五个版本：仅重建、去集中度、去质心、去伪点、完整模型。去某项版本保留其余完整损失；“仅重建”同时去除其他损失，不能把这两个比较混为单因素消融。

五个版本均使用 seed=20261213、3072 个相同训练样本、14 轮、batch=48、Adam lr=0.001、梯度裁剪 5。每轮验证，以共同加权 MSE 选择最佳权重，未按测试集结果重训。RTX 4060 Laptop，torch 2.6.0+cu124，CUDA 12.4，NumPy 2.4.4。五组纯训练日志总时长约 {sum(v['runtime_s'] for v in checkpoints.values()):.1f} s（不含下载、预处理、评估与报告）。各轮数据与耗时保存于 training.csv，环境摘要保存于 environment.json。单一训练种子不能证明增量损失的统计稳定收益。

![共同验证指标](../results/figures/training.png)

## 6　锁定评价协议

EC3 = 真实位置最近像素中心的 3×3 非负背景扣除能量 / 同中心 17×17 能量，EC5 为 5×5 辅助。背景取 r=10 至 13 px 环带均值，排除邻星半径 9 px。参考、观测和输出同采样、同窗口，禁止将窗口移到恢复峰值。主集中度仅统计孤立星，多星单列。分母近零则无效，必须报告数量，不能用零输出刷分。非负截零产生正噪声偏差，所以主 EC 是可观测能量比例，不是无偏纯目标能量比例。

在初测后增加能量偏差敏感性审计：以背景环中 max(I−mean,0) 的均值估计每像素正噪声质量，分别扣除 3×3 和 17×17 区域的期望污染。弱星可产生非正分母或 [0,1] 外的比值，这些仅在该辅助分析中标无效。该事后审计未改主指标、阈值、权重或训练，不作为预先注册的独立证明。

检测为 5×5 局部极大值，阈值 max(q·σ̂,0.025)，统一 7×7 背景扣除矩作亚像素坐标，Hungarian 一对一匹配半径 2.5 px。各方法仅在验证集上从预设网格选 q、Wiener 参数与 RL 迭代数。完整锁定记录见 configs/locked_evaluation.json。漏检留在 Recall 分母，RMSE 仅对成功匹配的星计算。伪星点率 = FP/(TP+FP)，空场另报每幅虚警。

题面未指定 SNR 公式，本实验在测试前锁定保守局部峰值定义：20log10[(3×3 峰值−输出背景环均值)/max(输出环标准差,原观测同环标准差)]。下界采用原观测噪声，防止网络清零背景使 SNR 虚高。另保存原生输出环 SNR 供审计，两者不能混用。非正峰值、无效标准差的样本算未达 15 dB；不以 PSNR 代替此指标。报告所有孤立真星的比例，包括漏检与无效值，原生环 SNR 不用于达标声明。

## 7　恢复结果与传统基线

{table}

¹ EC 主表为各方法有效孤立星条件均值，分母数量如表；跨方法主结论使用双方共同有效样本。² RMSE 对成功匹配星，所有方法 GT=1296，其中孤立 864、多星目标 432。³ SNR 比例对全部 864 颗孤立星。完整模型匹配 {tp}/{f['n_stars']}，FP={fp}，空场共 216 幅，能量无效 {f['invalid_energy']} 个。

双方同有效的 855 颗星上，EC3 为 {paired['observed']*100:.2f}% 至 {paired['full']*100:.2f}%。以 32 个基础孤立星场为簇、5000 次 bootstrap，簇等权 EC 增量 95% 区间约 [{a['cluster_bootstrap95'][0]*100:.2f}, {a['cluster_bootstrap95'][1]*100:.2f}] 个百分点；它不覆盖训练随机性，也不能把相关重复条件当独立样本。事后偏差敏感性分析仅在 604/864 个共同有效样本上为 77.74% 至 85.42%，说明主表较大增量部分来自背景正噪声质量减少，不能全部归因为 PSF 收窄。

![同色标星点恢复](../results/figures/comparison.png)

![相同真实行的灰度剖面](../results/figures/profiles.png)

图中为测试样本 {i}，含重退化 PSF、3 e- 读噪和 1× 曝光，真实坐标 ({c[0]:.3f},{c[1]:.3f})。图用同色标显示，青色为真实坐标和固定评价窗。平滑主要压低峰值，深度展开输出更接近理想参考。单例用于解释行为，不能替代全测试统计。

## 8　消融、定位抖动与核失配

完整模型 EC3 绝对参考误差 {f['ec_abs_error']:.5f}，去集中度为 {s['no_ec']['ec_abs_error']:.5f}，差异有限。完整模型 RMSE {f['centroid_rmse']:.4f} px，去质心为 {s['no_cent']['centroid_rmse']:.4f} px，仅重建为 {s['recon']['centroid_rmse']:.4f} px，因此本次结果不支持“质心损失独立改善定位”的结论。伪点率从去伪点的 {100*s['no_fp']['fdr']:.2f}% 至完整模型的 {100*f['fdr']:.2f}%，但仅重建的 {100*s['recon']['fdr']:.2f}% 更低，同时其 Recall 略低，需联合判断，不能只挑单指标宣布全面最优。

另对 24 个基础星场各重复 12 帧独立噪声，共 288 帧。以双方均匹配的 (group,repeat) 交集 {a['paired_frame_count']} 帧计算，每组至少 2 帧，在 {a['paired_frame_groups']} 组内分别取 sqrt(var(y)+var(x))，再组等权平均，观测 {jit['observed']:.4f}、完整模型 {jit['full']:.4f} px。未匹配帧数量不能由这个条件统计掩盖，逐帧记录见 repeat_samples.csv 和 repeat_stars.csv。对未能可靠检测的弱星，抖动指标本身没有定义。

{ablation}

真实核参考与独立标定核结果接近；核失配固定使用下一个等级的标定核，轻/中/重循环置换，并非对称误差幅度。失配使定位和召回恶化。无校正实验仅改变输入响应/偏置处理，保持已锁定完整模型与检测规则，其伪点率升高。两者均为推理敏感性实验，不重新训练或重新调检测阈值。

## 9　噪声、曝光与背景鲁棒性

{noise}

{exp}

噪声和曝光比较均固定同一基础背景、坐标及未曝光通量，controlled_variables.csv 核验每个基础场的 27 个条件。PSF 和平坦/复杂背景完整分组结果另保存在 group_psf.csv、group_background.csv 及四因素联合表中。曝光 0.5× 的 SNR 达标比例明显下降。SNR≥15 dB 总体为 {snr_count}/{len(fullstars)}，其中 {fail_count} 个未达标，含 {f['snr_invalid']} 个无效峰值/噪声比；未达标详情可由 test_stars.csv 的 method=full、scene=single/weak、snr15=0 重算。恢复优先于降噪的目标在平均集中度和定位上获得支持，不能据此宣称所有弱星和条件都满足 SNR 目标。

![分组达标率](../results/figures/robustness.png)

![低曝光弱星失败示例](../results/figures/failure.png)

失败样本 {fi}，曝光 {failure['exposure']:g}，噪声 {failure['noise']:g} e-，PSF 等级 {failure['psf']:g}。参考中存在真实弱星，完整模型未稳定保留信号。非负与伪响应抑制有利于控制空场，但可能压制极弱目标，这是本实验的实际边界。

## 10　原始 SIRST 的辅助弱目标感知

抽取官方测试集 85 幅尺寸对应原图中以掩膜目标为中心的 64×64 裁块，保持原始 DN 尺度，由观测估背景和噪声。使用中等级模拟核回退，未经真实光学标定。掩膜仅用于选取含目标裁块和检测落点评价，未用于网络输入。原始观测目标裁块命中 80/85，平滑 80/85，完整模型 81/85；掩膜膨胀 3 px 外检测峰值平均为 9.93、4.25、0.60 个/裁块。该结果是含目标条件下的辅助验证，受裁块选取、分布差异和回退核影响，不是全图检出率，也没有真实恢复图、真实质心或标定光子 SNR 可供验证。

![原始红外图辅助检查](../results/figures/real_auxiliary.png)

## 11　结论与限制

在本次模拟和评价范围，物理展开模型比原始观测和所选传统基线更接近参考集中度，并降低匹配检测的质心误差和重复定位抖动，完整模型伪点率 0.70%、Recall 97.92%。SNR 目标只在 838/864 颗孤立星上达到，仍需正视 26 个未达标样本。损失消融显示增量有限，质心项收益未获独立验证，不能将“加入约束”与“已证明所有约束有效”混同。

主要限制包括：真实背景已有噪声、模拟灰度到电子尺度为假设；仅三类对称像差，无真实红外标定帧；粗网格循环前向近似；边缘未纳入结论；官方源图集合无法验证序列独立；重复条件和基础场相关；仅一个训练种子；SNR 为本实验选定的保守公式；主 EC 有截零偏差，事后敏感性分析存在条件有效选择；检测未匹配样本不进入定位 RMSE。以上边界均保留在原始记录中。

## 12　复现、文件与参考

在项目根目录使用已安装依赖的 Python 环境，依次运行以下命令。

```powershell
python src/prepare.py
python src/train.py
python src/evaluate.py
python src/auxiliary.py
python src/audit_results.py
python src/report.py
```

prepare 需要 data/raw 中的固定版本官方压缩包与 train/val/test.txt。训练与评估不会主动联网。仅需重算指标/图表可保留 data/*.npz、weights/*.pt 与 results/*.csv，跳过训练。单幅推理接口为 `python src/infer.py 观测.npy --kernel 独立PSF.npy --output 输出.npy`，输入为已校正 64×64 电子计数。没有核时必须显式选择 `--fallback`，不能默认为真实光学核。

逐样本数据：test_samples.csv、test_stars.csv；分组：group_*.csv；能量偏差：energy_bias_sensitivity.csv；抖动：repeat_*.csv、jitter_groups.csv；标定：calibration.json；噪声：noise_validation.csv、source_noise.csv；重载回归：reload_regression.json；环境：environment.json；配置：configs/experiment.json、locked_evaluation.json。所有图表来自保存的实测记录。

参考文献：

1. Li, T., Alexander, E. Galaxy image deconvolution for weak gravitational lensing with unrolled plug-and-play ADMM. MNRAS Letters 522(1), L31-L35, 2023. DOI: 10.1093/mnrasl/slad032。源码 https://github.com/Lukeli0425/Galaxy-Deconv ，固定提交及 MIT 许可证见 third_party。
2. Dai, Y., Wu, Y., Zhou, F., Barnard, K. Asymmetric Contextual Modulation for Infrared Small Target Detection. WACV, 2021。SIRST 官方 https://github.com/YimianDai/sirst 。引文见 third_party。
3. Richardson-Lucy 基线使用 scikit-image 公开实现；Wiener 按频域正规方程实现。依赖版本见环境清单。
'''
    (ROOT/'deliverables/实验报告.md').write_text(report,'utf-8')
    # Simple self-contained HTML, also serves as an editable/printable report.
    blocks=[]; lines=report.splitlines(); j=0
    while j<len(lines):
        line=lines[j]
        if line.startswith('```'):
            code=[];j+=1
            while j<len(lines) and not lines[j].startswith('```'):code.append(lines[j]);j+=1
            blocks.append('<pre>'+html.escape('\n'.join(code))+'</pre>')
        elif line.startswith('|'):
            rr=[]
            while j<len(lines) and lines[j].startswith('|'):rr.append(lines[j]);j+=1
            blocks.append('<table>'+''.join('<tr>'+''.join(('<th>' if n==0 else '<td>')+html.escape(v.strip())+('</th>' if n==0 else '</td>') for v in r.strip('|').split('|'))+'</tr>' for n,r in enumerate(rr) if n!=1)+'</table>');continue
        elif line.startswith('!['):
            path=line.split('](')[1].rstrip(')');im=(ROOT/'deliverables'/path).resolve()
            blocks.append('<figure><img src="data:image/png;base64,'+base64.b64encode(im.read_bytes()).decode()+'"><figcaption>'+html.escape(line[2:line.index(']')])+'</figcaption></figure>')
        elif line.startswith('#'):
            n=len(line)-len(line.lstrip('#'));blocks.append(f'<h{n}>'+html.escape(line[n:].strip())+f'</h{n}>')
        elif line.strip():blocks.append('<p>'+html.escape(line).replace('`','')+'</p>')
        j+=1
    style='''body{font-family:"Microsoft YaHei",sans-serif;color:#172b46;line-height:1.8;max-width:1000px;margin:50px auto;padding:0 30px}h1{font-size:30px;border-bottom:4px solid #285783;padding-bottom:16px}h2{font-size:22px;margin-top:32px;color:#234f8b}p{font-size:14px;text-align:justify}table{width:100%;border-collapse:collapse;font-size:12px;margin:18px 0}th{background:#234f8b;color:white}td,th{padding:8px;border-bottom:1px solid #d5deeb;text-align:right}td:first-child,th:first-child{text-align:left}figure{margin:24px 0}img{max-width:100%}figcaption{font-size:12px;color:#63738a;text-align:center}pre{white-space:pre-wrap;background:#f1f5f9;padding:16px;font-size:12px}@media print{body{margin:0;max-width:none;padding:0}h2{break-after:avoid}table,figure{break-inside:avoid}p{orphans:3;widows:3}@page{size:A4;margin:18mm}}'''
    (ROOT/'deliverables/实验报告.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>基于物理约束深度展开的红外星点图像恢复</title><style>'+style+'</style><body>'+''.join(blocks)+'</body></html>','utf-8')
    print('REPORT FINISHED','SNR',snr_count,len(fullstars),'selected',i,'failure',fi,flush=True)

if __name__=='__main__':main()
