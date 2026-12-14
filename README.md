# 基于物理约束深度展开的红外星点图像恢复

在 SIRST 真实红外背景上模拟星点成像，利用独立标定的点扩散函数（PSF）和共享卷积网络展开四轮反卷积。主要评价星点能量集中度、质心定位稳定性与伪星点。另用一帧 2MASS J 波段实测星图检验模型在真实星场上的表现。

[实验报告（PDF）](docs/report.pdf) · [仿真结果](results/summary.csv) · [2MASS 实测说明](results/实测星图/说明.md) · [来源与许可](third_party/来源与改动.md)

![2MASS 真实星场的局部对照和亮度剖面](results/实测星图/02_局部星场与剖面.png)

## 实验结果

| 仿真评价指标 | 原始观测 | 恢复结果 | 统计范围 |
| --- | ---: | ---: | --- |
| 中心能量占比均值 | 38.63% | 85.28% | 855 次共同有效观测 |
| 扣除正噪声偏差后的能量占比均值 | 77.74% | 85.42% | 604 次共同有效观测 |
| 质心均方根误差 | 0.2391 px | 0.1513 px | 各自成功匹配的星点 |
| 平均定位抖动 | 0.2201 px | 0.1018 px | 24 组内共同匹配的 261 帧 |
| 伪星点率 | 1.89% | 0.70% | 误报占全部检出的比例 |
| 信噪比达到 15 dB 的比例 | 92.13% | 96.99% | 864 次孤立星观测 |

使用固定的 3×3 与 17×17 同心窗口计算能量比。仿真测试覆盖 3 档像差、2 类背景、3 档曝光和 3 档读出噪声。恢复后 838 次观测达到 15 dB。26 次未达标的观测中有 25 次出现在半倍曝光条件下。

实测星场中，185 颗相对孤立星点的集中度中位数从 43.56% 升至 71.90%。质心到同巡天星表位置的距离中位数从 0.094 增至 0.104 像素。单帧位置差与多帧定位抖动分开报告。

[全景对比](results/实测星图/01_实测星场全景.png) · [亮星附近的异常亮斑](results/实测星图/03_弱星与亮星局限.png) · [仿真图表](results/科研图) · [分组消融数据](results/group_psf_noise_exposure_background.csv)

## 快速复核

使用 Python 3.11 在仓库根目录运行。复核脚本只依赖标准库，直接读取随仓库提供的实验记录。

```bash
python src/recheck.py
```

## 运行实验

实验环境为 Python 3.11、PyTorch 2.6.0、CUDA 12.4 和 RTX 4060 Laptop。建议使用独立虚拟环境，按显卡驱动选择支持 CUDA 的 PyTorch。训练与仿真批量评估使用 CUDA，单图推理和实测星图推理支持 CPU。绘制中文图时需要微软雅黑或 Noto Sans CJK SC 等中文字体。

```bash
python -m pip install -r requirements.txt
```

### 2MASS 实测验证

复用仓库中的完整模型权重。下载脚本从 NASA/IPAC IRSA 获取指定 FITS 星图及点源星表。实测统计和绘图输出至 [results/实测星图](results/实测星图)。

```bash
python src/fetch_starfield.py
python src/real_starfield.py
python src/plot_starfield.py
```

### SIRST 仿真、消融与评估

[固定版本的 SIRST](https://github.com/YimianDai/sirst/tree/9ad1a3f900b845853eba25369d9c5e6f661e0479) 用于选取无目标红外背景、噪声分析和弱目标验证。星点坐标、通量和参考图来自仿真。仓库保留数据划分、校验信息和下载脚本，原始数据及生成的配对图像保存在本地。

```bash
python src/fetch_data.py
python src/prepare.py
# 如需从头训练五组模型，运行 python src/train.py
python src/evaluate.py
python src/auxiliary.py
python src/audit_results.py
python src/report.py
python src/plot_profiles.py
python src/plot_localization.py
```

重跑实验会更新对应的结果文件，重新训练也会覆盖同名模型。建议在独立工作副本中运行。仿真脚本生成基础报告，包含实测验证的完整报告见 [docs/report.pdf](docs/report.pdf)。

### 单幅推理

输入文件为校正后 64×64 电子计数图和独立标定的奇数边长方形 PSF，均使用 NumPy 格式。

```bash
python src/infer.py calibrated.npy --kernel psf.npy --output restored.npy
```

## 方法和数据来源

- [Galaxy-Deconv](https://github.com/Lukeli0425/Galaxy-Deconv) 提供频域反卷积更新思路。[原论文](https://doi.org/10.1093/mnrasl/slad032)及 [MIT 许可](third_party/Galaxy-Deconv/LICENSE)。
- [SIRST](https://github.com/YimianDai/sirst) 由 Dai 等人发布，相关论文发表于 WACV 2021。
- [2MASS All-Sky Atlas 与点源星表](https://irsa.ipac.caltech.edu/data/2MASS/docs/releases/allsky/) 来自 NASA/IPAC IRSA。2MASS 由马萨诸塞大学和 IPAC/Caltech 合作完成，NASA 与 NSF 资助。
