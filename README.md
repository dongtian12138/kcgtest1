# D 版基线 · 三指带线电连接器地面装配

**TE D38999 J35 M2 · 从托盘到撤手 · 8 个已知工况中 7 个整程通过。** 后段积分为 7680 Hz，螺纹接触时间常数实测 0.400 ms。

[固定版本与原始轨迹](https://github.com/dongtian12138/kcgtest1/releases/tag/assembly-baseline-d-v1) · [单例交互回放](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline-d-v1/D-2042-edge.html) · [八例回放包](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline-d-v1/D-replays.zip) · [结果表](results/cases.csv) · [动作与复核方法](docs/method.md)

这条基线使用 A 的跨抓进给估计和放行逻辑，单独引入反转时的螺母角度辨识与轴向重抓参考。两路深度观测用于托盘、试提和插座圆口定位，键位由接触探测获得。控制器不读取键角、螺母真实角度、止口载荷或插入深度。代码仅供仿真研究，未接入实机。

## 结果

每例从托盘独立启动，试提、寻键、越肩、柔顺推进、换抓、多段旋进、松指、撤手和保持在一次连续仿真中完成或自然停止。主指标是原评分器的 `SEATED_AND_LOADED`。下表给出末 3 秒共 23040 个物理步的合力最低值。点击工况查看原记录摘要。

| 工况 | 整程 | 旋进段 | 止口最低 / N | 模拟用时 / s |
|---|---|---:|---:|---:|
| [1693 全周](results/选例/1693_uniform/summary.md) | 通过 | 10 | 17.88 | 366.31 |
| [1864 全周](results/选例/1864_uniform/summary.md) | 通过 | 12 | 38.20 | 387.35 |
| [1867 长程](results/选例/1867_uniform_preset/summary.md) | 未抵实 | 17 | 0 | 880.34 |
| [2034 边界](results/选例/2034_edge/summary.md) | 通过 | 9 | 31.54 | 320.23 |
| [2037 近角](results/选例/2037_local/summary.md) | 通过 | 14 | 0.327 | 316.38 |
| [2042 边界](results/选例/2042_edge/summary.md) | 通过 | 14 | 16.93 | 324.28 |
| [2042 近角](results/选例/2042_local/summary.md) | 通过 | 14 | 14.29 | 313.07 |
| [2043 近角](results/选例/2043_local/summary.md) | 通过 | 10 | 2.64 | 326.38 |

共 100 个旋进段，平均模拟用时 404.29 s。3 次反转以同一反馈拍对齐，估计角平均绝对误差为 0.72°。两个 2042 的初始来料不同。1867 沿用既有长行程和单独布线假设。八例选例的分数不代表随机来料、实物装配或长期防松的成功率。

## 快速复现

验证环境为 Ubuntu 24.04 x86-64、CPython 3.12、GCC 13 和 MuJoCo 3.3.7。仿真用 CPU 运行。建议在独立目录安装。只看回放时，下载 HTML 或回放包后在本地浏览器中打开即可。

```bash
git clone --depth 1 --single-branch --branch baseline-d https://github.com/dongtian12138/kcgtest1.git
cd kcgtest1
# 系统依赖包括 python3.12-venv、g++、zstd、libgl1、libglib2.0-0t64、libgomp1 和 libglfw3
bash scripts/setup.sh
python3 scripts/reproduce.py run 2042_edge
```

安装器使用 [锁定的 Python 依赖](requirements-lock.txt) 在 `assembly/.venv` 中安装包。若需离线安装，可预先下载对应 wheel，设置 `PIP_NO_INDEX=1` 与 `PIP_FIND_LINKS`。固定快照使用标签 `assembly-baseline-d-v1`。

```bash
# 只查源文件、旋转辨识单元测试和仓库内摘要，无需重新仿真
python3 scripts/check.py
python3 scripts/assets.py --list

# 下载、核验原始记录并以独立文件重建交互回放，包括失败例
python3 scripts/assets.py 1867_uniform_preset
python3 scripts/reproduce.py check 1867_uniform_preset
python3 scripts/reproduce.py view 1867_uniform_preset

# 可选。串行从头重算八例并与已封存物理记录比较，给输出选新目录
python3 scripts/reproduce.py run --all --runs runs/repeat
```

原轨迹保存在 Release，分支中已经有全部运行必需的程序、模型与参数。下载所有数据和回放约 2.79 GB。解包和另存重算结果建议至少预留 18 GiB。不同 CPU 和工具链可能造成接触轨迹差异。复算器将报告分类、结果字段和关键二进制记录的差异，保留新运行结果。检查命令通过表示文件与记录自洽，1867 的整程结果仍为失败。

[原基线 4](https://github.com/dongtian12138/kcgtest1/tree/baseline4)与[连接器模型](https://github.com/dongtian12138/kcgtest1/tree/connector-models)分别保留。此分支只发布 D 版。
