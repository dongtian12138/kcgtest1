# kcgtest1 基线 4 · 带线电连接器的触觉寻键与完整装配

[下载默认三维回放（15.3 MB）](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/replay-1864.html) · [其余 7 件三维回放（84.2 MB）](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/replays-seven.zip) · [8 件原始数据和录像](https://github.com/dongtian12138/kcgtest1/releases/tag/assembly-baseline4-v1) · [中文实验报告](docs/report.md) · [结果与反例](results/README.md) · [旧工程 100 项审查](docs/review.md)

在地面 1g 仿真中，三指手从托盘抓起带线插头，用小的轴向压力贴住插座旋转。**全局相机只看托盘和试提，腕部相机只拟合圆口和轴线。两端的周向键角均不输入控制器。** 程序利用腕部六维力与力矩、编码器读数和低载试插找到可进入的位置，随后换抓螺母，沿三头螺纹旋进，松开三指，撤手并观察装配件能否保持。

这个分支保存可独立编译的程序、物理模型、配置、逐件结果和核对工具。大文件存放在同版本的 [GitHub Release](https://github.com/dongtian12138/kcgtest1/releases/tag/assembly-baseline4-v1)。使用 GitHub 的 **Download ZIP** 只会得到当前分支文件。要看原始图像、传感器报文和完整轨迹，请按下文下载附件。

## 选一种使用方式

| 目的 | 最短路径 |
|---|---|
| 不安装程序，直接看动作 | 下载顶部的 `replay-1864.html`，要看其余 7 件请解压 `replays-seven.zip`，按编号选文件。用支持 WebGL 的桌面浏览器打开。可离线播放、拖动时间轴、旋转视角和查看剖面 |
| 看结果、查参数 | 查看 [1864 逐段记录](results/选例/1864_uniform/summary.md)、[输入](results/选例/1864_uniform/input.json)、[结果](results/选例/1864_uniform/result.json) 和 [8 件对比 CSV](results/交付版逐件结果.csv) |
| 在新电脑从第一帧重算 | 完成下面的安装，然后运行 `python3 scripts/reproduce.py run 1864_uniform`。计算时无需下载实验包 |
| 核查实际归档或生成每一件的三维回放 | 下载一件或全部，依次执行 `check` 和 `view`。这条路径读取已保存的运动，不重新积分 |
| 无网络电脑也要重算 | 先在相同平台备好分支、附件和 Python 依赖轮包，按 [离线搬运与数据字典](docs/archive.md) 安装 |

**先看默认件的这两个时刻。** 从托盘起算，约 74.85 s 曾出现一次卸力，编码器没有新的持续进给，机械手继续搜索。到 176.60–177.37 s，短窗轴向力从约 0.64 N 降至 0.014 N，随后传感器报告持续让位，程序才确认可继续。可对照[两段报文](results/首次降力与真入口.csv)。单次低读数不足以确认入键。

## 1. 在另一台电脑上安装

验证环境为 **Ubuntu 24.04 x86-64、CPython 3.12、GCC 13、MuJoCo 3.3.7**。用 CPU 求解，无需装 Isaac Sim、ROS、CUDA 或另找模型。Windows 可在 WSL2 的 Ubuntu 24.04 中按同样步骤尝试，建议克隆到 Linux 主目录。未验证 Windows 原生环境、macOS 和 ARM。浏览 HTML 或播放 MP4 不受求解平台的限制。

建议单例预留 3 GB 可用空间。若要同时保留压缩包、8 件解包数据、新运行和回放，建议预留 12 GB 以上。以下命令逐段执行。已安装系统依赖时可以略过前两行。

```bash
sudo apt-get update
sudo apt-get install -y git g++ python3.12 python3.12-venv zstd ca-certificates libgl1 libglib2.0-0t64 libgomp1 libglfw3
git clone --depth 1 --single-branch --branch baseline4 https://github.com/dongtian12138/kcgtest1.git kcgtest1-b4
cd kcgtest1-b4
git rev-parse HEAD
bash scripts/setup.sh
```

安装器在 `assembly/.venv` 建立独立环境，按 [锁定版本](requirements-lock.txt) 安装依赖，检查导入和 [程序与模型摘要](assembly/sources.sha256)。无需激活环境。首次求解会在本机编译 C++17 程序。若将来分支继续演进，要对照本次数据，请在上述克隆命令中用标签 `assembly-baseline4-v1` 替换 `baseline4`。

**下面的命令都从仓库根目录执行。** 不需要原开发机的目录、环境变量、旧仓库或上一个实验的检查点。

## 2. 从托盘重算默认件

```bash
python3 scripts/reproduce.py run 1864_uniform
bash assembly/replay.sh runs/1864_uniform runs/replay-1864.html
```

打开 `runs/replay-1864.html` 和 `runs/1864_uniform/summary.md`。程序先生成整个物理过程，再校验新记录，并对照分支中的原始摘要。默认例在本机独立新环境首次计算约 4 分钟，实际时间随硬件和系统负载变化。运行超过几分钟时可看终端阶段输出。

| 1864 号参考量 | 应看到的结果 |
|---|---|
| 终态 | `SEATED_AND_LOADED` |
| 动作连续性 | 从取件到末窗共 1,004,975 个积分步，仿真时长约 360.62 s |
| 开始换抓 | 本体深度约 7.149 mm，已测到持续支承 |
| 螺母运动 | 10 段，实际净转约 437.25°，末深约 14.6052 mm |
| 撤手后 3 秒 | 11,520 个积分步中手指接触 0 步，止口与螺纹各自的法向力总和最低约 23.67 N 和 39.49 N，受载组覆盖 128 个针位 |
| 对比输出 | 同构建参考为 `分类相同 True`、`物理结果字段相同（忽略耗时） True`、`关键文件逐字节一致 11 / 11` |

**打包前的复算**在这台 Linux 主机的新虚拟环境中完成，8 件都从托盘重算，88 份关键文件与归档逐字节一致。各件的结果字段（不计耗时）和中文摘要也相同。见 [复算表](docs/evidence/reproduced.csv)。其中部分案例并行运行，表中用时只作参考。

`run` 不覆盖已有目录。再次运行可指定 `--runs runs-second`。已有结果可用 `python3 scripts/reproduce.py compare 1864_uniform` 重新比对。程序区分终态、物理字段与逐字节一致性，并保留不匹配的运行。不同 CPU、编译器和数学库可能放大接触计算差异，不能保证所有机器逐位相同。校验下载的原始数据则可以逐字节进行。

## 3. 下载、验证并查看归档

```bash
python3 scripts/assets.py --list
python3 scripts/assets.py 1864_uniform
python3 scripts/reproduce.py check 1864_uniform
python3 scripts/reproduce.py view 1864_uniform
```

原始数据位于 `data/cases/1864_uniform/`，回放为 `views/1864_uniform.html`。压缩文件缓存在 `data/downloads/`。默认件只下载约 190 MB。下载器按 [附件索引](assets.json) 检查大小与 SHA-256，在临时目录解压，检查 [逐文件清单](results/files.csv) 和案例自己的 `manifest.json`，通过后才写入正式目录。

**完整取回 8 件原档、8 件当版回放、两份早期回放、录像和程序 ZIP** 可用下面的命令。若已做过默认件，脚本会先核验本地副本。`--views` 另选目录以免覆盖前面的回放。

```bash
python3 scripts/assets.py --all
python3 scripts/assets.py --verify-only --all
python3 scripts/reproduce.py check --all
python3 scripts/reproduce.py view --all --views views-eight
```

要独立重算全部 8 件，运行下面的命令。程序串行执行，自动选取各自的来料、编号和配置，包括长行程特例。原始数据始终留在 `data/`，新结果写入 `runs-eight/`。

```bash
python3 scripts/reproduce.py run --all --runs runs-eight
```

只要现成录像和回放可运行 `python3 scripts/assets.py --media`，或直接点击下列链接。GitHub 可能把 HTML 作为下载文件提供，请在本地打开。三维回放使用抽样位姿和插值，逐步碰撞以原档案为准。

- [1864 基线 4 整程三维回放](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/replay-1864.html)与上述默认件一一对应。
- [其余 7 件基线 4 回放（ZIP）](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/replays-seven.zip)解压后按案例名打开，含 2034 的止口卸载反例。这 7 份和默认件都可以直接从此次归档独立生成。
- [1688 录像 MP4](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/assembly-1688.mp4)、[1688 早期回放](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/replay-1688-legacy.html)、[1693 早期回放](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/replay-1693-legacy.html)展示此前版本。要看本次 1693，请打开回放包里的 `1693_uniform.html`。
- [独立程序 ZIP](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/baseline4-assembly.zip)提供 `assembly/` 的独立副本。已经克隆分支就不用再解压它。批量核对工具位于 Git 分支中。

## 4. 八件实验和一个容易误读的反例

点击编号读中文摘要，点击文件大小直接下载该件原档。每个数据包都包含图像、控制报文、姿态、载荷、动作表、末态和完整性清单。下面的角度和深度取自事后几何复核，不作为控制器的已知输入。

| 案例 | 初始相位差 | 交接深度 | 螺母净转 | 末窗止口最低 | 原始包 |
|---|---:|---:|---:|---:|---:|
| [1864_uniform](results/选例/1864_uniform/summary.md) | +37.21° | 7.149 mm | 437.25° | 23.67 N | [190.2 MB](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/case-1864_uniform.tar.zst) |
| [1693_uniform](results/选例/1693_uniform/summary.md) | +34.58° | 7.814 mm | 424.96° | 12.77 N | [208.5 MB](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/case-1693_uniform.tar.zst) |
| [2034_edge](results/选例/2034_edge/summary.md) | +30.43° | 7.026 mm | 377.78° | **0 N** | [170.4 MB](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/case-2034_edge.tar.zst) |
| [2037_local](results/选例/2037_local/summary.md) | -6.79° | 7.434 mm | 330.68° | 28.50 N | [174.3 MB](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/case-2037_local.tar.zst) |
| [2042_local](results/选例/2042_local/summary.md) | -3.69° | 7.594 mm | 331.38° | 4.80 N | [176.5 MB](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/case-2042_local.tar.zst) |
| [2042_edge](results/选例/2042_edge/summary.md) | -17.87° | 7.588 mm | 451.49° | 39.68 N | [178.8 MB](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/case-2042_edge.tar.zst) |
| [2043_local](results/选例/2043_local/summary.md) | +7.17° | 7.635 mm | 395.15° | 8.23 N | [199.2 MB](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/case-2043_local.tar.zst) |
| [1867_uniform_preset](results/选例/1867_uniform_preset/summary.md) | +160.61° | 8.424 mm | 336.29° | 15.11 N | [400.4 MB](https://github.com/dongtian12138/kcgtest1/releases/download/assembly-baseline4-v1/case-1867_uniform_preset.tar.zst) |

**2034_edge 的正确复现结果是 `SEATED_THEN_RELAXED`。** 它曾抵实并撤手，末深仍约 14.601 mm，但末窗止口力归零，不能据此认定保有预紧。用 `python3 scripts/reproduce.py run 2034_edge` 从头核验。复现工具返回匹配，表示测得了同一反例。

前 7 件使用 [默认设置](assembly/settings.toml)。6 件在撤手后观察窗内持续承载，1 件卸载。第 8 件用 [长行程设置](assembly/preset.toml)，另假设线束允许扭转 ±205°，调整了握持和转角，实际最大扭转约 199.37°。它只支持这一组条件下的可行性。8 件均为选出的演示与困难样例，**不代表随机来料的装配成功率**。更大批次的样本、版本和失败原因见[实验对照](results/README.md)和[失败分析](results/为什么会失败.md)。

## 5. 判断算法究竟做了什么

| 环节 | 控制器使用的证据和动作 | 先读哪段源码 |
|---|---|---|
| 取件与接近 | 全局深度图定位和试提复看，腕图只取圆口中心、法向。`uniform` 的两端相位独立抽样 | [场景和圆口](assembly/twin/pair.py) · [抓取](assembly/twin/sequence.py) |
| 轻压旋转 | 去偏后的短窗腕力提示卸载，结合轴向读数试插。若支承恢复、没有持续进给或遭遇阻扭，再探测、退让或停止 | [传感与保护](assembly/control/monitor.hpp) · [定心](assembly/control/center.hpp) · [寻键](assembly/control/seek.hpp) |
| 接续与换抓 | 约 6 mm 切换到详细接触求解。名义交接目标 7.85 mm，持续反力可以立即改变交接时机。三指释放本体，再抓可轴向浮动的螺母 | [动作顺序](assembly/finish/schedule.py) · [闭环策略](assembly/finish/continuous.cpp) |
| 带载旋进 | 真实网格工作牙面、棘齿和轴向游隙参与求解。分段旋进与空手回腕交替，判别是否仍有进给，最后试转、卸力、张指与撤离 | [牙面](assembly/finish/surface.hpp) · [求解](assembly/finish/plant.hpp) · [游隙和棘齿](assembly/physics/coupling.hpp) · [附加载荷](assembly/finish/insert_load.hpp) |
| 事后评估 | 从仿真真值复核实际运动、牙面、止口、手指、针位组、手指与插座的间距、线缆净空。腕部转角与螺母实际净转分别记录 | [装配结果](assembly/finish/evaluate.py) · [几何](assembly/finish/clear.py) · [记录校验](assembly/inspection.py) |

默认扫动力目标 0.50 N、试插 0.20 N、指令转速 1.2°/s。模拟腕部输入 100 Hz，附加力噪声标准差 0.1 N，外环 240 Hz。线束远端固定，近端有理线工装，拟扫 ±39°，允许扭转按 ±45° 假设。`uniform` 指全周**来料**，不保证能扫完整圈。`edge` 与 `local` 分别在 ±39° 和 ±8° 取相对初相。这些数值是仿真工况，实际设备的可用范围要单独测定。

想改变参数时，使用 [模拟器的实验入口](assembly/README.md)。例如从根目录执行下面一组命令，先保存本机取件结果，再只改轻压目标。改相机、初始工件、供料、线束或驱动时从托盘重算。`--from-grasp`、`--reuse`、`--branch` 都应使用该机器相同构建下新生成的记录。

```bash
bash assembly/run.sh --pickup-only --out runs/approach
bash assembly/run.sh --from-grasp runs/approach --seek-n 0.25 --entry-only --out runs/search025
bash assembly/run.sh --reuse runs/search025 --out runs/continue025
```

### 常见问题

| 现象 | 处理 |
|---|---|
| 克隆后找不到录像或原始实验 | 请确认 `git branch --show-current` 为 `baseline4`，或已检出标签。访问 [固定 Release](https://github.com/dongtian12138/kcgtest1/releases/tag/assembly-baseline4-v1)，无需 Git LFS |
| 下载中断 | 重跑原下载命令。支持分段的服务器可从 `.part` 续传。若校验失败，保留报错文件并移出目标路径后再试。也可手动下载并执行 `python3 scripts/assets.py --from-dir "/附件所在目录" --all` |
| 找不到模块、编译器或共享库 | 先安装第 1 节的系统依赖，在新检出目录重跑 `bash scripts/setup.sh`。不要从旧机器复制 `.venv` 和 `assembly/bin` |
| 想把现有记录导出为 HTML | 原档用 `view`，新运行用 `bash assembly/replay.sh runs/1864_uniform runs/another.html`。输出位置须在记录目录外。未抵实撤手的案例直接查看 `summary.md` 和停止原因 |
| 结果与预期不同 | 保留差异目录。检查 `input.json` 的源码摘要、工况和有效参数，并按成像、取件、寻键、旋进的顺序比较。`STOP_…` 是中止，`INCOMPLETE` 表示装配证据不全 |
| 想读轨迹和传感器列 | 见 [档案格式和 Python 示例](docs/archive.md)。`finish/trajectory.csv.poses` 等文件是二进制。录像的渲染帧间隔与仿真积分步长不同 |

### 来源、容量和适用范围

- [上游提交 1bc8163](https://github.com/dongtian12138/kcgtest1/tree/1bc81634344334411f403ba05ad67e94ea2b3532)提供初始模型和工程背景。网格出处见 [source.json](assembly/data/source.json)。分支按独立仿真程序组织，旧工程仍可按原分支读取。三维回放内置 [Three.js 许可](assembly/replay/THREE_LICENSE.txt)。
- 14 个数据和媒体附件合计 1,877,148,335 字节，另有一份 [SHA256SUMS](SHA256SUMS)。八件解压后约 2.55 GB，共 385 个原始文件。使用较高的无损压缩级别后，附件约 1.88 GB。克隆分支另含程序和模型，与独立 ZIP 有重复。安装 Python 依赖还要下载约 166 MB。更早的试验随附报告与对照表，未包含每次开发运行的大体积原档。
- 本版只做仿真。手指、线束、密封、弹片、针簧与伺服均含模型假设。末窗 3 秒只检查短时保持。不能据此认证电气导通、长期防松或真机安全。
