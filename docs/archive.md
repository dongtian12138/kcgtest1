# 基线 4 的实验档案

[快速开始](../README.md) · [附件目录](https://github.com/dongtian12138/kcgtest1/releases/tag/assembly-baseline4-v1) · [逐文件清单](../results/files.csv) · [各次结果](../results/README.md)

## 内容与版本

模拟器的上游是 [2026 年 9 月 29 日的装配基线](https://github.com/dongtian12138/kcgtest1/tree/1bc81634344334411f403ba05ad67e94ea2b3532)。对应关系见 [模型来源及摘要](../assembly/data/source.json)。本版在新分支里使用独立目录结构，不要求安装原 Isaac 场景。旧源码、旧版本的四相机流程及其 Release 仍在原提交中。当前程序只提供仿真，没有实机控制接口。

| 位置 | 内容 |
|---|---|
| Git 分支 `baseline4` | `assembly/` 模拟器和模型，`results/` 结果、失效分析和历史对照，`docs/` 报告，`scripts/` 安装与复现工具 |
| Release `assembly-baseline4-v1` | 八件各自完整的原始记录，本版 8 份与早期 2 份 HTML（其中 7 份合成一个 ZIP）、一个 MP4、一份可离线解压的程序 ZIP 和校验表 |
| [SHA256SUMS](../SHA256SUMS) | 14 个数据、媒体与程序包的摘要。此校验文本为第 15 个 Release 附件 |
| [assets.json](../assets.json) | 附件名称、字节数、校验值、每例的运行条件和预期终态 |
| [results/batch](../results/batch) | 原批次计划、程序摘要、终端记录。终端日志中的开发机绝对路径已替换为相对路径，原始案例字节未改动 |
| [原版审查](review.md) | 与历史提交的对应关系、100 个问题和改进建议。旧程序的源码行号指向当时的提交 |

**逐步数据的范围**为交付批次 `pilot103` 共 8 件，385 个文件。原工作区的 `23_固定交付版` 大包按案例拆开，解压后目录名为案例名，内部文件原样保留。`results/选例` 是便于浏览的摘录，每件只有输入、结果、中文摘要、计时和清单。直接运行核验时请使用 `data/cases` 中的完整目录。

研究过程中还做过早期双相机、无缆、微重力、接触面与不同控制器的试验。随本次基线发布的是主报告、相关证据表和方法。历史原始资料 00 至 22 组、旧项目全部构建环境、专项 J35/J599 数据不在本版内。`results` 内的历史试验脚本可能引用对应的旧源码和旧数据路径，只在具备那些资料时才适用。重跑基线 4 使用 [当前入口](../scripts/reproduce.py)。

## 校验和离线转移

在仓库根目录执行。直接下载 GitHub 自动生成的 Source code 得到的是代码快照，附件需要额外下载。另一台机器没有网络时，可在联网机器下载后搬运整个仓库与 `data/downloads`。

```bash
python3 scripts/assets.py --all
(cd data/downloads && sha256sum -c ../../SHA256SUMS)
```

如果先前已有解开的案例，下载器优先检查已解开的文件，不强制再次传输同名包。上面的 `sha256sum` 需要 14 个附件都保留在 `data/downloads`。如果已经手动下载了所有附件，可指定外部目录。

```bash
python3 scripts/assets.py --from-dir "/移动硬盘/基线4附件" --all
python3 scripts/assets.py --verify-only --all
python3 scripts/reproduce.py check --all
```

`--from-dir` 直接使用给出的附件，媒体仍保留在原目录。`--verify-only` 校验原始文件的集合、长度、逐个 SHA-256 和内部 `manifest.json`。`check` 还会用模拟器重新检查取件、手指、测量、指令、交接和末窗复核的自洽性。两者都不会从托盘重新积分。若下载临时文件损坏，请把报错指向的 `.part` 移到其他目录，再次执行命令。已有不一致的案例会被拒绝，不会自动删除或覆盖。

只用常规 Linux 工具解开默认件也可以。在根目录准备好 `data/downloads/case-1864_uniform.tar.zst` 后执行以下命令，目标目录应未使用过。

```bash
(cd data/downloads && grep '  case-1864_uniform.tar.zst$' ../../SHA256SUMS | sha256sum -c -)
mkdir -p data/cases
tar --zstd --keep-old-files -xf data/downloads/case-1864_uniform.tar.zst -C data/cases
python3 scripts/assets.py --verify-only 1864_uniform
```

### 需要离线重算时

软件依赖没有混入实验数据。联网机与目标机应使用相同的 Linux x86-64 和 CPython 3.12 平台。目标机预先安装 Python、venv、C++17 编译器、zstd 及系统运行库。依赖轮包可在已按主 README 安装的机器下载。

```bash
assembly/.venv/bin/python -m pip download --only-binary=:all: -r requirements-lock.txt -d data/wheels
(cd data/wheels && sha256sum -c ../../docs/evidence/wheels.sha256)
```

[轮包校验表](evidence/wheels.sha256)列出本次实测平台上的 19 个文件。把 `data/wheels` 一同带到目标机，再在目标机的根目录执行。编译产物和 venv 中会记录安装路径，应在目标机重新建立。

```bash
PIP_NO_INDEX=1 PIP_FIND_LINKS=data/wheels bash scripts/setup.sh
python3 scripts/reproduce.py run 1864_uniform
```

## 每一份数据怎么用

| 文件 | 关键内容及读法 |
|---|---|
| `input.json`、`result.json`、`summary.md` | 工况和源码摘要、物理结论、中文分段说明。先查 `outcome`、`checks` 及 `hold`，再看深度 |
| `pickup/depth.npz` | `socket0` 腕部圆口、`tray` 全局托盘、`proof0/1` 两次试提观测，各有深度、射线与相机矩阵 |
| `pickup/history.csv`、`pickup/state.npz` | 取件历程和接近完成状态。主机墙钟列不能当作仿真时间 |
| `start/entry.csv`、`start/packets.npz` | 寻键运动抽样和控制报文。`samples` 及 `actions` 是输入与输出 |
| `start/tap.npz` | 每拍的诊断列，列名在 `columns`，数值在 `values`。控制量与事后读取的几何真值要区分 |
| `start/carry.npz`、`prefix-lock.json` | 入键后物理检查点和原取件、寻键记录摘要 |
| `finish/phases.csv` | 动作表，含尝试角度和终止原因。行号从 0 开始。部分预设动作可能未执行 |
| `finish/trajectory.csv.forces` | 各实际执行段的逐步受力极值。`act=6` 是带载旋拧。`spin1−spin0` 是螺母实转，单位 rad |
| `finish/trajectory.csv` | 后段采样时间、手、螺母、本体、跟踪与受力。长度 mm，沿负 Z 向内，`spin` 为 rad。`phases.csv` 中的 `turn_cmd`、`spin` 使用度 |
| `finish/trajectory.csv.poses`、`.ticks`、`.mesh` | 原始逐步姿态、控制拍和牙面检查。按 [读取及验证代码](../assembly/inspection.py) 和 [载荷评估代码](../assembly/finish/evaluate.py) 读，不能直接当 CSV 打开 |
| `path.npz`、`clearance.json` | 全程显示采样和几何复核。回放只抽取其中的姿态，不能用相邻显示帧代替全部物理步 |
| `timing.json`、`manifest.json` | 各阶段耗时及整份档案的摘要。计时值会随机器变化 |

`summary.md` 中的“开始寻键”采用最后一次重新建压后进入搜索的时刻。需要第一次开始寻键的时间，请从 `result.json` 的 `contact_history.events` 取首个 `seek`。`absolute_s` 从托盘开始，`local_s` 从抓取后接近位置开始。1867 号经过多次重新建压，尤其要注意这一区别。

### 用 Python 读取原始数据

完成默认例下载与安装后，在仓库根目录执行。这里只读测量和事后量，绝不回写控制输入。

```bash
assembly/.venv/bin/python - <<'PY'
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path("data/cases/1864_uniform")
report = json.loads((root / "result.json").read_text(encoding="utf8"))
print(report["outcome"], report["hold"]["stop_normal_sum_N"])
with np.load(root / "start/tap.npz", allow_pickle=False) as a:
    m = pd.DataFrame(a["values"], columns=a["columns"])
    m["seconds"] = report["pickup_s"] + m["step"] / 1920
    print(m.loc[m.seconds.between(176.9, 176.94),
                ["seconds", "packet_z", "filtered_z", "encoder_z", "stage"]])
f = pd.read_csv(root / "finish/trajectory.csv.forces")
turn = f.loc[f.act == 6].copy()
turn["nut_turn_deg"] = np.degrees(turn.spin1 - turn.spin0)
print(turn[["index", "nut_turn_deg", "depth1", "max_stop"]].round(3))
PY
```

### 可以复现到什么程度

- **查看既有结果**依赖文件完整性。按此版校验清单可确认传到另一台机器的原始字节是否相同。
- **在新环境重新求解**使用保存的输入编号、模型、程序、控制工作点和依赖。`run` 会重新计算并对比 11 份关键文件、物理结果与分类。CPU、编译器、数学库和浮点顺序都会影响接触动力学，不能保证任意平台逐位一致。
- `scripts/reproduce.py` 返回 0 表示指定检查均匹配。返回 2 且输出“存在复现差异”时保留新运行，先看第一次分歧在图像、抓持、寻键还是螺纹阶段。若命令行参数有误也可能返回 2，需结合输出判断。运行中止或输入、软件文件有误会单独报错。**复现一个卸载反例也可以得到匹配结果。** 这说明反例被复现，对应的止口仍有失载。
- 原始档案的 `.mjb` 和各类检查点用于归档验证。跨电脑请从托盘重新运行。需要试验 `--branch` 或 `--reuse` 时，用自己刚计算的运行目录作为来源，避免误用来自其他构建的二进制状态。
