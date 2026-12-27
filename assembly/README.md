# 两相机、三指、带线的地面装配仿真

从托盘第一帧一路跑到旋紧、张指、撤手和三秒保持。全局相机看托盘和试提，腕部相机只拟合圆口中心和轴线。机械手在插座上带着小的轴向压力转动，靠支承力下降和继续让位找入口。控制器看不到两端的键角、各牙面受力或真实插入深度。

## 跑一次完整装配

在本目录打开终端。工作区已经有环境，下面两条命令可以直接运行。首次运行会编译 C++17 代码。每次完整装配请预留数分钟和约 500 MB 空间，长弧实验需要更多。省略 `--out` 时按时间新建目录。

```bash
bash run.sh --out runs/demo
bash run.sh --verify runs/demo
```

结果为 `SEATED_AND_LOADED` 或 `SEATED_THEN_RELAXED` 时，可在本机生成可旋转的三维回放。输出位置选在本次记录目录之外。直接打开生成的 HTML 即可沿实测时轴查看端面、牙面剖视、夹持与撤手。不需要在浏览器中重新求解动力学。

```bash
bash replay.sh runs/demo runs/demo.html
```

打开 `runs/demo/summary.md`。最上面是结论，往下能看到腕力提示、越肩时间和每次转动的指令角、实测腕角、螺母实际转角。**看螺母有没有跟着转**，再看有没有抵达止口、松开、保持。程序正常退出也会留下失败记录。已有输出目录会受到保护，复跑时用新名字。

默认选地面 1864 号。两端相位各自全周随机，入键前实际偏差约 +37°，方向与数值只在事后复核时可知。这个样例专门演示带线可达区内的完整过程。选例不能推算成功率。该版的线束扭转范围假定为 ±45°，有近端理线工装，仍保留线缆的扭转反力。

**独立安装**　在 Linux x86-64 上准备 Python 3.12、venv、g++。下列安装需要可用的软件包源，仿真本身在本机 CPU 上离线运行。回放所需的显示程序和网格已经附在包内。使用独立压缩包时可先在本目录运行 `sha256sum -c --quiet sources.sha256`。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash run.sh --help
```

## 一次只改关心的部分

| 想观察什么 | 命令 |
|---|---|
| 反转退出首牙卡阻的开发例 | `bash run.sh --id 2042 --supply local --out runs/start` |
| 从托盘模拟另一名义错角 | `bash run.sh --id 1864 --offset -15 --out runs/other` |
| 只保存取件、试提与搬运 | `bash run.sh --pickup-only --out runs/approach` |
| 同一持件起点换扫动力，算到接续点 | `bash run.sh --from-grasp runs/approach --seek-n 0.25 --entry-only --out runs/search` |
| 寻键已经到达接续点，继续旋进 | `bash run.sh --reuse runs/search --out runs/tighten` |
| 只改旋紧后卸力的正向力矩，重算后缀 | `bash run.sh --branch runs/demo --hold-nm 0.35 --out runs/end` |
| 研究另一种长行程线束及保握方案 | `bash run.sh --settings preset.toml --id 1867 --supply uniform --out runs/long` |

- `--supply local`、`edge`、`uniform` 是三种来料，前两组相对初相分别在 ±8°、±39° 内，后一组两端独立。`--offset` 只在场景创建时指定名义差，实际抓持仍有误差和滑移。`--no-guide` 去掉理线工装，保留线缆受力。
- `--from-grasp` 从本机同一抓取和接近位开始，可单独改 `--seek-n` 或 `--rate`。换相机、布线、驱动、取件、来料或工装时从托盘重算。`--reuse` 需要先走到旋入前的接续点，同一构建与输入可从已保存的位姿、速度、游隙、线束和控制状态继续。
- `--branch` 需要同一动力学构建、相同步长及相同前缀。开始分歧过早时，用 `--reuse`。没有额外给出配置文件时会继承上游设置。改积分频率（例如 `--sub 4`）会改变接触求解，可用作敏感性试验。换环境、编译器或数值库后需要重新生成本地记录。
- [常用设置](settings.toml)里 `seek_n` 是扫动目标，默认 0.50 N。`run_force = 0` 表示用悬空报文的波动与格宽估计低载区，外加试插目标和复核带的上界。填正数可指定固定低载分类值。实际工作点需要测量，不能把某个值当作传感器精度要求。
- [大角程设置](preset.toml)另假设线束允许 ±205° 扭转、关节冗余调姿、加强握持，并把螺母每段转角降到 28°。实际线束未测。这份配置只能用来检查这些改变合用时的效果。

## 怎样判定结果

| `result.json` 的 outcome | 意义 |
|---|---|
| `SEATED_AND_LOADED` | 有实际止口反力，撤手成功，末三秒止口及牙面持续承载，针位组、几何与其余检查通过 |
| `SEATED_THEN_RELAXED` | 曾抵实并撤手，牙面与针位组保持，止口反力有归零。单列，不计作持续预紧 |
| `INCOMPLETE` | 有撤手记录，但装配证据缺失。查看 `checks` |
| `STOP_…` | 在取件、路径、寻键、旋转或交接阶段中止，查看 `reason` |
| `GRASP_READY` 或 `CHECKPOINT` | 有意只跑到中间检查点 |

约 6 mm 是切换计算阶段的位置。7.85 mm 是名义交接目标。感到持续支承可以提前换抓，太早受阻时会先尝试卸去侧阻。支承信号有可能来自导向面。`release_trace` 另列首个牙面正载相对于首次开指的时刻、张指期间实际支承的重叠与空缺。判断旋入用的是腕部反力、阻扭和编码器进展。几何、螺母自转、止口反力等只用于事后检查。`--verify` 核对档案、反馈、控制报文和计算结论，动力学重放需要再跑一遍。

## 从问题定位到源码

| 部分 | 程序及证据 |
|---|---|
| 圆口、轴线与取件 | [相位独立取样与圆口拟合](twin/pair.py)、[取件](twin/sequence.py)，见 `pickup/prefix.json` |
| 寻键与防卡 | [监测](control/monitor.hpp)、[探边](control/center.hpp)、[寻键](control/seek.hpp)。`start/packets.npz` 是可回放的传感与控制报文，`start/tap.npz` 另含事后诊断 |
| 交接与螺母控制 | [动作表](finish/schedule.py)、[闭环控制](finish/continuous.cpp)。`finish/phases.csv` 的 `turn_cmd`、`spin` 是度，`finish/trajectory.csv` 的 `spin` 是弧度，长度为 mm，沿负 Z 向内 |
| 力学 | [工作牙面](finish/surface.hpp)、[接触求解](finish/plant.hpp)、[游隙与棘齿](physics/coupling.hpp)、[针簧与密封](finish/insert_load.hpp) |
| 离线复核 | [前段](finish/earlier.py)、[装配结果](finish/evaluate.py)、[净空](finish/clear.py)、[档案校验](inspection.py) |

运行条件与完整生效参数在 `input.json`。腕力输入模拟 100 Hz，外环报文为 240 Hz。取件及试提另有观测模型。试验有专用腕部六维力传感、手臂与手指编码器、两路深度图。臂的内部伺服仍使用连续数值。外壁、指垫、线缆、密封、弹片和 128 个针位包含近似模型，存在柔性接触的数值压入、驱动饱和和手内滑移。末三秒只检查短时保持。此程序无实机接口，无法认证电气导通、长期防松或实际设备安全。
