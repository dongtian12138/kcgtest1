# 复建 L 版双环境装配

[从这里进入](../双环境基准.md)。请使用自己的 L 版原研究，包含“辨识”中登记的控制器、源码清单、既有运行对照、“工具”“场景”“条件”和“输出”。本包没有分发三指手机械原件。只有模型检视和已核验记录的浏览不需要原 L 研究。

## 建立独立目录

在完整工程包根目录执行。示例按 Linux x64、Python 3.12、MuJoCo 3.3.7、C++17 环境。核验使用断言，勿用 Python 的优化模式。

```bash
python3.12 -m venv .j35
P="$PWD/.j35/bin/python"
"$P" -m pip install -r 装配接口/复验/requirements.txt
L=/path/to/L-study
OUT=/path/to/new-study
"$P" 装配接口/辨识复验.py "$L" "$OUT" --model C --case 9 --frame-data
"$P" 装配接口/辨识复验.py "$L" "$OUT" --model TE --case 5 --frame-data
```

不带 `--case` 时只构建并验证模型。A 是 J599 无针空孔，B 是 J599 无针装孔，C 是 J599 满针，TE 是 D38999 满针。控制保护中止也有原始终态，已完成的输出目录不重复使用。默认保留至少 300 GiB 可用空间。

## 打开新的实手回放

```bash
"$P" 装配接口/装配回放.py "$L" "$OUT" --assets /path/to/node_modules
```

这里的前端构建依赖是 L 使用的 Three.js 0.168 系列和 Linux x64 的 esbuild，原目录包含 `three/package.json` 和 `@esbuild/linux-x64/bin/esbuild`。沿用本机完整的原项目布局时可省略 `--assets`。浏览器打开输出目录下的 `回放/装配对照.html`，点选工况进入实手场景。离线回放保留实际停止位置。

## 数据角色

`核验` 放启动、几何、信号和回放检查，`原始` 是物理流，`记录` 是已复核的姿态和信号，`回放` 是浏览器入口。单独的 60 秒保持记录只在原试验到达保持阶段时生成。整程评分不被后续观察改写。

旧仓库版本的 `复验.py` 与基线 4 输入用于追溯既往研究。当前整程入口是 `辨识复验.py`。请勿把旧控制器跑次并入 L 版。
