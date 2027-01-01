# 苏州闽航 J599 第五版

J599/26FJ35PN 直式插头与 J599/20FJ35SN 方盘插座，25 号壳、25-35 排列、N 键位。模型标识为 `J599-S5.0`。

[下载完整模型，1.44 GB](https://github.com/dongtian12138/kcgtest1/releases/download/j599-s5.0/J599-S5.zip) · [核查报告，14 页](https://github.com/dongtian12138/kcgtest1/releases/download/j599-s5.0/J599-S5-report.pdf) · [三版读数](https://github.com/dongtian12138/kcgtest1/releases/download/j599-s5.0/J599-S5-summary.csv) · [发布校验值](https://github.com/dongtian12138/kcgtest1/releases/download/j599-s5.0/SHA256SUMS)

![J599 无针空座模型](视图/渲染/样件外形.png)

| 配置 | 金属插针 / 插孔 | 抵肩前峰值¹ | 模型入口 |
|---|---:|---:|---|
| A · 两端空孔 | 0 / 0 | 1.143 N·m | [STEP](总装/J599%20无针空座.step) · [装配接口](装配/A) |
| B · 仅插座装孔 | 0 / 128 | 1.604 N·m | [STEP](总装/J599%20无针带插孔.step) · [装配接口](装配/B) |
| C · 满针 | 128 / 128 | 1.676 N·m | [STEP](总装/J599%20满针.step) · [装配接口](装配/C) |

¹ 取 7,680 Hz 三维检具首次金属抵肩前的驱动峰值。数据未经实物测力标定。A 对应两端空孔的样件。C 是满针算法研究的物理模型基准。控制策略在独立的[装配研究分支](https://github.com/dongtian12138/kcgtest1/tree/975f3d285f84f0e62fcd17e77dea79bccc35a90b/装配接口/程序/辨识/满针统一)维护。

## 取用与校验

**完整复算和 Blender 回放请用 [Release 附件 J599-S5.zip](https://github.com/dongtian12138/kcgtest1/releases/download/j599-s5.0/J599-S5.zip)**。解压后在「苏州闽航 J599 第5版」文件夹内打开 `打开模型.html`，也可运行以下命令校验全部 1,890 个清单条目。

```bash
python3 -B 检验/文件校验.py
```

Git 目录包含第五版全部模型、三套装配接口、STEP 和 FreeCAD 总装、离线检视页、求解与核验源码、材料表和结果摘要。为减少仓库体积，GLB、Blender 文件和 45 个较大的验证归档只随完整包提供。[完整包附加文件](完整包附加文件.sha256)列出这 51 项。GitHub 自动生成的 Source code 压缩包对应 Git 目录。仅校验 Git 目录可在本目录执行以下命令。

```bash
sha256sum --quiet --check Git文件.sha256
python3 -B 程序/复核同轴.py
```

[原始参数](模型/spec.json) · [材料与接触](材料/材料与接触.md) · [复算环境](复算.md) · [八项核查与差异](验证/汇总/八项核对.csv) · [三维记录](验证/三维/三维整圈.csv)

本版采用独立的旋转和轴向游隙、三头工作螺纹、随动黑尾环和四阶对称后止推面。首卡相位按观察定相，内部轮廓、材料和摩擦为工程假设。C 的无夹持撤出试验出现再接触。连接器台架结果不代表机器人完整装配成功率。
