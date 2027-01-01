# 电连接器模型 · TE D38999 与 J599

## J599 第五版

[模型与装配接口](J599-S5/) · [完整模型包](https://github.com/dongtian12138/kcgtest1/releases/download/j599-s5.0/J599-S5.zip) · [核查报告](https://github.com/dongtian12138/kcgtest1/releases/download/j599-s5.0/J599-S5-report.pdf) · [固定版本](https://github.com/dongtian12138/kcgtest1/releases/tag/j599-s5.0)

第五版覆盖两端空孔、仅插座装孔和满针三种配置。满针装配研究采用 [S5-C](J599-S5/装配/C/) 作为物理模型基准。完整三维回放和全部验证时序随 Release 附件提供。

## 早期独立模型归档

下表保留两套可分别使用的连接器模型。两者均采用 25-35 排列、128 个触点。版本固定在 [connector-models-v1](https://github.com/dongtian12138/kcgtest1/releases/tag/connector-models-v1)。两个下载包均包含相应的几何、模型参数、接触代码、零件检具和文件清单。

| 模型 | 独立下载 | 查看结构 | 说明 |
|---|---|---|---|
| TE D38999 · J35 M2 | [TE-D38999-J35-M2.zip](https://github.com/dongtian12138/kcgtest1/releases/download/connector-models-v1/TE-D38999-J35-M2.zip) | [FreeCAD 分件图](TE-D38999-J35-M2/CAD/J35_02.FCStd) · [原插头 STEP](TE-D38999-J35-M2/CAD/01_TE_Reference.step) | [原工程接触修复版](TE-D38999-J35-M2/README.md) |
| J599 · R1 | [J599-R1.zip](https://github.com/dongtian12138/kcgtest1/releases/download/connector-models-v1/J599-R1.zip) | [STEP 总图](J599-R1/模型/CAD/J599_pair.step) · [FreeCAD 总图](J599-R1/模型/CAD/J599_pair.FCStd) | [重建方法](J599-R1/依据.md) · [零件验证](J599-R1/验证报告.md) |

只需要一套时，下载对应压缩包即可。J599 的离线剖视页位于解压后的 `视图/J599.html`。文件内容与早期标签的对应目录一致。大文件在 GitHub 页面上可能只能下载，使用本地软件打开。

<img src="TE-D38999-J35-M2/images/stage02.png" width="44%" alt="TE 原工程分件视图"> <img src="J599-R1/视图/总览.png" width="52%" alt="J599 R1 总图">

### 早期版本边界

- **TE D38999** 使用原工程几何，含 TE 参考插头和 J35 M2 接触修复。插座及活动连接环的工作面单独保存。
- **J599 R1** 对应 J599/26FJ35PN 与 J599/20FJ35SN。采用已重建的三头螺纹、五键、双排直纹连接环、针孔、密封及材料近似，保留装齐 128 对触件的设定。
- 两套模型在运行时互不依赖，部分接口和接触计算有共同来源。请按各自目录内的单位、位姿、质量和接触定义使用。均未完成特定实物标定，零件检具结果不表示装配成功率。
- 这两份早期模型独立于 [baseline4 装配工程](https://github.com/dongtian12138/kcgtest1/tree/baseline4)，不包含机器人装配控制、试验分组或实物照片。

### 早期版本自检

在分支根目录可分别执行以下命令。第一组只读几何和参数，使用 Python 3.12 和 NumPy。

```bash
python3 TE-D38999-J35-M2/check_model.py
python3 J599-R1/模型/check_model.py
```

在 Linux 上增加 g++ 和 MuJoCo 3.3.7 后，可追加 `--mujoco` 运行独立零件检具。解压单个包时从解压目录的上一级执行对应命令。重建 CAD、有限元和网页的可选依赖见各模型说明。

[下载压缩包校验值](https://github.com/dongtian12138/kcgtest1/releases/download/connector-models-v1/SHA256SUMS) · [分支内校验值](SHA256SUMS)

将两个压缩包和校验文件放在同一目录后可执行 `sha256sum --check SHA256SUMS`。仅下载一个包时用 `sha256sum --check --ignore-missing SHA256SUMS`。
