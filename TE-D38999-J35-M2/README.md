# TE D38999 · J35 M2 工程模型

对应 D38999/26FJ35PN 插头与 D38999/20FJ35SN 插座，25-35 排列，128 个触点。此目录保存原工程 TE 参考件以及在其基础上修订的几何、接触模型和零件检具。M2 是工程版本标记。资料来源与网格摘要见 [source.json](model/data/source.json)。

![TE 插头分件与插座](images/stage02.png)

## 从哪里看

| 文件 | 内容 |
|---|---|
| [原始插头 STEP](CAD/01_TE_Reference.step) | TE Connectivity 的 C-YDTS26F25-35PNV001 参考插头。源文件保留原始文件头 |
| [FreeCAD 分件视图](CAD/J35_02.FCStd) | 螺母、五键本体、插针、簧带、插座，按展示间距分离 |
| [内外牙对照](CAD/J35_03.FCStd) 与 [工作段 STEP](CAD/05_ThreadGauge.step) | 三头螺纹局部检具。完整接触使用下方的二进制网格 |
| [针孔剖视](CAD/J35_04.FCStd)、[单针 STEP](CAD/04_Full_Assembly.step)、[阵列 STEP](CAD/06_Register.step) | 代表性针孔、夹簧及 128 位阵列 |
| [静态装合与剖视](CAD/J35_07.FCStd) | 历史姿态下的网格展示，不包含控制过程 |
| [有限元输入](FE/Pin_4.inp) 和 [位移场](FE/Pin_4.msh) | 单独插针的 CalculiX 和 Gmsh 检具，参数见[位移记录](checks/针脚位移对照.csv) |

## 数据与接触

- [connector.npz](model/data/connector.npz) 从原始表面数据逐数组提取插头、连接环、插座、壳体、屏蔽簧带及键位。保留原数组数值和数据类型。高精度外观与求解面分开保存。[working_surfaces.npz](model/data/working_surfaces.npz) 保存工程工作表面。
- [connector.xml](model/data/connector.xml) 提取原 MuJoCo 中的插座、带自由关节的插头和两自由度连接环。保留原位置、质量、惯量、碰撞组和网格。这个 XML 供几何与质量检查，单独加载时不会自动执行外置非凸牙面、针孔和防松接触代码。
- [socket.bin](model/finish/socket.bin) 按小端存储插座和螺母两组工作面，依次为两个 int32 计数、float64 三维坐标、int32 三角形索引。插座 3,618 面、螺母 224,671 面。二者是有边界的接触面，不适合作为闭合加工实体。单位为 mm、kg、s。
- [surface.hpp](model/finish/surface.hpp)、[crossing.hpp](model/finish/crossing.hpp) 和 [insert_load.hpp](model/finish/insert_load.hpp) 保留 M2 牙面与针孔计算。[coupling.hpp](model/physics/coupling.hpp) 保留原工程的关节索引。[coupling_compact.hpp](model/physics/coupling_compact.hpp) 只为连接器子模型调整坐标数量和关节索引，原接触参数未变。[robot.hpp](model/physics/robot.hpp) 只提供刚体变换数学。
- 与基线 4 的关系可按网格与源码分别核对。两者牙面文件相同，M2 补充三角形相交与覆盖检查。此包不含机械臂、手指控制器或整程场景。

## 只读自检

解压后进入此目录。无需读取 J599 目录或原始工程。

```bash
python3 check_model.py
python3 check_model.py --mujoco
```

第一项需要 Python 和 NumPy。第二项在 Linux 下另需 g++ 和 MuJoCo 3.3.7 的 Python 发行包。它编译临时检具、检查环止推和针孔接触、做两次地面重力下单自由度碰牙，不启动装配任务。开发期步长对照见 [impact_reference.csv](checks/impact_reference.csv)，含不通过的试算。

本版保留工程参数及其局限。内部几何、材料、游隙和摩擦没有经过特定实物标定。J599 R1 的台肩和针孔修订没有回填本版。供应商参考件保留其原有出处。
