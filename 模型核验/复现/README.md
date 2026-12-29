# 单独复算对接与防松

在本目录执行。需要 Linux、小端处理器、C++17 和 Python 3.12。本机使用 NumPy 1.26.4、MuJoCo 3.3.7。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==1.26.4 mujoco==3.3.7
.venv/bin/python -B 核验.py
.venv/bin/python -B 核验.py --motion empty
.venv/bin/python -B 核验.py --motion full
.venv/bin/python -B 核验.py --motion empty --phase 60
```

默认独立计算 M2 与 R1 防松项，每圈 9,600 个相位点，并与原整程加载文件上隔离得到的 M2 曲线及原 R1 公式比较。间隔更细的 38,400 点统计另列。`--motion` 会再运行一次同轴螺纹中段往返。empty 表示无针，full 表示装针。按压 2 N、回拉 2 N，驱动侧以 30°/s 参考转速经 10 N·m/rad 的扭簧加载。主动侧行程 300°，换向前暂停。每步的轴向位移和实际环转角由接触动力学决定，退出后不施加定位复位。报表只统计给定插深带内的样本。运行代码用临时目录保存中间流和编译产物。

模型数据提取自[已封存的连接器分支](https://github.com/dongtian12138/kcgtest1/tree/ee23f878a76508af67ec3332a6a5940a8f4b69f1)。M2 的 socket.bin、surface.hpp、crossing.hpp、insert_load.hpp、points.hpp、geometry_data.hpp 逐字节对应 L 定稿。装配程序的手和臂没有放入零件检具。contact_copy.hpp 提取 L 定稿的接触定义，按三自由度检具调整关节索引。独立牛顿法使用与原始仿真相同的 MuJoCo 接触计算并验力平衡。J599 目录只含原项目公开的参数和零件公式。检具用于验证机制。有限刚度、摩擦、质量和齿形未经该实物标定。

[工程内工具](../工具)还可以回读本机封存的全部模型、原始 STEP、传感器与实验材料。上述独立运行不需要这些文件。不同编译器、浮点环境或 CPU 上不承诺动力学轨迹哈希相同。
