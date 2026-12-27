# 事后回放

在上一级目录执行 `bash replay.sh runs/demo runs/demo.html`。导出器先调用同一版程序验证完整的抵实、撤手和保持记录。停机或缺少末段时，直接读该次运行的 `summary.md`。导出不更改档案。

- `export.py` 读取相机、关节、手指和螺母状态。按每 25 ms 取一个实际姿态，并保留阶段边界。与 MuJoCo 的螺母关节变换抽样互检。时间轴显示的是仿真时刻，绘图帧之间插值。端面真实角、载荷分项和深度从事后记录读取。不能凭回放取样判定是否发生短时碰撞。
- `real.npz` 保存来自项目网格的本体、螺母、插座和簧带表面。`meshes` 是手臂和手爪显示表面。线缆只显示工件附近的名义弯曲形状。显示几何不参与动力学求解。
- `bundle.js` 包括 Three.js 和轨迹交互，许可见 [THREE_LICENSE.txt](THREE_LICENSE.txt)。修改前端后可在此目录用下列命令重建。日常生成回放无需执行。

```bash
npm ci
cat scene.js ui.js > viewer.js
node_modules/.bin/esbuild viewer.js --bundle --minify --outfile=bundle.js
```
