# kcgtest1 逐项审查

审查固定在 [9 月 29 日自适应回转发布版](https://github.com/dongtian12138/kcgtest1/tree/1bc81634344334411f403ba05ad67e94ea2b3532)，另查 [master](https://github.com/dongtian12138/kcgtest1/tree/330c54d317077bcb216cedb1f9bbd54ad781d482) 和 12 个分支头。实际回合代码见 [执行提交](https://github.com/dongtian12138/kcgtest1/tree/6df30f18308bcad767bc0b5f46ef80089f7a6bf8)。本文给出 100 项发现，含 339 处引用。多个发现可共用原因或证据。数量无法代表缺陷概率或保证已穷尽所有问题。

[问题表](evidence/issues.csv) · [339 处源码位置](evidence/locations.csv) · [14 个分支快照](evidence/branches.csv) · [回到装配报告](report.md)

以下审查针对旧工程。原审查中按编号引用的旧测试和原始输出属于早期档案，此版保留问题、证据说明、旧提交的源码链接、改法和回归方法。基线 4 的 8 个完整案例见[实验目录](../results/README.md)。

## 如何使用

先恢复可信的判定和中止，再做接触算法及传感接口替换。需要复现旧流程时保持原版，另建独立分支。P0 表示可能让运行、验收或传感前提失效，建议在新一轮整机实验前处理。P1 表示直接影响结果、鲁棒性、成本或可复现性。P2 表示诊断、效率和维护问题。优先级是本次建议。

| 分类 | 条目数 | 含义 |
|---|---:|---|
| P0 | 13 | 优先阻断 |
| P1 | 73 | 在相应模块重构时验证 |
| P2 | 14 | 可并入维护 |
| 实测 | 44 | 已有回合数据、源码计量、本地运行或工具实测。均无实物测量 |
| 反例 | 39 | 通过原函数或最小场景复现边界。不能据此推断发布回合曾发生该故障 |
| 代码 | 17 | 默认配置、调用路径与边界推断。需要用例或资料进一步限定 |

F 组追溯旧实现，适合防止重构重新引入既往问题。独立脚本的缺口不等于全部联合判定失效。特别是 A01 影响事后简化报告，A06 的公开实转角与计划相符，A08 的严格末段检查已有通过记录。D 组只在原模型语义下解释力矩。

## 建议先复核

| 编号 | 发现 | 模块 | 依据 |
|---|---|---|---|
| [A01](#A01) | 入键复核丢失插座朝向，正确对齐也可报失败 | 物理验收与证据 | 实测 |
| [A02](#A02) | 60 帧入键窗口只剩一帧也能通过 | 物理验收与证据 | 反例 |
| [A04](#A04) | 键穿过入口时漏查截面交点 | 物理验收与证据 | 反例 |
| [A06](#A06) | 自适应回转审核记录实测角，却未纳入结论 | 物理验收与证据 | 反例 |
| [A07](#A07) | 接触区域合格无法证明三指共同承载 | 物理验收与证据 | 反例 |
| [A13](#A13) | 原生记录模式下局部复核仍读空的张量接触表 | 物理验收与证据 | 反例 |
| [A14](#A14) | 末指接触记录数混合了无载点与不同被抓部件 | 物理验收与证据 | 实测 |
| [B01](#B01) | 终态判断可接受坏旋转矩阵和错时记录 | 释放与终态确认 | 反例 |
| [C01](#C01) | 入键流程把全部试探偏角覆盖为零 | 视觉、寻键与线缆 | 代码 |
| [H01](#H01) | 根目录跑测试可能把旧版旋紧控制器当成当前代码 | 测试与维护 | 实测 |
| [I04](#I04) | 三指夹紧控制依赖三路额外载荷信息 | 手指、载荷与几何 | 实测 |
| [J01](#J01) | 预检最后阶段按下取消，后续仍可启动完整仿真 | 启动与交付 | 反例 |
| [L05](#L05) | 一次越过编码深度就会锁存，保持中退回仍通过在线交接 | 低速运动与交接 | 反例 |

## 目录

- [A　物理验收与证据](#area-A)　16 项
- [B　释放与终态确认](#area-B)　4 项
- [C　视觉、寻键与线缆](#area-C)　10 项
- [D　螺母、换抓与传动](#area-D)　15 项
- [E　仿真效率与归档](#area-E)　10 项
- [F　旧版插入与停机](#area-F)　7 项
- [G　路径与控制切换](#area-G)　9 项
- [H　测试与维护](#area-H)　8 项
- [I　手指、载荷与几何](#area-I)　6 项
- [J　启动与交付](#area-J)　6 项
- [K　仿真时间与延迟](#area-K)　3 项
- [L　低速运动与交接](#area-L)　6 项

<a id="area-A"></a>
## A　物理验收与证据

<a id="A01"></a>
### A01　入键复核丢失插座朝向，正确对齐也可报失败

**P0 · 实测**　调用方用单位矩阵加平移构造真值插座，场景实际绕 Z 轴转了 20°。发布回合末帧把 20.149333° 当相对角，角裕量为 −19.769017°，35,304 条全部判未入槽。减去本回合纯偏航后相对角为 0.149333°。合成共转测试可独立复现。

**影响**　错误落在运动后的简化报告，不能用该 PARKED 否定独立的五键源几何审查，也不能只改角度就认定整机通过。

**修改建议**　从冻结安装记录读取完整刚体变换，检查轴序和单位，以 inv(T世界插座) 乘 T世界插头后计算。把同一解析器交给两个离线检查器，禁止向在线控制回灌真值。

**验证方法**　相对姿态不变时任意共同平移和旋转不改变角裕量。零角与 20° 共转均应为 +0.397948°。原始逐帧真值可用后重算并保留差异。

**定位**　[run_grasp_lift.py L11108–11120](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L11108-L11120) · [te_body_assembly_scene.py L199–209](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_assembly_scene.py#L199-L209) · [te_foundationpose_handoff_runtime.py L638–671](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L638-L671) · [assembly_task.yaml L652](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L652)

<a id="A02"></a>
### A02　60 帧入键窗口只剩一帧也能通过

**P0 · 反例**　对齐真值时遇到流结束就退出，遇到不匹配就跳过，最后按现有长度截取。60 条指令配 1 条真值、缺中间 1 条，均得到 DYNAMIC_PASS。相等的指令步号也未禁止。

**影响**　截断、漏帧和重放同一帧会把“证据不足”误写成持续成功。此反例针对局部判定，发布数据的 35,304 条有完整数值记录。

**修改建议**　用唯一序号把命令、采样和反馈成对校验。明确命令步与真值步相差一拍的语义，意外缺失、重复、反序均返回 INCOMPLETE，并单列原因。

**验证方法**　分别删首、中、末帧，截为 1、59 帧，重复和倒置索引都不能通过。只有完整配对且达到规定持续时间才计算成功。

**定位**　[te_foundationpose_handoff_runtime.py L649–660](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L649-L660) · [te_foundationpose_handoff_runtime.py L728–749](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L728-L749)

<a id="A03"></a>
### A03　入键简化几何和穿透门限来源混用

**P1 · 代码**　局部检查写死键角、宽度、前缘和圆柱半径，只算十个边点。穿透上限又直接取 collision.contact_offset_m，基线为 50 µm。源几何复核另有键侧壁数值带。

**影响**　碰撞检测参数、接触分离量、截面近似和侧壁几何距离含义不同。改求解器参数会同步改变局部放行条件，模型换版后近似还可能过期。

**修改建议**　把近似留作诊断，绑定源模型摘要和几何生成脚本。分别声明接触生成参数与有依据的评价限值，缺少依据时报告测量值及未知项。

**验证方法**　只变更接触生成参数并回放同一份记录，评价阈值保持不变。校验五个键、偏心、倾斜和部分进入案例。

**定位**　[te_foundationpose_handoff_runtime.py L639–646](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L639-L646) · [te_foundationpose_handoff_runtime.py L670–712](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L670-L712) · [te_foundationpose_handoff_runtime.py L740–749](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L740-L749) · [assembly_task.yaml L26–30](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L26-L30)

<a id="A04"></a>
### A04　键穿过入口时漏查截面交点

**P0 · 反例**　源几何复核仅保留槽口内 z＜0 的原网格顶点。跨越 z＝0 的三角形裁剪后会产生新顶点，侧壁间隙是仿射函数，最小值可落在新顶点上。真实五键网格合成倾斜 0.1°、偏心 0.138 mm、入深 4 mm 再摆正入深 8 mm，原函数通过。第 3 键最小间隙从 +2.483 µm 变为 −3.075 µm，跨过 −2 µm 边界。

**影响**　即使原顶点正确，部分进入期间也可能高估间隙。未拿到该回合逐点档案，无法据此断言它确有额外干涉。

**修改建议**　预计算网格唯一边。每步算槽口两侧边端点的插值交点，和内侧点一起求侧壁有符号最小距离。保留键、面、边、步号和最差点坐标。

**验证方法**　用斜边跨口、恰在口面、完全内外和反向退出测试，和逐三角形裁剪参照结果比较。完整进入段应与原方法一致。

**定位**　[evaluate_source_key_containment.py L30–56](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_source_key_containment.py#L30-L56) · [evaluate_source_key_containment.py L70–75](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_source_key_containment.py#L70-L75)

<a id="A05"></a>
### A05　五键侧壁最差值离数值边界仅约 0.024 µm

**P1 · 实测**　仓库复核记录中第 3 键在步 221173 的最小值为 −1.975941 µm。2 µm 数值带来自另一参考回合的 1.706074 µm 向外取整。按原口径仍通过，余量约 0.024059 µm。

**影响**　单次通过对几何离散、姿态舍入和模型绑定很敏感。该余量既不代表加工间隙，也无法支持鲁棒性结论。

**修改建议**　冻结原阈值，保留最差步附近全精度输入，区分数值误差、模型误差和实体公差。固定几何，分别比较计算精度、时间步和接触离散，报告收敛与不确定区间。

**验证方法**　所有档案均能重建最差键和步号。误差区间跨越限值时单列“边界待复核”，不得据新回合反推放宽容差。

**定位**　[evaluate_source_key_containment.py L57–76](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_source_key_containment.py#L57-L76) · [source_key_containment_review.json L1–57](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/evidence/source_key_containment_review.json#L1-L57)

<a id="A06"></a>
### A06　自适应回转审核记录实测角，却未纳入结论

**P0 · 反例**　计划 +90° 实转 0°、计划 0° 实转 +90°、计划 +90° 实转 −90°，甚至只留一帧，原审核仍接受。它检查候选、关节界和后续抓取标志，未比对实角、旋转采样、阶段数量及顺序。

**影响**　报告无法独立证明执行遵循策略。另从发布数据复算五次实际转角约 89.996°、89.996°、0°、89.987°、0°，本回合与计划相符。

**修改建议**　从已执行旋拧段推导必要交接次数，逐段配对放开、回转、再抓。对相邻旋转增量沿插座轴有符号积分，同时检查端点、离轴摆动、累计路程及采样覆盖。

**验证方法**　四个反例、漏段、乱序、额外整圈和回绕必须被检出。零回转可无旋转阶段，但仍需连续松手和再抓记录。角差容限应预先冻结。

**定位**　[review_return_policy.py L18–78](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/review_return_policy.py#L18-L78) · [adaptive_return_policy_review.json L1–22](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/evidence/adaptive_return_policy_review.json#L1-L22)

<a id="A07"></a>
### A07　接触区域合格无法证明三指共同承载

**P0 · 反例**　螺母复核把所有阶段的接触点按指合并。使用真实 STL 和原面分类器，三指各在不同帧触碰一次，随后旋拧 100 帧完全无接触仍获 accepted。Body 复核中，先合格保持 1,920 帧再无接触搬运 96 帧也通过。

**影响**　这些子报告能描述触点区域，单看结果不能证明持续抓取或无滑移。反例使用合成输入，未证明原回合掉落或所有验收都能被绕过。

**修改建议**　保留区域检查，另算每步各指有效接触、同时承载占比、最长中断、接触冲量、相对滑移。按抓紧、稳定保持、搬运、带载旋转、主动释放分段，明示允许换指的区间。

**验证方法**　上述两例仍可报告表面合法，但不能给出持续承载通过。合法主动松手不误报，短暂掉点按预先定义的证据完整性和接触规则分别处理。

**定位**　[evaluate_source_nut_pad.py L27–81](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_source_nut_pad.py#L27-L81) · [evaluate_visual_body_grasp.py L54–94](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_body_grasp.py#L54-L94)

<a id="A08"></a>
### A08　末端有两套强度不同的物理通过条件

**P1 · 反例**　通用整机复核看最后 2 秒，止挡出现过、128 个夹片同帧出现过即可，两者可以在不同帧成立。独立 3 秒脚本要求逐帧同一组 128 个夹片、止挡、零手接触及原始覆盖。

**影响**　构造止挡和满载错帧、首秒手接触，两例旧检查均通过，严格检查均拒绝。当前联合复核另查严格条件，仓库提供的 2,880 帧摘要也通过。独立调用宽松函数或只读 complete_visual_assembly_verified 容易截断证据链。

**修改建议**　整机最终结果统一组合严格条件，旧 2 秒字段保留为历史诊断。将期望夹片标识集合绑定模型清单，逐帧比较，记录首个失败。

**验证方法**　构造仅前一秒掉载、止挡和满载错开、替换一个夹片、首尾越界样本，最终结论均不可通过。旧报告保留版本。

**定位**　[evaluate_visual_assembly_v1.py L70–95](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L70-L95) · [evaluate_visual_assembly_v1.py L137–155](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L137-L155) · [review_terminal_release.py L13–62](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/four_camera_20260918/review_terminal_release.py#L13-L62)

<a id="A09"></a>
### A09　旋转区间极差会掩盖回退和段间运动

**P2 · 代码**　只拼接 nut_rotation_turn 的相对角做 unwrap 后取峰峰值。区间外的回弹与再抓可以改变净转角。正转、反转再正转也能和单调旋转有相同极差。

**影响**　该字段本意只是范围，若用来对标命令累计角或螺纹进给会误读。原整机物理验收另看止挡等条件。

**修改建议**　保留极差，增加全程连续解缠的净角、正反程总量、各段空回、转角对应轴移和有效导程。掩码用于分段聚合，放在连续解缠之后。

**验证方法**　构造往返零净角、跨 ±180°、中间回退和断流案例。净角、总路程、极差各自正确，断流处禁止猜测整圈。

**定位**　[evaluate_visual_assembly_v1.py L105–109](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L105-L109) · [evaluate_visual_assembly_v1.py L201–204](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L201-L204)

<a id="A10"></a>
### A10　同名 step 跨表代表不同事件

**P1 · 实测**　入键指令和简化后评的 135746…171049 对应物理采样 135745…171048。按前一拍关联，35,304 行的深度和侧移都与 Body 实测位置吻合。按相同步号，在 35,303 个可配对点中有 34,457 个深度差超过 1 nm，末点还会落入卸载阶段。

**影响**　源码此处已显式做 +1 配对。问题在导出字段复用和下游联表，足以歪曲因果次序或延迟估计。不可机械地给所有表平移一拍。

**修改建议**　分别保存 command_boundary、observed_callback、applied_callback、capture、available、consumed，明确时间原点和左闭右开区间。提供唯一的按事件关联函数。

**验证方法**　每张表声明主键和时钟。联表断言步号单调且完整，用位置重算深度、侧移交叉验证，逐一覆盖首末边界。

**定位**　[te_foundationpose_handoff_runtime.py L649–660](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L649-L660) · [te_foundationpose_handoff_runtime.py L696–712](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L696-L712) · [four_camera_perception_session.py L110–129](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_perception_session.py#L110-L129)

<a id="A11"></a>
### A11　子报告没有证明同一回合完成了全部阶段

**P1 · 反例**　整机函数收集阶段顺序却未验证必经阶段。合成连续支持和释放段、给定兼容旧相机分支所需标志和子报告，完全不含旋拧段，独立整机与三秒函数仍可通过。严格释放也只检查夹片数量和集合恒定。

**影响**　复核输入若混入上次结果，函数名与 VERIFIED 容易让人误解覆盖范围。测试未调用额外的联合入口，不能推出全套检查同样通过。

**修改建议**　用任务版本声明合法阶段图和必要事件。以执行段生成换抓和回转清单，要求子报告绑定回合、步区间及输入摘要。检查夹片实体集合与冻结模型相符。

**验证方法**　跳段、重排、错回合、换一组 128 个夹片标识均只能返回不完整。单独的释放检查维持局部作用域。

**定位**　[evaluate_visual_assembly_v1.py L27–34](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L27-L34) · [evaluate_visual_assembly_v1.py L95–110](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L95-L110) · [evaluate_visual_assembly_v1.py L158–200](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L158-L200) · [review_terminal_release.py L34–52](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/four_camera_20260918/review_terminal_release.py#L34-L52)

<a id="A12"></a>
### A12　两阶段人工影像复核存在复用旧输入的可能

**P1 · 反例**　绑定仅覆盖运行路径、进程文件摘要、真值档案大小和修改时间。改动 trace_metadata 和一个子报告后 identity 仍相同。抽帧发现同名 PNG 已存在就跳过，确认步骤只检查已列结果有无 False，未核对完整必需清单。

**影响**　人工确认的三张图与最终数值复核可能来自不同版输入。这里发现的是证据追溯缺口，没有证据表明存档发生过替换。

**修改建议**　生成只读清单，含任务、运行、代码、输入分块、视频、帧号、三张图、各脚本和子结果摘要。确认前重验全部必需键及类型，用新目录原子发布，旧结果保留。

**验证方法**　替换视频、PNG、终态元数据或子报告，漏一个必需键均使旧确认失效。无变化时可免重复扫描大文件，复用写入时计算的分块摘要。

**定位**　[review_current_hand_assembly.py L13–30](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/scripts/review_current_hand_assembly.py#L13-L30) · [review_current_hand_assembly.py L41–52](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/scripts/review_current_hand_assembly.py#L41-L52) · [review_current_hand_assembly.py L62–85](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/scripts/review_current_hand_assembly.py#L62-L85)

<a id="A13"></a>
### A13　原生记录模式下局部复核仍读空的张量接触表

**P0 · 反例**　公开启动命令使用 native-report。记录器保留 poll_headers，tensor_headers 为空。入键子报告却只从后者统计本体穿透和机械臂碰插座。调用原记录器和原评价器，在相对几何完全对准的 60 帧中分别注入 0.20 mm 穿透和手掌碰座，两次都报 DYNAMIC_PASS。双通道记录模式均能拦截。

**影响**　公开子报告两个计数为零，不能由此断言无碰撞。它本身报 PARKED。其他模块仍会利用原生接触，反例没有推翻独立检查，也没有断言原回合真有这两种碰撞。

**修改建议**　按记录来源解码并核对点数、步序和有效性。保留回调穿透与腕力、CAD 复核的各自含义。若存在两个通道，分别统计，任一发现异常均需处理。缺记录返回证据不全。

**验证方法**　同一批空载、有载、接触对象互换、分离量为负和角度正确的记录，切换两种后端与打包格式，禁止空通道当观测零值。保持装置不变，只改接触生成容差，不得改变固定回放结果。

**定位**　[run_invocation.json L33–34](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/evidence/run_invocation.json#L33-L34) · [run_grasp_lift.py L11110–11120](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L11110-L11120) · [evaluate_run.py L750–751](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L750-L751) · [evaluate_run.py L812–832](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L812-L832) · [evaluate_run.py L872–890](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L872-L890) · [te_foundationpose_handoff_runtime.py L683–695](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L683-L695) · [te_foundationpose_handoff_runtime.py L740–754](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L740-L754)

<a id="A14"></a>
### A14　末指接触记录数混合了无载点与不同被抓部件

**P0 · 实测**　terminal_link_object 记录报告点，keys_inside 却直接 all(fingers)。在独立的 9 月变姿中止档案第 14718 步，第一和第二指记录数为 3 和 14，正冲量点仅 0 和 1。对原记录器注入第一指正好零冲量，或第三指只触螺母，入键子判据均通过。

**影响**　有报告、指端对本体有载、三指共同承载以及握持不滑是不同命题。整机另有表面复核和安全检查，不能据此推断历史装配曾滑脱。

**修改建议**　将纯几何入键、逐指本体有载和持续稳定分开输出，核对演员路径、接触部位和时间窗。几何计算不使用在线接触真值。把聚合的报告点数保留作诊断。

**验证方法**　测试对调接触双方、同一指多点、零向量、接错物体、单帧掉点和连续三指有载但相对位姿改变。逐项确认缺失的链路不会被其余证据抵消。

**定位**　[evaluate_run.py L891–934](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L891-L934) · [te_foundationpose_handoff_runtime.py L683–685](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L683-L685) · [te_foundationpose_handoff_runtime.py L708–712](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L708-L712) · [run_grasp_lift.py L10822–10857](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L10822-L10857)

<a id="A15"></a>
### A15　同路径重复接触会覆盖记录并掩盖通道差异

**P1 · 反例**　事件回调与轮询先按四条路径转字典。给同一手掌对壳体送 1 点、0 点两行，原碰撞子判据通过，颠倒顺序则失败。事件端若只剩后一个 0，两边总点数分别为 0 和 1，仍会报告通道相符。

**影响**　多次回调、重用同一碰撞路径或缺行可能使数据看起来完整。发布样帧和另一份中止档案 14,720 帧没有复现这种歧义。不能推断整轮已有误判。

**修改建议**　对齐物理帧和回调身份，按双方的刚体、碰撞体、实例号、事件种类和点数保留重数。原始通道核对通过后才能做聚合。缺少区分字段时对重复条目标记未决。

**验证方法**　对三条报告分别打乱两个通道的顺序，组合 36 对均应通过。逐一删除一条应全部拒绝。另测末行相同但重数、总数或点范围不同。

**定位**　[contact_reports.cpp L12–16](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/native/contact_reports.cpp#L12-L16) · [contact_reports.cpp L49–66](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/native/contact_reports.cpp#L49-L66) · [evaluate_run.py L806–815](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L806-L815) · [evaluate_run.py L892–896](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L892-L896) · [evaluate_run.py L2317–2320](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L2317-L2320) · [evaluate_run.py L2354–2362](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L2354-L2362)

<a id="A16"></a>
### A16　按路径片段识别手指会误授权其它接触

**P1 · 反例**　角色分类在双方的刚体和碰撞体路径中查找手指名字前缀。把掌部与壳体接触的壳体形状命名为 f1Link3_proxy，会记到第一指。对方带另一指名字时，单个点还会让两指的计数都增加。

**影响**　换模型、加入附件或复用零件名可能漏记非授权接触。实际接触在其它子程序中还能单独复核。

**修改建议**　从模型装配时绑定手指刚体的完整身份，先确认哪一方是机器人，再按当时的动作阶段和允许触碰的表面授权。其余接触进入未授权或未决。

**验证方法**　同样的合法接触交换两方应保持原指归属。加入同名前缀、不同层级、别的刚体上的仿冒形状和双指名字，核对拒绝原因和逐指计数。

**定位**　[evaluate_run.py L752–770](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L752-L770) · [evaluate_run.py L923–938](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L923-L938) · [evaluate_run.py L2324–2329](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L2324-L2329) · [evaluate_run.py L2354–2362](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L2354-L2362)

<a id="area-B"></a>
## B　释放与终态确认

<a id="B01"></a>
### B01　终态判断可接受坏旋转矩阵和错时记录

**P0 · 反例**　assess 检查形状和有限性，却未检查正交性、行列式及齐次末行。将旋转元素改为 −2，点积裁剪仍给出合格轴角。15 帧的采集、可用、消费时间一起移早 10 秒，或把决策推迟 5 秒，同样通过。

**影响**　原始 15 帧逐条重算深度零差异，反例证明接口未校验步号与计时关系。文件读取层另查记录一致性，不能替代数值和时钟校验。

**修改建议**　对插座和物体都校验 SE(3)，按记录的时钟原点与物理步长重建采集及消费时刻，检查决策与释放末时刻、最后有效样本年龄。记录冲突返回无效。

**验证方法**　原回合通过，镜像、尺度变形、错误末行、整体错时及过晚决策都拒绝。允许采样时钟的实测浮点漂移，避免强制从零计时。

**定位**　[four_camera_online_completion.py L50–105](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_online_completion.py#L50-L105) · [four_camera_perception_session.py L111–129](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_perception_session.py#L111-L129) · [four_camera_post_entry.py L118–139](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_post_entry.py#L118-L139)

<a id="B02"></a>
### B02　末端观测首尾缺口与帧率、释放边界不完全一致

**P1 · 反例**　首尾容许 0.5 秒，常规周期 0.2 秒。删掉前两帧或最后一帧仍合格，删中间一帧则失败。相同时间戳被静默跳过。相机窗口从 opening_last_step−1 开始，严格物理窗口从 opening_last_step 开始。

**影响**　端点保留延迟余量有其目的。它无法区分正常在途、丢帧和重复冲突，窗口第一帧还可能属于开手终点。

**修改建议**　用实际请求与消费事件表解释每个未消费帧。统一释放区间和阶段标签，边界姿态单列。对采集、可用、消费、决策的时间与序号双重校验。

**验证方法**　中间漏帧、冲突副本和未解释端点缺失均不得静默通过。最后在途帧可按既定因果规则单列，不额外推进仿真。

**定位**　[four_camera_online_completion.py L14–43](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_online_completion.py#L14-L43) · [four_camera_online_completion.py L65–137](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_online_completion.py#L65-L137) · [review_terminal_release.py L13–24](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/four_camera_20260918/review_terminal_release.py#L13-L24)

<a id="B03"></a>
### B03　旋紧载荷证据只取末次滤波扭矩绝对值

**P1 · 反例**　原回合最后决策值为 +1.412289 N·m，最后已下发记录为 +1.405944 N·m。将决策值反号后，0.4 N·m 条件仍通过，改零失败。另一处 350° 后的 2 N·m 停止候选仅要求一个滤波周期，二者作用不同。

**影响**　反向回弹或单点异常也可满足“曾加载”。这里检查的是接口坐标下的传感证据，不能单独推出紧固力矩或机械完成。

**修改建议**　冻结旋向、反作用正负和力矩参考点。按连续负载窗检查符号、持续时间、有效采样与回退，区分已执行步与触发停止但未下发的决策步。保护停机不得因平滑而延后。

**验证方法**　原末段满足示例的连续 10 个已执行采样。反号、仅最后一帧尖峰、跨段混用均进入复核。窗长仅为示例，需用独立数据标定。

**定位**　[te_coaxial_nut_interval.py L297–311](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L297-L311) · [four_camera_online_completion.py L128–155](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_online_completion.py#L128-L155) · [te_local_interface_following.py L489–494](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L489-L494) · [late_load10ms_recipe.json L53–58](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/improvements_20260916/config/late_load10ms_recipe.json#L53-L58)

<a id="B04"></a>
### B04　完成状态在控制流程、传感判断和事后回放之间换义

**P1 · 代码**　先存 controller_sequence_completed，再把 completed 赋为传感判断。回放版判断可参与后验通过。兼容旧回合时，代码还通过查找旧文件中的特定字符串推测采样规则。

**影响**　已有字段保留历史，读取单一布尔量或进程退出码仍可能把“动作执行完”“历史在线通过”“新判据回放通过”“物理审查通过”互相替代。

**修改建议**　为每一层定义独立不可变状态及版本，汇总函数只组合明确的必需项，保留原失败原因。把旧版字段迁移收敛到按版本解析的适配器。

**验证方法**　构造在线失败而回放通过、释放成功但前段失败、物理档案缺失和旧版本，状态逐项如实反映。回放不能改写历史在线结论。

**定位**　[four_camera_post_entry.py L115–143](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_post_entry.py#L115-L143) · [evaluate_terminal_completion_sensors.py L29–70](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_terminal_completion_sensors.py#L29-L70) · [evaluate_visual_assembly_v1.py L16–33](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L16-L33) · [evaluate_visual_assembly_v1.py L163–179](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/evaluate_visual_assembly_v1.py#L163-L179)

<a id="area-C"></a>
## C　视觉、寻键与线缆

<a id="C01"></a>
### C01　入键流程把全部试探偏角覆盖为零

**P0 · 代码**　运行入口重写 trial_wrist_offsets_deg 为单元素零，又强制选择 retract_rotate_probe。活动配置虽然列有 −10°、+10° 和 0.5°/s，实际受阻即进入最后退离，另一个恒向扫描分支不会运行。

**影响**　已具备的横向和倾角导纳可以缓解接触，当前主流程无法主动纠正未知周向错键。只改 YAML 里的扫描端点不会改变这条执行路径。

**修改建议**　将策略、行程、时间和载荷契约设为一份显式输入。接触后先导向和调平，确认停滞再有限往返，发现下沉就停转复核，遇卡先卸载，次数用尽交给退出状态。

**验证方法**　对未对准正负两种方向都检查实际转角、触发条件、退出原因及累计转动。重放旧档依然采用原策略。

**定位**　[te_body_key_entry.py L45–54](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_key_entry.py#L45-L54) · [assembly_task.yaml L46–69](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L46-L69) · [te_foundationpose_handoff_runtime.py L521–578](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L521-L578)

<a id="C02"></a>
### C02　三次视觉对准要求把平移和全角误差压到很小

**P1 · 代码**　初次放行要求三维中心差不超过 0.05 mm 且总姿态差不超过 0.10°。超出纠正区时把三维差与 XY 上限比较，总角差与倾角上限比较，绕轴转动也消耗了倾斜预算。

**影响**　视觉观测和目标都来自估计链，小残差可以来自共有偏差。轴向、横向、倾角和周向误差的物理可消化范围不同。

**修改建议**　在插座坐标系分别估计四种误差及不确定度，按实验验证的捕获范围决定复看、重定位或试插。安装标定漂移须独立检查。保留最终物理公差。

**验证方法**　只改变绕轴偏差时不会触发倾斜越限。给两路输入注入共有平移和独立外参误差，统计误放行、拒绝、保护退出和真实入键结果。

**定位**　[te_body_key_entry.py L224–267](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_key_entry.py#L224-L267) · [four_camera_body_transport.py L238–256](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_body_transport.py#L238-L256)

<a id="C03"></a>
### C03　第二次观键在已接近零误差时可能放大偏差

**P1 · 实测**　公开回合第二帧的事后剩余修正量为 +0.046110°，视觉给出 −0.103619°，实际进入入键段后剩余 +0.149258°。方向记忆用第二次测量覆盖首次结果，后面的五自由度观测不能测轴向滑移。

**影响**　这个回合仍成功。该例说明一次更晚的读数不保证更准确，不能用时效代替可信度或声称轴向滑移受到连续观测。

**修改建议**　比较新旧方向的圆周残差、有效可见弧和匹配歧义。小于可分辨误差时不反复追零，用有界接触搜索消化剩余量。大分歧拒绝或换视角。

**验证方法**　冻结现有两帧和动作时刻，叠加装夹滑移、偏差和遮挡。记录粗调后的误差与复看后的误差，不允许读取事后真值决定是否修正。

**定位**　[two_key_alignment_review.json L29–73](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/evidence/two_key_alignment_review.json#L29-L73) · [key_direction_memory.py L55–86](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/key_direction_memory.py#L55-L86) · [four_camera_body_transport.py L215–255](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_body_transport.py#L215-L255)

<a id="C04"></a>
### C04　掌心深度拟合对噪声和常偏的失效方式不同

**P1 · 实测**　原函数默认平面内点带 20 µm，掌心模块要求抽样支持率至少 0.45。回放最后 15 帧，单帧独立加入标准差 15 µm 的高斯深度扰动后 15 帧都被拒。加恒定正负 25 µm 偏差时均可拟合，整窗终态转为未确认。

**影响**　这是一段仿真深度帧的条件回放。相同实验中 50 和 100 µm 量化反而通过，不能把某一个数当成现场传感器规格，也无法通过多保留几位小数解决系统偏差。

**修改建议**　按像素足迹、距离与实测噪声预测观测置信度，分开重复性与系统误差。去掉掌心相机后需重新设计就位证据，低可信度应返回无法确认。

**验证方法**　复验原帧，分别加入偏差、相关噪声、边缘缺测、量化、外参漂移。已知未坐到底的对照不能因放宽拟合门限变为通过。

**定位**　[te_plug_five_dof_geometry.py L61–113](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_plug_five_dof_geometry.py#L61-L113) · [te_plug_five_dof_geometry.py L391–431](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_plug_five_dof_geometry.py#L391-L431) · [palm_five_dof_tracking.py L25–33](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/palm_five_dof_tracking.py#L25-L33) · [four_camera_online_completion.py L103–140](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_online_completion.py#L103-L140)

<a id="C05"></a>
### C05　相机数量、观测次数和特定演示被写成同一验收

**P1 · 代码**　活动机架为全局一、全局二、掌心、腕部。复核还要求恰好两次观键、两次都来自同一个固定的第二全局相机、粗转不少于 10°、五路录像。额外一路是展示视角。

**影响**　本来对准、无需大动作或只用两台相机的新方案可能装配正确却过不了旧复核。旧报告的价值是复现指定场景。

**修改建议**　保留旧复核以比对历史。新验收按任务正确性、传感器权限、观测有效性、录像证据分别判定。只允许一个固定全局和一个腕部光学通道，同一相机复看可计多帧。

**验证方法**　一组起始已对准，一组需要复看，一组关键几何不可见。前两组不要求故意转 10°，第三组必须拒绝。检查相机标识及帧来源，禁止旧观测串入。

**定位**　[assembly_task.yaml L645–652](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L645-L652) · [four_camera_two_key_high_global1.yaml L1–31](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/two_key_20260919/four_camera_two_key_high_global1.yaml#L1-L31) · [review_two_key.py L68–90](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/two_key_20260919/review_two_key.py#L68-L90)

<a id="C06"></a>
### C06　全局图像和腕部图像能分担定位，但搬运后的轴向滑移仍是盲区

**P1 · 实测**　原全局机位下，桌上插头最窄外露键带的乐观投影只有 1.78 像素。原机位复用的候选呈现姿态距镜头约 228 mm，前端法向与视线夹角约 42°。腕部能在已有深度帧读到五个槽。

**影响**　从初始俯视图硬推隐藏键位不可靠。主动呈现需要运动时间、抓持稳定、焦距与最近工作距离支持。遮挡固定时多帧也可能缺同一个键。

**修改建议**　全局相机做粗定位，提起后把插头端面呈给同一全局相机，腕部另看插座。FK 传递相对位姿，允许短暂复看。有滑移风险就扩大不确定度，超过经验证范围停止重定位。

**验证方法**　对同一机位测视场、遮挡、关节余量与运动路径，分别报告估计拒绝和最终入键。手、支架、线缆的实际干涉和抓持滑移需另验。

**定位**　[te_rgbd_camera_global_e50_v1.yaml L8–27](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/config/te_rgbd_camera_global_e50_v1.yaml#L8-L27) · [four_camera_rig.py L32–57](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_rig.py#L32-L57) · [key_direction_memory.py L70–106](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/key_direction_memory.py#L70-L106)

<a id="C07"></a>
### C07　墙钟计算时间进入仿真观测可用时刻

**P1 · 代码**　掌心每次同步计算用 perf_counter 计时，再把实测耗时与名义传感延迟相加。一次只挂起一帧。固定全局插座定位也把处理墙钟耗时作为可用时间的一部分。

**影响**　同一随机种子在不同负载、CPU 或实现下会消费不同的帧，连控制轨迹都可改变。比较提速前后的成功率时容易掺入时序变化。

**修改建议**　分别设置可复现时钟模式和实机延迟分布模式。固定采样、可用、消费、过期规则，日志单记实际墙钟成本。标定前禁止宣称硬件实时性。

**验证方法**　同一延迟序列下对 CPU 人工加负载，所有消费步号一致。切换为实测分布时单独报告尾延迟、丢帧、乱序与拒绝率。

**定位**　[four_camera_perception_session.py L171–207](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_perception_session.py#L171-L207) · [four_camera_global_localization.py L14–57](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_global_localization.py#L14-L57) · [four_camera_online_completion.py L110–124](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_online_completion.py#L110-L124)

<a id="C08"></a>
### C08　退离完成和入键捕获均缺少独立的运动证实

**P1 · 代码**　旧退离要求间隙误差小于 30 µm 且合力低于 0.05 N。备用扫描逻辑在首次触碰后，深度增加 0.15 mm 且瞬间轴力较低即锁存捕获。当前单试探流程到编码深度后固定等待 0.5 s。

**影响**　退离可能受偏置和量化阻碍。倒角滑入、抓持弹性释放或倾斜摆正都可能造成暂时下沉。代码本身也明确要求另做物理复核。

**修改建议**　将下沉视作候选，暂停转动、低力续推、验证持续进给和载荷，再切换深插。卸载用带滞回的力与实际退距共同确认，禁止带较大侧力反转。

**验证方法**　构造接触回弹、浅槽误入、进给后卡死、编码器量化和延迟。一次力降或单帧深度跳变不能宣布成功。

**定位**　[te_foundationpose_handoff_runtime.py L492–529](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L492-L529) · [te_foundationpose_handoff_runtime.py L539–579](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L539-L579) · [assembly_task.yaml L69–96](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L69-L96)

<a id="C09"></a>
### C09　只看接触搜索角会漏掉搬运中的线缆扭转需求

**P1 · 实测**　从抬升保持结束到入键前，抽取 6,202 个原编码器姿态。第七关节净变约 −151.39°，沿名义工具局部 Z 投影累计约 −200.12°，首末最短方位差约 160°。原配置不含电缆。

**影响**　上述三个数含义不同，均不能直接换算成真实应变。按当前逆解分支就地继续，单向约 +186° 或 −174.5° 到第七关节界。不能默认一圈可达。

**修改建议**　从来料方向开始管理余扭，比较分度、重抓和松弛导缆。把接近、呈现、预对准、搜索和退出全部积分，检验旋转余量和线缆路径。触碰中只开放剩余安全小弧。

**验证方法**　验证任一阶段提前消耗转动预算时能拒绝搜索。跨 ±180° 不丢圈，扭矩超限或松弛不足时须停止并上报。

**定位**　[assembly_task.yaml L99–106](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L99-L106) · [four_camera_body_transport.py L215–256](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_body_transport.py#L215-L256) · [te_foundationpose_handoff_runtime.py L591–617](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L591-L617)

<a id="C10"></a>
### C10　力觉采样率和滤波不可随仿真步长一起粗放下调

**P1 · 实测**　用原回合前 8,000 个入键自由接近样本，去均值后按 50 ms 一阶滤波。960 Hz 的横向峰值约 0.022 N，直接抽成 240 Hz 时相位最坏约 0.192 N，四样本均值后抽取约 0.020 N。

**影响**　高频残差混叠可产生假碰撞，导致不必要停机或导纳漂移。这里只测了该仿真信号，不代表腕力传感器的真实频谱。

**修改建议**　保留原始保护通路。根据传感器响应先做因果抗混叠滤波，再降频用于决策，同时记录群延迟和数据年龄。物理步长独立做收敛检验。

**验证方法**　比较不同采样相位、噪声谱和时延下空载误报、闭环成功率与峰值。阻塞时限不能因减频失效。

**定位**　[te_foundationpose_handoff_runtime.py L388–415](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L388-L415) · [te_foundationpose_handoff_runtime.py L440–463](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L440-L463) · [assembly_task.yaml L91–98](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L91-L98)

<a id="area-D"></a>
## D　螺母、换抓与传动

<a id="D01"></a>
### D01　旋紧有三套参数来源，主文件不能单独说明执行行为

**P1 · 实测**　有 coaxial_interface_recipe 时入口转入同轴实现。主文件保留梯形、加速度 8.75°/s² 和关节 0.2 rad/s。该回合按五次曲线、加速度上限约 45.62°/s² 和配方关节上限 0.9 rad/s 工作。初段和晚段轴向上限分别 1.5、3 mm/s，平面 1、2 mm/s。

**影响**　只读 YAML、调旧函数或比较同名字段会误判真实约束。两段采用不同上限有其来源，旧字段未注明作用域。

**修改建议**　启动时解析一份带来源行号和单位的生效配置，禁止不相容的字段组合。按策略分开旧回放和当前配方，执行前逐项列出生效值和被覆盖值。

**验证方法**　六段逐点复现角度、修正和下发前平移请求。两个 90° 完整行程均为 3.375 秒。切换配置必须改变生效摘要或报未使用。

**定位**　[assembly_task.yaml L193–246](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L193-L246) · [assembly_task.yaml L350–351](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L350-L351) · [assembly_task.yaml L624–632](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L624-L632) · [te_body_nut_rotation.py L100–106](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_rotation.py#L100-L106) · [te_local_interface_following.py L39–59](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L39-L59) · [te_coaxial_nut_interval.py L29–49](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L29-L49) · [te_coaxial_nut_interval.py L135–144](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L135-L144)

<a id="D02"></a>
### D02　展示的力目标和实际轴向控制律脱节

**P1 · 实测**　代码先按力目标算速度，活动分支又按每圈 7.62 mm 的导程以及捕获后的力偏差重算。导程数值出现两次，平衡柔量为 0.01 mm/N、时间常数 0.2 s、修正上限 0.3 mm。12,686 个已执行点均可按此独立重建。

**影响**　记录的 force_reference_n 不能当跟踪目标。按它计算闭环误差或自适应调参，会优化一个已被覆盖的中间量。早期未咬合时导程前馈还可能超前。

**修改建议**　显式区分接触建立、导程预测、负载修正与止挡四种状态。导程来自连接器规格及实测，尚未确认啮合时冻结累计进给。只记录实际参与控制的目标、修正与饱和状态。

**验证方法**　按真实偏载和命令离线重算，替换导程应只需改一处。补咬合延迟、空转、回弹及小幅螺距偏差实验，不能靠加力补偿空转。

**定位**　[te_local_interface_following.py L403–452](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L403-L452) · [te_local_interface_following.py L567–578](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L567-L578) · [late_load10ms_recipe.json L61–70](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/improvements_20260916/config/late_load10ms_recipe.json#L61-L70) · [visual_assembly_v1_rotation_reference.json L12–18](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/config/visual_assembly_v1_rotation_reference.json#L12-L18)

<a id="D03"></a>
### D03　位置反馈使平面和轴向速度长时间饱和

**P1 · 实测**　planar_hold 会清零平面导纳速度，固定轴心仍以 20/s 追踪。12,686 步中 7,038 步平面限幅，3,298 步轴向限幅。第二段平面连续约 998 ms，轴向约 764 ms。峰值需求约 13.80、13.52 mm/s。

**影响**　若参考继续前进而执行器限速，误差会积累。观察到虚拟旋转中心平面误差 771 帧大于 0.25 mm，最大约 0.690 mm。这不代表插头偏心或某个实际硬限被突破。

**修改建议**　先降低轴心误差或调慢公用进度时钟，达到饱和时按可实现位移回写参考，退出时限斜率。保留原有保护。删去当前分支不生效的平面柔量运算。

**验证方法**　记录饱和占比、最长连续时间、实际中心与载荷峰值。对照时保持相同几何、速度上限和停止条件，不能只靠放宽上限减小饱和。

**定位**　[te_local_interface_following.py L453–471](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L453-L471) · [te_local_interface_following.py L520–543](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L520-L543) · [initial_load10ms_recipe.json L19–44](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/improvements_20260916/config/initial_load10ms_recipe.json#L19-L44) · [late_load10ms_recipe.json L19–44](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/improvements_20260916/config/late_load10ms_recipe.json#L19-L44)

<a id="D04"></a>
### D04　关节求解收敛和任务跟踪误差是两回事

**P1 · 代码**　BVLS 用名义关节目标 self.arm 计算余量，用实测构造雅可比。求解成功后直接积分。角速度乘 0.05 m 特征长度，残差最后三项未还原。真实回合平移解残差峰值约 0.40 µm/s，对应已经限幅的请求。

**影响**　极限附近可能有合法最小二乘解但无法完成任务。日志若把加权角残差直接当 rad/s，会少计 20 倍。数据支持先查限幅上游。

**修改建议**　用实际与目标的较紧余量、实测速度和可用制动距离给关节设界。输出原始单位的求解残差、未限幅需求缺口和真实跟踪误差，持续偏差触发降速或复核。

**验证方法**　测试贴近软限位、突发负载、低秩雅可比、不可达速度。验证六个物理单位及不可行时参考停止累加。

**定位**　[te_local_interface_following.py L525–565](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L525-L565) · [te_local_interface_following.py L574–581](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L574-L581) · [te_nut_motion.py L121–136](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_nut_motion.py#L121-L136)

<a id="D05"></a>
### D05　下发角、累计角、段号和时长存在歧义

**P1 · 实测**　六段 CSV 的 stroke 都为 0，cumulative_commanded_turn_deg 是本段角。另一个累计字段最终为 357.466°。请求之和 393.112° 包含提前终止的未执行部分。第六段报告的 commanded_rotation_duration_s 约 0.747 s，实发 331 步约 0.345 s。

**影响**　若按字段名直读会判断转过一圈、超预算或持续时间足够。螺母的实际物理滑转仍需另外观察。

**修改建议**　定义单一段号和全局命令序列，分别保留计划、判定候选、实际下发、关节积分、可观测输出和后验物体转角。按有效步数算实际时长。

**验证方法**　六段分组与步号连续。第六段单段发出约 1.877°，累计约 357.466°，请求之和不能进入实际预算或到位结论。

**定位**　[te_coaxial_nut_interval.py L148–159](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L148-L159) · [te_coaxial_nut_interval.py L278–309](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L278-L309) · [te_local_interface_following.py L190–194](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L190-L194) · [te_local_interface_following.py L567–574](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L567-L574) · [te_body_nut_continuation.py L124–143](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_continuation.py#L124-L143)

<a id="D06"></a>
### D06　触发提前换抓的那一帧不会写入已执行轨迹

**P1 · 实测**　第三、四段的停止判定用约 90.110、90.003 N，已下发 CSV 峰值约 89.98、89.83 N。第五、六段由弹性余量触发。控制更新和判定先于 advance，判定跳出时未下发候选，controller.records 却保留该值。

**影响**　仅翻查轨迹找不到触发瞬间，直接使用最后决策值也可能误作执行结果。旧结果文件另存了 early_regrasp，计量差异可以解释。

**修改建议**　保存决策事件表，含传感器样本号、控制求值号、是否发出、拒发原因与最后实际动作号。停止动作与观测事件一同持久化。

**验证方法**　逐段重建同一时刻的决定与动作，含触发后未执行的样本。发生采样丢失或记录缺口必须标为证据不足。

**定位**　[te_coaxial_nut_interval.py L149–159](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L149-L159) · [te_coaxial_nut_interval.py L207–265](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L207-L265) · [te_coaxial_nut_interval.py L278–309](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L278-L309)

<a id="D07"></a>
### D07　提前换抓时的制动约束只覆盖瞬时驱动力

**P1 · 实测**　第三段退出时末条曲线速度仍约 39.94°/s，关节速度指令峰从 0.668 变为 0.050 rad/s，前馈同时撤下。第 243635 步单关节模型力矩相邻差约 103.0 N·m，卸载窗内峰值 99 N·m，六段均未发现该窗力矩裁剪。

**影响**　有限制动力矩保护值得保留。该次手基座角位移很小，但命令切换急剧，柔性指、线缆或有时延的设备可能响应不同。103.0 记录的是两帧的差值，峰值应另查。

**修改建议**　正常换抓按剩余关节、受力和弹性余量预测制动，连续衔接末速度和已估计负载，再释放前馈。紧急保护保持独立并能立即优先接管。

**验证方法**　新增跨段速度、加速度、力矩变化、制动距离、残余手转角和回弹验证。不得以平滑为理由延后硬停。

**定位**　[te_coaxial_nut_interval.py L229–265](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L229-L265) · [te_body_nut_reindex.py L159–175](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L159-L175) · [te_body_nut_reindex.py L251–274](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L251-L274) · [te_nut_motion.py L10–32](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_nut_motion.py#L10-L32)

<a id="D08"></a>
### D08　腕部合力矩与插合面扭矩容易被混用

**P1 · 实测**　旧腕部参考 1.380577 N·m 在 11,726 点被超过，全部处于明确的记录模式。补偿后腕部合力矩峰 35.72 N·m，换算至虚拟旋转中心的滤波轴向扭矩峰约 1.694 N·m。最高腕力约 99.39 N。

**影响**　原回合不因此自动违规。两类量的参考点、轴分量、重力补偿与时间滤波不同，旧研究参考和 110 N 等也不能直接当真机授权值。

**修改建议**　建立带时戳、测点、坐标系、过滤器和校准版本的力旋量类型。原始传感器量程、机械臂和手部硬保护、工艺监测与成功判断独立。

**验证方法**　通过已知偏心力、纯扭矩、动态惯量和失去去皮的合成输入，验过符号、单位、作用点和平移项。回放时逐条列出生效的停止门。

**定位**　[assembly_task.yaml L581–588](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L581-L588) · [run_grasp_lift.py L5300–5315](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L5300-L5315) · [run_grasp_lift.py L5421–5434](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L5421-L5434) · [te_body_nut_rotation.py L42–79](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_rotation.py#L42-L79) · [te_local_interface_following.py L472–489](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L472-L489)

<a id="D09"></a>
### D09　传动限幅后的零饱和标志掩盖了限幅需求

**P1 · 实测**　运行时 native_capped_drive 为真，先把末点 PD 估计裁到边界，再用“超过边界加容差”写 drive_saturation。f1j1 在第四段有 47 点的未裁估计达到或超过 1 N·m，峰值 1.09952 N·m。该点弹簧部分约 0.92715 N·m。

**影响**　旧代码另有 native_drive_clipping_predicted，公开指部 CSV 不含此列。零标志不能证明没有限幅需求，也不能由模型估计宣称实物电机过载。

**修改建议**　分别导出未裁估计、裁后估计、是否贴边、预测裁剪、实测来源和不可用原因。用连续贴边、弹性余量、角速度与温升代理联合判断是否继续保持。

**验证方法**　四条传动逐点重算裁后值与导出值一致。对 47 点保留时间和分量，分别测试马达输入限、传动限、实测值不可用。

**定位**　[te_hand_mechanism_runtime.py L247–273](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_hand_mechanism_runtime.py#L247-L273) · [te_worm_drive.py L191–231](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_worm_drive.py#L191-L231) · [te_coaxial_nut_interval.py L245–259](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L245-L259)

<a id="D10"></a>
### D10　马达子步能量闭合不能替代完整输出端功的验证

**P2 · 实测**　按公开位置、速度重算，马达隐式子步残差接近浮点舍入，输出端累计有符号残差仍有差异。f2j1 约 −0.01777 J，可以分解为输出离散、位移速度不一致与限幅项。

**影响**　用单一累计残差容易正负抵消。负残差不能单独判为失稳或实测能量异常。

**修改建议**　保留分裂积分的分项平衡式，分阶段同时报告绝对和、峰值、符号、缩短步长后的变化。需要真实扭矩时不得以投影关节反力充当独立测量。

**验证方法**　独立重算各分量与合计之差。做有负载、静摩擦转动、换向、饱和、时间步减半试验，检查收敛和量纲。

**定位**　[te_worm_drive.py L191–231](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_worm_drive.py#L191-L231) · [te_hand_mechanism_runtime.py L248–260](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_hand_mechanism_runtime.py#L248-L260)

<a id="D11"></a>
### D11　最短空手回转会优先于下一段可用余量

**P1 · 反例**　选择器以绝对回转角为首要目标，零度能解就不看其他候选。构造候选时，零度路径只剩 0.0001 rad，另外两条有 0.5 rad 仍不比较。真实回合有余量，预览只验证下一段关节可达。

**影响**　这是当前目标函数的必然结果。靠近限位或接触扰动较大时，极小余量可能令后续实际负载轨迹不可执行。

**修改建议**　先依据制动距离、测量不确定度和载荷变形筛除余量不足的预案，再在等效相位中按耗时、扭转和余量择优。检查实际再抓姿态与下一段负载边界。

**验证方法**　保留 90、90、0、90、0 的历史对照。极小余量案例应报告风险或改选，所有候选失败须停。旋螺母的 90° 等效性不适用于五个非对称导键。

**定位**　[te_phase_equivalent_reindex.py L22–84](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_phase_equivalent_reindex.py#L22-L84) · [te_body_nut_reindex.py L396–447](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L396-L447) · [te_body_nut_continuation.py L125–147](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_continuation.py#L125-L147)

<a id="D12"></a>
### D12　候选回转把普通运行错误一起当作路线不可达

**P1 · 反例**　选择器会捕获任意 RuntimeError。让零度候选报告一项模拟的数据解析故障，选择器仍继续采用另一候选。带错误码的 IK 异常则有更精细的处理。

**影响**　通用异常可能掩盖传感、场景或计算器故障，预期的候选淘汰和必须停止的运行故障进了同一条路。

**修改建议**　只捕获明确的碰撞、关节边界和 IK 不可达类型，其余异常保留调用栈和输入摘要，交给监督层停止。

**验证方法**　关节不可达可换候选，数据失效或模型错误必须中止。故障发生后不能继续消费旧计划。

**定位**　[te_phase_equivalent_reindex.py L45–75](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_phase_equivalent_reindex.py#L45-L75) · [te_body_nut_reindex.py L403–428](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L403-L428)

<a id="D13"></a>
### D13　用累计指令跨过 80° 推断螺母到达止推面

**P1 · 代码**　复抓时累计指令达到 80° 就按本体轴向加入固定 0.5 mm 补偿，手的返回偏航被保留，记录明确没有直接测螺母偏航。模型有 1 mm 工作窜量，限位另留余量。

**影响**　若未咬合、线缆拉动或指垫滑动，名义相位和轴向位置不再等于零件状态。临界值两侧还存在 0.5 mm 的目标跳变。

**修改建议**　保留螺母轴向和相位的区间估计。以编码器、负载和端面相对位移交叉确认止推接触，否则轻触复核或暂停复抓。

**验证方法**　在 80° 两侧、不同螺母相位和轴向浮动位置进行独立夹持试验。比较误抓、提前碰撞和漏检率，保留未观察到标志。

**定位**　[te_body_nut_regrasp.py L243–268](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L243-L268) · [assembly_task.yaml L169–186](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L169-L186) · [assembly_task.yaml L206–213](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L206-L213) · [te_nut_motion.py L266–311](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_nut_motion.py#L266-L311)

<a id="D14"></a>
### D14　空手再抓前的卸载确认缺少连续有效时间

**P1 · 反例**　同轴卸载的 192 步保持三根输入轴，重力以外的接触前馈移除，之后才张手。开手保持段每步重算 ready，结束时取最后一次。480 次构造观测中前 479 次带载，仅末点落在容差内，点判据会给出就绪。

**影响**　这是单点判据反例。运行中还会检查几何和其他保护，最终三秒也有独立物理审查。该单点本身不能证明中途换抓已经稳定卸载。

**修改建议**　让无干涉、各指残余力矩、速度和有效时间戳在连续窗口内同时成立。再次触碰立即清空。区分保持输入、释放前馈、打开、自由四个阶段。

**验证方法**　注入末点过零、间歇接触、丢样、反向回弹和持续空手。原回合按每次复抓独立核验，不可只看最终一次释放。

**定位**　[te_body_nut_reindex.py L251–274](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L251-L274) · [te_body_nut_reindex.py L295–336](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L295-L336) · [te_nut_motion.py L223–233](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_nut_motion.py#L223-L233) · [assembly_task.yaml L394–417](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L394-L417)

<a id="D15"></a>
### D15　速度限幅的坐标系允许镜像矩阵

**P1 · 反例**　bound_interface_velocity 校验了正交性和有限值，未要求行列式接近正一。输入 diag(−1,1,1) 仍可返回速度。力旋量变换还有仅检查形状的入口。

**影响**　手性翻转会破坏叉乘、旋向和力矩解释。这里是单函数输入反例，未观察到历史回合使用了镜像。

**修改建议**　所有感知、控制、离线和设备适配共用刚体变换类型。明确右手坐标、原点、单位和时间，成对检查力旋量与速度旋量变换的功率守恒。

**验证方法**　镜像、零矩阵、非有限数、比例缩放和错误末行均拒绝。绕 Y 旋转 180° 必须通过，它的行列式为正一。

**定位**　[te_nut_motion.py L121–136](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_nut_motion.py#L121-L136) · [te_body_nut_rotation.py L42–61](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_rotation.py#L42-L61) · [four_camera_online_completion.py L50–105](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_online_completion.py#L50-L105)

<a id="area-E"></a>
## E　仿真效率与归档

<a id="E01"></a>
### E01　微调寻键要等完其他阶段

**P1 · 实测**　旧完整回合关停前 9,773.295 秒。第 135266 至 171048 步接触阶段实耗 891.430 秒，173699 至 289686 步螺母相关阶段耗时 6,389.952 秒，另有末端 3 秒仿真保持。

**影响**　后段已占总时间 65.4%，回合只用于评价寻键时成本失衡。控制器改变交接状态时不能直接复用旧螺母结果。

**修改建议**　将输入契约分为抓后可观测状态、入键前状态、握持转交条件和终态。支持只跑局部和只跑后段。每次改变接触路径或握持条件，选取代表与边界案例回归整机。

**验证方法**　复用入口在位置、速度、驱动误差、预载、滤波记忆和观测时钟上校验。状态无法完整恢复时从物理接触前重新建立。

**定位**　[run_body_assembly_with_video.py L75–88](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/run_body_assembly_with_video.py#L75-L88) · [run_grasp_lift.py L11069–11104](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L11069-L11104) · [assembly_command.json L1–20](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_command.json#L1-L20)

<a id="E02"></a>
### E02　全程平均会掩盖后段物理和记录成本的增长

**P1 · 实测**　前 27,127 步每步物理平均 4.21 ms，入键接触 10.37 ms，螺母操作段 34.73 ms，末端 2,880 步 54.21 ms。总计 stepper.physics_step_s 5,215.77 秒，其中原生物理计时 4,801.52 秒。同样 3,600 步的螺母夹持预载，第 1 到第 5 段墙钟从 124.19 增至 301.74 秒，新增耗时的约 77.4% 在物理步内、18.7% 在审查与记录内。

**影响**　不能将嵌套计时相加。即使 world.step 全部消失，其他部分不变时提速也只有约 2.14 倍。最后一段缺下一时标，无法据此给出独立墙钟时间。

**修改建议**　先分离高接触密度阶段，按壳体入键、螺母/弹片、整机递进增加复杂度。统计每段真实接触对、约束行、步长和求解迭代，调参时保留稳定性指标。

**验证方法**　建立无遮挡、倒角、错键、重负载螺纹与保持五个可重复基准，记录每步 P50/P95 和求解残差，禁止只比空场。

**定位**　[controller.py L1101–1108](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1101-L1108) · [run_body_assembly_with_video.py L79–87](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/run_body_assembly_with_video.py#L79-L87) · [run_grasp_lift.py L11122–11127](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L11122-L11127)

<a id="E03"></a>
### E03　零视口用时不足以判断关掉录像的收益

**P1 · 实测**　stepper.viewport_render_s 为零，记录器仍安装多视图视频和感知调度。执行计时减五个 stepper 项尚余 1,890.24 秒，包含循环外其他工作。

**影响**　将余额全归给渲染或 Python 都缺少证据。直接替换启动入口还会影响 STOP_REQUEST、服务、计时、回收和清理。

**修改建议**　把控制服务和停止检查移到统一调度，录像作为订阅者。为视觉、规划、视频、控制和 I/O 分别埋点，区分 CPU 耗时与互相等待。

**验证方法**　同一输入分别跑无展示、只感知、另加录像，核对观测序列、物理步、命令、轨迹和结束原因，并给出增量成本。

**定位**　[run_body_assembly_with_video.py L30–94](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/run_body_assembly_with_video.py#L30-L94) · [run_body_assembly_with_video.py L150–161](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/run_body_assembly_with_video.py#L150-L161) · [controller.py L1160–1180](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1160-L1180)

<a id="E04"></a>
### E04　truth_jsonl 计时跳过实际的 MessagePack 写入

**P1 · 实测**　发布回合 truth_jsonl.serialization_and_write_s 只有 0.165 秒。磁盘样本模式把 GzipSampleStore 赋给样本列表，原 capture 已负责 append，装饰器在它返回后才开始计时且跳过写入。truth_capture.archive_append_s 为 281.60 秒。

**影响**　会误判归档开销。追加计时也不等于压缩独占用时，还需区分缓存、尾块和关闭。

**修改建议**　按实际执行的 codec 分开记录入队、打包、压缩、写入、尾块和错误，计时字段附包含关系与次数。

**验证方法**　用可控延迟的假后端验证磁盘、内存、异常退出和最后不足一块时的成本归属。

**定位**　[run_grasp_lift.py L9845–9876](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L9845-L9876) · [sample_store.py L74–95](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/sample_store.py#L74-L95) · [run_grasp_lift.py L11122–11127](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L11122-L11127)

<a id="E05"></a>
### E05　螺母阶段逐步手动垃圾回收有明显成本

**P2 · 实测**　发布元数据记录第 0 代回收 117,940 次，第 2 代 929 次，总计 308.82 秒，最大暂停 0.474 秒。旧代共收集 238 个对象。

**影响**　此策略能约束内存增长。单独消除该耗时的理想上限约 1.033 倍，直接停用会引入内存风险。

**修改建议**　先减少每帧临时字典和对象，记录 RSS 与分配率，用阶段边界和内存水位触发清理，保留异常收尾和回退。

**验证方法**　相同螺母段比较峰值内存、暂停分布、总墙时和证据一致性。先验收长期内存稳定。

**定位**　[controller.py L928–1004](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L928-L1004) · [controller.py L1143–1159](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1143-L1159) · [run_body_assembly_with_video.py L52–59](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/run_body_assembly_with_video.py#L52-L59)

<a id="E06"></a>
### E06　历史采样可随外部字典和缓存而变化

**P1 · 反例**　原 store 直接保存可变对象。反例在追加时值为 1，封块前改为 9，封块后改为 8，缓存读到 8，独立读取磁盘为 9，驱逐后又为 9。JSONL 和 MessagePack 均复现。

**影响**　同一步可能出现两个历史值。没有证据表明发布数据发生过这种改写。

**修改建议**　按帧持有不可变快照或转移所有权，查询读只读视图或独立结果。在最终确定采样后才封块。

**验证方法**　修改原嵌套列表及读取得到的值，跨封块和驱逐结果必须一致。按样本量核算快照成本。

**定位**　[sample_store.py L74–120](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/sample_store.py#L74-L120)

<a id="E07"></a>
### E07　归档完整性取决于读取路径

**P1 · 反例**　步号 0、1、2、1 的合成归档能被整流读取。把块声明的行数改为 3，字段投影读取顺利结束，未察觉块尾多一行，整流读取则会拒绝。

**影响**　单一消费端验证不足以判定档案完整，截断或重复可能使不同审查器结论不同。

**修改建议**　封存时独立顺序核对物理步号、样本数、块边界与解码字节耗尽。给索引和每块做摘要。范围查询只消费已经通过验证的索引。

**验证方法**　重复、缺失、乱序、块内多行、坏偏移、损坏尾块都必须拒绝，并报告首个异常。

**定位**　[trace_metadata.py L45–66](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/trace_metadata.py#L45-L66) · [trace_metadata.py L126–168](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/trace_metadata.py#L126-L168) · [sample_store.py L101–111](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/sample_store.py#L101-L111)

<a id="E08"></a>
### E08　完成一块采样与封存一块相差一次追加

**P2 · 反例**　append 先检查原列表长度再加当前行。容量 2 的测试在追加第 2 行时数据文件仍为空，到第 3 行或 close 才封存。实际容量 64。close 在写索引之前已设置 closed。

**影响**　意外退出可能失去至多一个未封块，刷写不保证断电持久。若索引输出失败，再次 close 直接返回。正常退出会收尾。

**修改建议**　允许受控的活动尾块，文档明确恢复点。索引写临时文件再原子替换，分离封块、已关流、索引完成状态。保留既有块日志。

**验证方法**　在第 63/64/65 行和索引写入前注入中断，恢复只接收可验证前缀，未封存回合不得标完整通过。

**定位**　[sample_store.py L63–94](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/sample_store.py#L63-L94) · [sample_store.py L127–138](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/sample_store.py#L127-L138) · [run_grasp_lift.py L9850–9857](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L9850-L9857)

<a id="E09"></a>
### E09　重复读全量导出不利于快速定位问题

**P2 · 实测**　导出的手臂指令、腕力、手指三张表各 292,567 行。固定列和步号范围，交错热读 6 对，CSV 中位 496、281、156 ms，Parquet 约 4.6、4.1、2.2 ms。

**影响**　仅适用于本机发布表的重复离线分析。建缓存需额外解析、校验、写盘，原引擎的逐步物理与审查时间不会因此下降。

**修改建议**　保留原档。按源摘要、列类型和版本生成只读列式投影，建立 phase、step、frame 和时钟映射。用已有 MessagePack 投影器读原始传感字段。

**验证方法**　原表与缓存逐行逐列核对，浮点按位、缺失值和类型一致。重测冷启动、增量查询、源变更失效与并发读。

**定位**　[trace_metadata.py L126–168](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/trace_metadata.py#L126-L168) · [release_notes_CN.md L1–10](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/release_notes_CN.md#L1-L10)

<a id="E10"></a>
### E10　固定帧数的记录块无法约束后段字节量

**P1 · 实测**　按公开索引的 4,572 块复算。螺母及末端保持占 118,868/292,567 步，却至少占 20.25 GB 压缩流的 97.67%。逐块每步均值的中位数在早段约 1.8 kB，末段约 324 kB。最后约 10% 步骤就超过一半字节。

**影响**　按前段估算磁盘或队列会低估长回合压力。归档索引能证明字节集中，不能用来倒推接触点数。追加计时 281.60 秒还含组帧，不能全算作 I/O。

**修改建议**　在完整取证模式保留原字段和所有接触，限制每块帧数及未压缩字节，分开记录排队、编码、压缩和落盘。另建轻量开发模式，保留所有在线保护信号、事件窗和末态，显式标注无法代替完整取证。

**验证方法**　按第 222464 步附近和第 272022 步后的密集段施压，测队列峰值、最大阻塞和停机刷盘。对比异常退出后最后完整块以及随机读回的顺序、数值和事件。

**定位**　[run_grasp_lift.py L9847–9857](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L9847-L9857) · [evaluate_run.py L994–1009](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L994-L1009) · [evaluate_run.py L1035–1045](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L1035-L1045) · [contact_reports.cpp L62–81](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/native/contact_reports.cpp#L62-L81) · [sample_store.py L44–72](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/sample_store.py#L44-L72)

<a id="area-F"></a>
## F　旧版插入与停机

<a id="F01"></a>
### F01　旧版绕轴搜索需要先处于搜索状态

**P1 · 反例**　V2 分类器只有在 rz_search_active 为真时才返回 KEY_MISMATCH。调用者只在原状态已是 BOUNDED_RZ_SEARCH 时传真，而进入这个状态的唯一赋值又依赖 KEY_MISMATCH。持续输入 0.031 N·m，初态运行 512 步搜索速度始终为零，手动把状态放进搜索才会转。

**影响**　这是默认分支和 9 月分支共有的旧模块。没有在 9 月 29 日整机路径找到对它的直接调用。复用它并不能直接获得环扫能力。

**修改建议**　由导向后持续受阻、低侧载、无下沉共同触发搜索，转向依据剩余角行程。搜索过程独立识别阻滞、误触、下沉和结束。

**验证方法**　从公开初态输入错键、无接触、正反扭矩和强弯矩，验证合法的状态转换与有界退出，避免只手工构造搜索状态。

**定位**　[contact_classifier.py L41–48](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/contact_classifier.py#L41-L48) · [compliant_insertion.py L501–510](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L501-L510) · [compliant_insertion.py L1022–1029](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L1022-L1029)

<a id="F02"></a>
### F02　旧进度窗被坐标原点和分块重置污染

**P1 · 反例**　新状态的进度窗原点默认为 0。首帧静止零载荷，仅把初始 z 从 0 改为 20 mm，返回从无接触变成正在插入，并锁存首次接触。每满 96 步，先把窗原点设成本次 z 才算差。

**影响**　同一动作对坐标平移不再等价。以 0.2 mm/s 恒速推进，真实 0.4 秒进度 0.08 mm，分块当步却按零进度判断，越过深度后第 95 步还在推进，第 96 步可报 SUCCESS。

**修改建议**　首帧记录原点，用有时间戳的环形队列对齐满窗前的位移，队列未满时不允许确认停滞。区分倒退和没有位移。

**验证方法**　平移不变性、持续前进、回弹和采样抖动均应在分块边缘与内部表现一致。

**定位**　[compliant_insertion.py L64–74](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L64-L74) · [compliant_insertion.py L501–509](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L501-L509) · [compliant_insertion.py L965–977](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L965-L977) · [contact_classifier.py L41–46](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/contact_classifier.py#L41-L46)

<a id="F03"></a>
### F03　旧导向阈值高于命令在窗口内能走的距离

**P1 · 代码**　V2 的分类需要 0.4 秒内推进至少 0.35 mm。名义速度上限 0.20 mm/s，满窗最多推进 0.08 mm。无载时导纳给出的 0.07 mm/s 只对应 0.028 mm。

**影响**　名义跟踪下正常进给无法可靠触发导向类别，起始偏移、外力或异常滑移却可能触发。

**修改建议**　把分类器与运动学约束写入同一组单位测试。按速度、实测分辨率和延迟选观测窗，推导进给与停滞带之间的空白区域。

**验证方法**　静止、标称、慢速、外推和骤滑五条斜坡输入，检查分类、进入时刻与误报。

**定位**　[d38999_compliant_insertion_v2.yaml L4–28](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/config/d38999_compliant_insertion_v2.yaml#L4-L28) · [d38999_compliant_insertion_v2.yaml L88–100](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/config/d38999_compliant_insertion_v2.yaml#L88-L100) · [contact_classifier.py L49–59](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/contact_classifier.py#L49-L59) · [compliant_insertion.py L950–960](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L950-L960)

<a id="F04"></a>
### F04　旧到位判定把正向助力与反向阻力等价

**P1 · 反例**　速度控制明确规定 +Z 为插入、负 Fz 为反力。分类器却比较绝对值。分块重置反例中 +0.65 N 与 −0.65 N 都报到位，另加的离线深度函数对期望 9 mm、输入 20 mm 且 guided 为真也返回真。

**影响**　压紧、拉扯和几何越界不能靠这个标志区分。旧配置已申明不主张插入成功。

**修改建议**　区分有符号阻力与绝对值保护，在有导向历史、有限深度带和连续稳定窗下报告候选。过深、反弹、反向力和姿态异常分别退出。

**验证方法**　正负同幅力应得到不同接触解释，同样触发绝对载荷保护。过深输入不得被用作完成证据。

**定位**　[contact_classifier.py L37–47](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/contact_classifier.py#L37-L47) · [compliant_insertion.py L174–192](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L174-L192) · [compliant_insertion.py L950–960](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L950-L960) · [compliant_insertion.py L1035–1048](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L1035-L1048)

<a id="F05"></a>
### F05　旧软停退出只有瞬时指令，缺少完整回退过程

**P1 · 反例**　软门反例首拍从静止跳到 −0.30 mm/s，在 240 Hz 下为 72 mm/s²，配置常规加速度为 3 mm/s²。返回状态仍记零速度。载荷消失后再走 240 拍，累计仅回退 0.00125 mm，停在 BACKOFF，stop_motion 为假。

**影响**　常规斜率限制与紧急退出可以不同，代码没有明示对应策略。0.4 mm 回退配置未形成闭环。

**修改建议**　建立独立的卸载状态，存实际速度和起点，按已验证的保护曲线、载荷、行程与时限决定退回、静止或上报。

**验证方法**　测试短峰、持续超载、负载骤失、反向加载和行程不足。验证惯性、命令记忆和有限时间终止。

**定位**　[compliant_insertion.py L521–524](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L521-L524) · [compliant_insertion.py L937–961](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L937-L961) · [compliant_insertion.py L1038–1048](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L1038-L1048) · [d38999_compliant_insertion_v2.yaml L99–114](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/config/d38999_compliant_insertion_v2.yaml#L99-L114)

<a id="F06"></a>
### F06　旧停止标志与速度、终态再次调用可能冲突

**P1 · 反例**　到位反例返回 stop_motion 为真同时给出 +0.0575 mm/s，来源是对前一指令的斜率限制。传入 SAFE_ABORT 和已超过软门的载荷时，再调用可返回 BACKOFF 且 stop_motion 为假。

**影响**　若调用端始终按约定在停止后退出则不会继续执行。通用接口复用会引入歧义。

**修改建议**　进入终态后锁存，由独立监督器明确规定受控减速和停止的优先级。需要减速时单列状态，禁止同一消息同时授权运动和报告停止。

**验证方法**　对每个终态再调用多次并注入异常观测，保持停止。所有有效速度必须与生效的命令类型一致。

**定位**　[compliant_insertion.py L289–292](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L289-L292) · [compliant_insertion.py L521–524](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L521-L524) · [compliant_insertion.py L1035–1048](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L1035-L1048)

<a id="F07"></a>
### F07　旧观测时间戳未消费，异常样本年龄漏检

**P1 · 反例**　数值检查覆盖力、位置、转角，样本年龄仅与上限比较。−1 秒和 NaN 均能得到前进指令，固定时间戳重复送 120 次仍到达正常速度。

**影响**　陈旧观测可被误当作多个新样本，持续时间与调用次数绑定。

**修改建议**　检查有限值、非负、单调时钟、序号和端到端延迟。允许传感器低于内环频率时显式保持上次样本并累计年龄。

**验证方法**　重复、逆序、未来时刻、未知年龄与停采均要有独立停止行为。

**定位**　[compliant_insertion.py L50–60](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L50-L60) · [compliant_insertion.py L479–495](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L479-L495) · [compliant_insertion.py L504–513](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/compliant_insertion.py#L504-L513)

<a id="area-G"></a>
## G　路径与控制切换

<a id="G01"></a>
### G01　搬运中的插头与非抓持臂段没有配对检查

**P1 · 反例**　活动四相机搬运会查机器人自碰、机器人对环境及插头对环境。用真实的检查函数和 FCL，让代表第五臂段的球与被持圆柱相交，直接查询有 1 个接触，路径检查却返回无碰撞。把同一位置的球列作环境障碍就能检出。

**影响**　代码无法排除持件与非抓持臂段相碰。反例为合成几何，原回合没有据此判成碰撞。改用双相机增加呈现姿态后也要重查。

**修改建议**　将持件挂到手基座，明确只放行指定指垫接触对。给非抓持连杆、相机支架、线缆和台架各建碰撞对，记下最小裕量及第一次触碰。

**验证方法**　非抓持臂段、腕部支架相交应停。只有指定指垫接触应放行。用独立三角网格复核临界点。

**定位**　[four_camera_body_transport.py L105–118](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_body_transport.py#L105-L118) · [four_camera_body_transport.py L136–159](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_body_transport.py#L136-L159) · [te_foundationpose_handoff_runtime.py L190–233](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L190-L233) · [te_foundationpose_handoff_runtime.py L1816–1856](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L1816-L1856)

<a id="G02"></a>
### G02　同一采样点重复算整臂正运动学

**P2 · 反例**　无碰撞的两个状态触发四次相同关节输入的正运动学。自碰检查算完所有连杆后又单独为 handbase_link 重算。

**影响**　随路径候选、采样密度和复核轮数增长。该开销只属于离散规划，未计入主物理步提速。

**修改建议**　每个采样点生成一次只读位姿表交给自碰、持件、相机和线缆检查。候选路径之间不要共用可变对象的旧位姿。

**验证方法**　无碰撞 N 点只调用 N 次 FK，碰撞定位、最小距离和路径选择与修复前对照。

**定位**　[te_foundationpose_handoff_runtime.py L216–226](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L216-L226) · [te_foundationpose_handoff_runtime.py L1825–1833](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L1825-L1833)

<a id="G03"></a>
### G03　离散碰撞抽样按关节角设限，缺少末端扫过距离门槛

**P1 · 代码**　搬运按单关节变化约 0.009 rad 抽取点，超 0.01 rad 拒绝。0.5 m 力臂转 0.009 rad 已有约 4.5 mm 弧长，短暂折返也可能在阈值内。源码已注明离散检查。

**影响**　间隙只有几毫米的手指、支架和引线可能在样点之间触碰。没有据此声称旧回合发生碰撞。

**修改建议**　按连杆包络和各轴路径总变差计算区间位移上界。超过两端间隙就细分，近场交给连续碰撞检查。对持件和线缆单独算界。

**验证方法**　加入端点都清空而中途穿越薄片的正反向路径，以及关节正反微动再回原位的路径。

**定位**　[four_camera_body_transport.py L136–159](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_body_transport.py#L136-L159) · [te_foundationpose_handoff_runtime.py L190–233](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L190-L233)

<a id="G04"></a>
### G04　外部路径转物理帧时可丢掉中间拐点

**P1 · 反例**　外部时间轨迹按总时长上取整，再线性插到均匀网格。一个物理步内的 0→0.0001→0 rad 变成全零。原 1.05 步轨迹的报告时长为 1.09375 ms，落到两个物理间隔应是 2.08333 ms。

**影响**　这是外部规划适配器的反例，主要短途搬运另用 short_body_motion。直接复用适配器会改变轨迹形状和计时，速度及加速度列也未用于插值。

**修改建议**　分离几何路径和时间律，保留拐点或证明弦误差，执行网格最后重查 FK、碰撞、速度和加速度，同时记源时间及执行时间。

**验证方法**　短脉冲不得无提示消失，非整步时长的报告应等于实际更新数乘 dt。对空路径、重复时刻和回退时刻做拒绝测试。

**定位**　[te_foundationpose_handoff_runtime.py L1550–1608](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L1550-L1608) · [plan_visual_pose_tesseract.py L446–468](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_moveit1/scripts/plan_visual_pose_tesseract.py#L446-L468) · [short_body_motion.py L8–46](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/short_body_motion.py#L8-L46)

<a id="G05"></a>
### G05　规划姿态与关节名检查接受歧义输入

**P1 · 反例**　Tesseract 辅助函数接受镜像、非等距缩放及右下角 1.000001 的矩阵。接收端只比对关节名集合，七轴加重复第一轴的八列轨迹也通过，读取第一列并忽略相互冲突的末列。

**影响**　本地输入异常时可能被库投影成看似正常的姿态，或执行不同列序的轨迹。只证明接口检查缺口，未假定完整规划器接纳全部坏输入。

**修改建议**　建立共用刚体校验，检查正交性、行列式、齐次末行和单位。校验顺序映射是一一对应，逐行核对列宽、精度和有限值。

**验证方法**　镜像、缩放、损坏末行、重名、缺名和冗余列拒绝，合法乱序仍可无损还原。

**定位**　[plan_visual_pose_tesseract.py L102–112](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_moveit1/scripts/plan_visual_pose_tesseract.py#L102-L112) · [plan_visual_pose_tesseract.py L594–615](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_moveit1/scripts/plan_visual_pose_tesseract.py#L594-L615) · [te_foundationpose_handoff_runtime.py L1550–1575](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L1550-L1575) · [short_body_motion.py L10–20](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/short_body_motion.py#L10-L20)

<a id="G06"></a>
### G06　选择当前关节作首个种子后可能重复求解且计数失真

**P2 · 反例**　当前姿态作 IK 首种子失败后，标称解若成功，实际探测两次、记录一次。若标称也失败，后续又试当前姿态。

**影响**　种子利用率和耗时归因偏差。活动短路径另有逆解器，此项限于 Tesseract 分支。

**修改建议**　先建去重的有序种子队列，统一累计求解、越限、碰撞、重复、采纳数，再基于路径和线缆预算选解。

**验证方法**　让第一、第二种子分别失败，核对求解器调用顺序、数量、最佳候选和随机样本数。

**定位**　[plan_visual_pose_tesseract.py L335–421](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_moveit1/scripts/plan_visual_pose_tesseract.py#L335-L421)

<a id="G07"></a>
### G07　换控制器时位置目标与速度前馈出现跳变

**P1 · 实测**　12,686 帧旋紧中，非首帧的位置目标差分和参考速度之差最大约 2.13×10⁻¹³ rad/s。5 个旋紧首帧差值超过 0.1 rad/s。第 258048 步转卸载时 J7 重置到上一步编码器，位置目标等效速度从 +0.476 变为 −0.880 rad/s，速度参考为 0，测得速度从 +0.476 降至 +0.00365。

**影响**　模式切换使设定位置、速度与负载补偿同时改变。差分尖峰是目标序列特征，不能当作机器人实际加速度或实物超限。

**修改建议**　切换先匹配力矩和控制器内部状态，再由有界减速轨迹卸载。若已接近力限，优先由独立保护决定停止或退让。记录位置重置量。

**验证方法**　逐段核对交接前后位置、速度、载荷补偿及原始驱动力矩。覆盖中途换抓、正常结束和保护中止。

**定位**　[te_local_interface_following.py L74–82](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L74-L82) · [te_coaxial_nut_interval.py L149–158](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L149-L158) · [te_coaxial_nut_interval.py L260–264](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L260-L264) · [te_body_nut_reindex.py L246–274](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L246-L274)

<a id="G08"></a>
### G08　搬运时间律只约束关节速度和端点，路径折点缺少加速度约束

**P2 · 代码**　short_body_motion 的外层使用五次进度函数，内部在 IK 点间线性插值。到中间结点时左右斜率通常不同。公开回合 socket_centering 的目标最大二阶差分约 1.77 rad/s²。

**影响**　端点平滑并不保证中间加速度连续。新增绕线的中间姿态会增加这种情况。

**修改建议**　先按关节空间曲率限速，必要时加圆滑过渡并重查几何。对实际执行网格和加载后的偏置一起验算。

**验证方法**　相距很近但方向反转的关节点、近奇异点、常值段都纳入速度、加速度和跃度检查。

**定位**　[short_body_motion.py L22–45](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/short_body_motion.py#L22-L45) · [four_camera_body_transport.py L130–136](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_body_transport.py#L130-L136)

<a id="G09"></a>
### G09　螺母换抓重复解算未使用的位姿和相同状态的碰撞

**P2 · 实测**　动作前后各调用 hand_pose，丢弃算出的手部位姿，再于碰撞检查内重算。六段去皮、接触和预载共 27,944 步。在导出关节流的独立回放中，删去弃用计算使离散查询循环从 114.47 降至 77.22 秒，复用上次完全相同的合格结果后为 44.84 秒。

**影响**　这是一个步进器外的局部成本。总耗时仍受物理和记录限制。若跨接触权限、视觉包络或不同读数复用，会引入漏检。

**修改建议**　先让只需关节的调用直接读关节。在静态模型和串行事务内，可把上一步的合格实测结果用于完全相同的下一次动作前检查，仅用一次。保留全部动作后实测、原有命令检查和独立中止。

**验证方法**　重放归档关节与指令。核对指尖网格、持件包络和 17 个连杆变换，读数变动一格浮点数、换物品姿态、移动桌面和接触许可变化时强制重查。

**定位**　[te_body_nut_regrasp.py L193–201](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L193-L201) · [te_body_nut_regrasp.py L323–362](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L323-L362) · [te_body_nut_regrasp.py L483–546](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L483-L546) · [controller.py L1158–1173](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1158-L1173)

<a id="area-H"></a>
## H　测试与维护

<a id="H01"></a>
### H01　根目录跑测试可能把旧版旋紧控制器当成当前代码

**P0 · 实测**　普通全库收集遇到同名测试冲突。以 importlib 模式运行，根目录收集 762 项，三个旋紧模块来自 9 月 16 日归档，其中 te_local_interface_following 与 te_coaxial_nut_interval 的字节和工作树不同。当前目录单跑为 755 项，归档里的 7 个重复测试消失。

**影响**　两份测试都在导入时把相邻的 isaac 插进 sys.path 首位。模块一旦被缓存，改变后续搜索路径也不能保证测到新版本。只看 756 项通过会高估主线证据。

**修改建议**　历史归档在独立进程跑，现行 CI 限定测试根，并核验关键模块来源。已提供可运行的 run_current_tests.py，隔离后来源正确，原有失败仍会报出。

**验证方法**　在未安装开发包的干净目录和已安装同名包的目录各执行。预置历史模块时应拒绝，当前三模块必须能追到被审提交。

**定位**　[test_coaxial_force_reserve.py L10–13](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/assembly_20260916/execution_sources/src/kcg_connector/test/test_coaxial_force_reserve.py#L10-L13) · [test_coaxial_force_reserve.py L10–13](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/test/test_coaxial_force_reserve.py#L10-L13)

<a id="H02"></a>
### H02　随运行包提供的资源不足以复跑六项历史测试

**P1 · 实测**　当前目录 749 通过、6 失败。两项找不到早期 handarm.usda 或其载荷，三项要求旧 D38999 白名单资产，一项缺 te_body_grasp_palm_shift_0p17mm_v1/nominal/config.yaml。已提供 9 月 29 日回合经清单核对的资产。

**影响**　缺数据和算法回归没有分栏。用较新的四连杆文件直接替换旧资源会改变测试问题。

**修改建议**　按“纯计算、当前装配、历史实物件”分组，标明历史夹具的提交、哈希和来源。旧包不可分发时保留缺失告警。另加现行 9 月 12 日模型的有限差分检查。

**验证方法**　联网与离线均做清单预检，旧资产缺失精确报错。现行模型不覆盖历史缺项，历史任务取得正确输入后单跑。

**定位**　[test_connector_tabletop_robot_smoke.py L130–145](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/test/test_connector_tabletop_robot_smoke.py#L130-L145) · [test_d38999_tabletop_robot_smoke.py L58–77](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/test/test_d38999_tabletop_robot_smoke.py#L58-L77) · [test_d38999_tabletop_scene.py L84–100](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/test/test_d38999_tabletop_scene.py#L84-L100) · [test_d38999_tabletop_pick.py L233–247](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/test/test_d38999_tabletop_pick.py#L233-L247) · [test_measured_state_jacobian.py L11–26](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/test/test_measured_state_jacobian.py#L11-L26)

<a id="H03"></a>
### H03　测试数量无法反映当前运行分支是否执行

**P1 · 实测**　当前定向 pytest 在选定 235 个源文件中覆盖 9,426/51,108 条语句、2,150/16,664 个分支。te_local_interface_following 为 16/446 条、0/208 分支，关键视觉主入口 0/2,002 条。仅统计这个测试进程。

**影响**　核心控制、交接及失效分支靠昂贵整机回合兜底，分类器和隔离脚本的通过数会淹没此缺口。零覆盖不等于从未在模拟器运行。

**修改建议**　独立建回放层，抽出纯步进函数。以时序、单位、保护、交接、失效恢复为必测条目。保持整机、GPU 与多进程的独立覆盖报告。

**验证方法**　逐一走完状态边，特别覆盖提前释放、错帧、丢帧、突跳、重入与关闭异常。每条边记下一个可执行测试和期望原因。

**定位**　[te_local_interface_following.py L188–222](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L188-L222) · [te_foundationpose_handoff_runtime.py L1927–1960](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L1927-L1960) · [te_coaxial_nut_interval.py L149–182](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L149-L182)

<a id="H04"></a>
### H04　单个入口同时编排感知、物理、恢复、归档和验收

**P1 · 代码**　去掉测试、历史快照和复核材料后统计 2,357 个函数或方法，其中跨度至少 200 行的有 109 个，至少 500 行的有 27 个。视觉主入口单函数 3,946 行，另一重观测函数 2,427 行且有 27 个形参。

**影响**　改变一处阶段时很难判断会跳过哪些保护和记录。内部累计状态分散，重放和拆段昂贵。函数长度仅用于排序，具体风险取决于调用路径。

**修改建议**　固定观察、决策、施加、记录四个时刻。以不可变数据交换，运行时对象只由适配层持有，恢复点显式列出必须重建的状态。

**验证方法**　同一个输入序列能驱动命令行、仿真和故障回放。把单阶段重放与整程对应片段逐帧核对，比较命令及停止事件。

**定位**　[te_foundationpose_handoff_runtime.py L1927–1956](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L1927-L1956) · [run_grasp_lift.py L6771–6811](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L6771-L6811) · [te_local_interface_following.py L188–211](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L188-L211)

<a id="H05"></a>
### H05　同名功能并存导致性能排查和维护范围失真

**P2 · 代码**　旧旋紧函数 _run_body_nut_rotation_interval 自身跨度约 1,492 行，遇到主线配方在第 103 至 106 行即转入另一个文件。源树和交付件还有 7 组较长重复函数，部分为故意冻结副本。

**影响**　沿名字或圈复杂度直接改旧分支，发布路径可能没有改变。删除冻结副本又会破坏复现。

**修改建议**　将当前装配、研究变体、早期示例与冻结归档在包和入口处分开。构建时为副本写来源和哈希。仅抽公共在用实现。

**验证方法**　对每份受支持配方写调用路径快照。当前路径执行时若触及历史限定模块则明确报错。

**定位**　[te_body_nut_rotation.py L84–110](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_rotation.py#L84-L110) · [te_coaxial_nut_interval.py L12–30](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L12-L30) · [te_mating_contact_scene.py L11–28](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_mating_contact_scene.py#L11-L28)

<a id="H06"></a>
### H06　同一个输出字典重复定义机械臂阻尼两次

**P2 · 代码**　configured_lift_arm_damping_nm_s_rad、effective_lift_arm_damping_nm_s_rad 各出现两次，目前取值相同。

**影响**　后面的赋值覆盖前面。只修复一处可能静默失效，当前记录未证实有数值差异。

**修改建议**　删掉第二组，改由唯一配方数据类生成输出。对重复字典键做静态检查。

**验证方法**　校验源中无同名常量键，序列化后的字段集合和值与原有效结果完全一致。

**定位**　[run_grasp_lift.py L4159–4181](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L4159-L4181)

<a id="H07"></a>
### H07　同一旋紧观测重复求解正运动学和相同手基雅可比

**P1 · 实测**　六段配方均打开实测接触补偿，每拍先求正运动学，再两次取得手基雅可比。按编码器支点倒查，12,686 条已下发样本均取前一物理帧。共享一次几何快照后两组输出逐项一致，本机计算片段 31.12 秒降至 4.46 秒。

**影响**　导出和观测本身开销保留，结果不能外推成整机提速七倍。跨拍复用或把预测位姿与实测共用会破坏碰撞与载荷判据。

**修改建议**　每份拓扑预存关节原点、轴和祖先链，同一采样复用变换与导数。缓存键包含连杆和局部作用点，更新采样即失效。随附 frame.py 候选代码。

**验证方法**　主线六段全部等价。另取跨阶段 240 时刻验证 4,800 个变换和 960 个雅可比、不可写缓存和中心差分。后续接入整机再回归力矩、速度、限位和耗时。

**定位**　[te_coaxial_nut_interval.py L149–158](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_coaxial_nut_interval.py#L149-L158) · [te_local_interface_following.py L195–196](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L195-L196) · [te_local_interface_following.py L357–363](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L357-L363) · [te_local_interface_following.py L525–531](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L525-L531) · [hand_model.py L1215–1267](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/grasp/robust/hand_model.py#L1215-L1267) · [initial_load10ms_recipe.json L46–53](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/improvements_20260916/config/initial_load10ms_recipe.json#L46-L53) · [late_load10ms_recipe.json L46–53](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/improvements_20260916/config/late_load10ms_recipe.json#L46-L53)

<a id="H08"></a>
### H08　同一份实测状态在正运动学和雅可比里的限位语义不同

**P1 · 反例**　复用旧预检记录的 f1j2 为 −9.499×10⁻⁶ rad，在当前模型上正运动学可算手基，默认限位的手基雅可比抛错。手指关节不属于手基祖先。9 月 29 日的 292,567 条采样中没有这类超界。

**影响**　细小传感超调可能在控制函数内部变成通用运行错误，丢失可诊断的停止原因。对规划命令关闭限位也不合适。

**修改建议**　区分测量和命令类型。测量统一查有限、时间、允许量测范围及独立机械边界。保留原值用于计算，异常走显式退出。规划和下发仍用严格限位。

**验证方法**　对每一指的边界、超调、非数、大幅越限分别断言。合法测量的雅可比用有限差分核对。异常输入不得继续下发。

**定位**　[test_measured_state_jacobian.py L18–37](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/test/test_measured_state_jacobian.py#L18-L37) · [te_local_interface_following.py L195–196](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L195-L196) · [te_local_interface_following.py L363–363](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L363) · [te_local_interface_following.py L525–525](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L525) · [hand_model.py L1215–1251](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/grasp/robust/hand_model.py#L1215-L1251)

<a id="area-I"></a>
## I　手指、载荷与几何

<a id="I01"></a>
### I01　取件中心估计绑在易被线束挡住的尾面上

**P1 · 实测**　当前 VISIBLE_BODY_REAR_FACE 先取原深度估计的轴向符号，再用后端面求解。复算公开 E50 取件帧可以还原结果。只改深度，逐像素独立高斯扰动标准差 5、10、15、20、30、50 µm 时每档 16 张分别接受 15、8、3、2、1、0 张。5 组线缆遮挡共 120 张全部拒绝。

**影响**　轻微噪声和新增尾套都可能使流程在机械接触前停住。单帧扰动没有覆盖实际成像和完整取景门控，这些数值不能解释成采购精度。

**修改建议**　支撑面粗定位、下沿圆环鲁棒拟合、两个不同高度的同心外形交叉确认，留到腕部观测和接触再消除角度与偏移。开发集同一 321 个扰动中，原链 56、候选 314 个在横向和轴向各 0.25 mm 内。候选只出中心，假定平放，输出要求较低。

**验证方法**　在不同零件、斜放、污损、高反、拖线和空托盘的真实图像上测拒识与误识。重复像素不能代替独立曝光。

**定位**　[te_visual_body_start.py L148–165](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_visual_body_start.py#L148-L165) · [global1_visible_face.py L15–37](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/global1_visible_face.py#L15-L37)

<a id="I02"></a>
### I02　周向包络给了余量，台阶处仍有漏包

**P1 · 反例**　重抓的壳体余量是 0.70 mm。分带算法给各带半径加余量，只把连续区域最上最下的轴向边界外推。取原壳体顶点 13234，先绕轴转 −7.714285° 再倾 −1°，实际网格碰到合成的窄障碍物，原包络仍报告约 0.05271 mm 间隙。

**影响**　规划中“覆盖未知周向”的承诺不能一并覆盖实际选用的轴向和倾角余量。取件时的 0.25 mm 余量也有同类问题。没有证据表明发布轨迹在此处相撞。

**修改建议**　先按三角片扩大轴向覆盖范围，再求各带最大半径、扩张径向并补偿多边形内缩。附带候选 yaw_profile.py。六段共 12,686 个指令前姿态中，三根末指节对壳体包络最小间隙从 1.073 降到 1.040 mm，没有新增相交。

**验证方法**　对所有带界、极端轴移和允许倾角取稠密方位。对原三组网格每组 4 万个扰动复查。真实规划另做连杆全覆盖和连续路径检查。

**定位**　[te_body_nut_regrasp.py L15–72](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L15-L72) · [te_body_nut_regrasp.py L305–343](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L305-L343) · [te_visual_body_start.py L205–235](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_visual_body_start.py#L205-L235)

<a id="I03"></a>
### I03　封闭网格相互包含也能得到正距离

**P1 · 反例**　原三角网格距离函数对同心边长 10 和 25 mm 的两个封闭立方体返回 7.5 mm，内盒完全在外盒内。这是用于复现接口语义的合成反例。

**影响**　表面间距大不能单独排除实体相交。初始穿入、突然换坐标或大步长跳过表面交点时尤其要注意。

**修改建议**　区分空心功能腔和实体材料。先检查网格有效性，再按实体语义用凸体相交或双向有符号包容检查，保留内孔。全路径以最大可能位移约束细分，逐段查首次碰撞。

**验证方法**　套盒、空心同轴套、翻转法线、非水密、从一侧跳过薄壁到另一侧都需测试。

**定位**　[te_foundationpose_handoff_plan.py L62–82](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_plan.py#L62-L82) · [te_body_nut_regrasp.py L330–343](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L330-L343)

<a id="I04"></a>
### I04　三指夹紧控制依赖三路额外载荷信息

**P0 · 实测**　当前闭合和旋紧使用的指根信号来自仿真器投影关节反力。292,567 帧的三个源关节列与导出的对应投影逐项相等。抬升后 1,920 个保持样本中，三路电机输入力矩全为 0，三个源关节的反力矩绝对值却都超过 0.10 N·m。传动估算与源关节三指最大差的中位数为 0.261 N·m。

**影响**　腕部六维力与编码器已确认可用，额外基座应变桥和标定尚未确认。把电机电流、弹簧力矩、投影反力矩、指根外力矩混用会改变接触、预紧和旋转控制。原代码也明确注明横向耦合尚未标定。

**修改建议**　为每个量声明测点、方向、参考点、时间和校准。若有指根桥，先用独立加载标定。若只有腕力和编码器，取件用有限弹性闭合加短抬升及视觉复查。不得据此直接启用原旋紧载荷控制。

**验证方法**　自锁后保持、偏心夹持、单指失去接触、外加扭矩、改变重力方向分别验证。对输入换列、错单位和失去标定应拒绝。

**定位**　[te_hand_mechanism_runtime.py L231–259](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_hand_mechanism_runtime.py#L231-L259) · [controller.py L1109–1121](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1109-L1121) · [controller.py L1437–1440](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1437-L1440) · [te_local_interface_following.py L213–258](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L213-L258) · [te_three_finger_wrench_observer.py L199–207](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_three_finger_wrench_observer.py#L199-L207)

<a id="I05"></a>
### I05　腕部合力不足以推断三指各自受力

**P1 · 实测**　用真实旋紧轨迹按段每 128 个指令抽一个，共 102 个姿态。原三接触点模型中腕部六行秩为 6，加入三路独立指根力矩后秩为 9。附有不改变腕部合力和合矩、却能改变各指径向负荷的单位扰动。

**影响**　这是线性平衡模型的歧义，未附加摩擦和方向约束。9 方程反解是备选分支，这次运行走的是指根力矩控制。即使反解代数上可行，也不能据此确认三指局部接触。

**修改建议**　只估计传感器可以支持的量。把夹紧状态分为接触候选、短行程带载可疑或可信、抓后位姿已核实，必要时加被动防滑结构。另给出有桥和无桥的独立验收条款。

**验证方法**　固定腕部合力，改变内力分配和接触位置，观察能否发现单指松脱。无桥模式中禁止报告各指真值载荷。

**定位**　[te_three_finger_wrench_observer.py L127–151](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_three_finger_wrench_observer.py#L127-L151) · [te_three_finger_wrench_observer.py L163–207](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_three_finger_wrench_observer.py#L163-L207) · [te_local_interface_following.py L258–266](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_local_interface_following.py#L258-L266)

<a id="I06"></a>
### I06　预紧容差与真实可用传动读数的误差预算脱节

**P1 · 实测**　原第 41,185 步经原观察器去皮和重力修正，第一指为 0.479420 N·m，目标 0.489391 N·m，距 0.01 容差边缘约 0.000028 N·m。作为替代信号试算，若输入和输出角各按 0.001 rad 取整，刚度 120 N·m/rad 的纯弹性力矩三指最大误差在 12,686 个旋紧前状态的第 95 百分位为 0.103 N·m。

**影响**　本次的指根门槛作用于投影信号，取整试验针对另一种估算量。未验证的传动替代量即使有两端编码器也可能远超原窄带。原算法有连续样本约束，单帧边缘裕量不代表必须采购该精度传感器。

**修改建议**　通过空手和标定件测量合成载荷偏差、重复性、迟滞与漂移。根据可区分范围设计上限、最低握持证据和稳定时间。保留独立力矩上限，不整体放宽门槛。

**验证方法**　对角分辨率、滞回、丢样及过小和过大夹紧量画误判曲线，分开校准输入端和输出端。

**定位**　[controller.py L1546–1569](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1546-L1569) · [controller.py L1653–1687](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1653-L1687) · [te_three_finger_wrench_observer.py L54–87](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_three_finger_wrench_observer.py#L54-L87)

<a id="area-J"></a>
## J　启动与交付

<a id="J01"></a>
### J01　预检最后阶段按下取消，后续仍可启动完整仿真

**P0 · 反例**　启动器中断后写 STOP_REQUEST，继续采用子进程退出码。替身进程在四项预检通过结果落盘后、父进程拿到正常退出前收到取消。本轮原代码写了请求，仍发起 grasp-lift。子进程若返回 130 则能阻止启动。

**影响**　取消意图没有在父进程锁存。晚到的中断可能产生用户已取消的长时计算。只复现了调度时序，没有启动原仿真或硬件。

**修改建议**　父进程持久记下取消并返回 130，分开记实际子进程退出码。进入装配前再读预检停止标志。附 keep_cancel.patch，仅适用于重新建立校验清单的开发分支。

**验证方法**　在临时副本上检验补丁。覆盖未取消、预检最后取消且子进程返回 0 或 130、仅预检取消、装配中取消、常规预检失败六条路径。

**定位**　[run_current_hand_assembly.py L129–143](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/scripts/run_current_hand_assembly.py#L129-L143) · [run_current_hand_assembly.py L191–210](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/scripts/run_current_hand_assembly.py#L191-L210) · [controller.py L1016–1031](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1016-L1031) · [portable_source_manifest.json L34–34](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/portable_source_manifest.json#L34)

<a id="J02"></a>
### J02　分发包缺少控制脚本和源配置

**P1 · 实测**　在隔离目录把原 setup.py 构建为 wheel。已包含 162 个一级 Python 脚本及 125 个 YAML。36 个普通 JSON、5 个 shell 入口和 isaac/carts_v2 下的 13 个 Python 文件均未包含。已打包的录像入口直接导入缺失的 run_grasp_lift。

**影响**　按分支说明从源码运行可单独找到它们。将安装包视为可独立运行的仿真包，会丢配置与控制器。

**修改建议**　明确把旧整机任务的版本化导出与纯算法 wheel 分开。若要支持从安装目录跑，显式列入运行资源、递归保留子目录，使用包内导入及资源索引。

**验证方法**　清洁环境将 wheel 解包到空目录，隐藏源码，逐条核对列入支持范围的入口和所有配置文件。保留只读资产的哈希核对。

**定位**　[setup.py L13–46](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/setup.py#L13-L46) · [run_body_assembly_with_video.py L15–16](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/run_body_assembly_with_video.py#L15-L16) · [run_grasp_lift.py L1733–1735](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L1733-L1735) · [README.md L8–14](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/README.md#L8-L14)

<a id="J03"></a>
### J03　URDF 命令行工具从 Python 模块层级倒推工作区

**P1 · 实测**　实际 wheel 中导出模块存在。该模块按文件路径回溯三层并拼接 src/iiwa_description。在仓库布局中找到了 handarm.urdf.xacro，在空安装前缀布局中没有找到。

**影响**　正常的 ROS 安装布局与源码树不同，独立 wheel 也没有声明那条固定源码路径。仅验证了查找，未在本机启动 ROS。

**修改建议**　首选经哈希核验的显式描述包目录或 ament 共享目录，记录最终 Xacro 与网格的版本。源码回退必须指明工作区。

**验证方法**　分别在仓库、symlink-install、非软链安装与独立前缀下导出。比较关节、网格哈希和惯量。前两种路径语义也要防止选到旧工作区。

**定位**　[export_isaac_urdf.py L10–13](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/export_isaac_urdf.py#L10-L13) · [export_isaac_urdf.py L57–73](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/kcg_connector/export_isaac_urdf.py#L57-L73) · [setup.py L61–66](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/setup.py#L61-L66) · [package.xml L9–17](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/package.xml#L9-L17)

<a id="J04"></a>
### J04　通用安装依赖与三个记录环境均不吻合

**P1 · 实测**　wheel 元数据锁定 SciPy 1.8.0。9 月 29 日的仿真、规划、视觉环境实际记录依次为 1.17.0、1.10.1、1.15.3。PyPI 元数据显示 SciPy 1.8.0 只接受 Python 3.8 至 3.10，所列 Isaac Sim 发行包要求 Python 3.12。

[SciPy 1.8.0 的 Python 要求](https://pypi.org/project/scipy/1.8.0/)、[Isaac Sim 6.0.1.0 的 Python 要求](https://pypi.org/project/isaacsim/6.0.1.0/)。

**影响**　三套运行环境本就分离，按基线指南可避免直接合并。照通用安装说明使用新版 Python 或把 editable 安装混入专用环境，会发生解析失败或改变版本。

**修改建议**　按计算内核、仿真、视觉和历史复现分层锁定依赖。内核先保持单一解释器和一组有轮子的依赖，真实后端单独锁定。

**验证方法**　对每个锁文件建空环境解析依赖并验证原生模块接口。在无 GPU 的环境也应能跑纯几何、控制和证据测试。

**定位**　[setup.py L47–53](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/setup.py#L47-L53) · [requirements-isaacsim.txt L1–5](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/requirements-isaacsim.txt#L1-L5) · [environment_versions.json L1–33](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/environment_versions.json#L1-L33) · [REPRODUCE_ADAPTIVE_RETURN_BASELINE_20260929_CN.md L18–26](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/docs/REPRODUCE_ADAPTIVE_RETURN_BASELINE_20260929_CN.md#L18-L26)

<a id="J05"></a>
### J05　旧引导把有解释器路径当作已安装

**P2 · 反例**　临时工程中把两个解释器替身设为启动即失败，跳过 apt 与构建。脚本仅检查文件可执行，报告全部完成且返回 0。默认的 Isaac 目录用 HOME/WorkPlace，而执行入口默认按仓库的父目录查找。单独加载生成脚本可使路径一致。

**影响**　这是旧引导的风险。当前复现文档已提醒不能据此认定三个环境准备完成。首次安装被打断后重跑也可能跳过残缺依赖。

**修改建议**　将旧脚本移到历史目录或只输出指向当前指南的提示。需要幂等安装时先验证解释器版本、依赖以及本地编译模块，用一个配置解析器管理路径。

**验证方法**　解释器存在但不可运行、依赖缺失、旧前缀、任意工作目录和安装中断后重试。替身测试仅执行跳过分支，未装系统软件。

**定位**　[bootstrap.sh L71–103](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/scripts/bootstrap.sh#L71-L103) · [bootstrap.sh L113–122](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/scripts/bootstrap.sh#L113-L122) · [run_isaac_python.sh L8–18](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/run_isaac_python.sh#L8-L18) · [te_runtime_paths.py L6–8](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_runtime_paths.py#L6-L8) · [REPRODUCE_FOUR_CAMERA_BASELINE_20260920_CN.md L59–59](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/docs/REPRODUCE_FOUR_CAMERA_BASELINE_20260920_CN.md#L59)

<a id="J06"></a>
### J06　软件包自述与最新可执行路径不同步

**P2 · 代码**　子包说明把视觉抓取和装配标为尚待接通，实际版本命令包含视觉启动、搬运、入键与换抓。中央指南另有更具体边界。

**影响**　新接手者容易把历史未实现项当成当前缺口，或误把执行过当作真机验收过。

**修改建议**　只维护一份机器可读的任务与证据状态表。根目录、子包和发布说明共用生成的摘要，列明实际支持入口与仍缺的验证。

**验证方法**　持续集成核对子包说明链接、分支标识、命令阶段和验收范围。

**定位**　[README.md L5–17](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/README.md#L5-L17) · [assembly_command.json L1–45](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_command.json#L1-L45) · [run_current_hand_assembly.py L24–28](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/scripts/run_current_hand_assembly.py#L24-L28)

<a id="area-K"></a>
## K　仿真时间与延迟

<a id="K01"></a>
### K01　主机负载改变仿真等待步数

**P1 · 实测**　对照 trace_metadata、phase_timing 与 phase_intervals，螺母阶段 21 次计算实耗合计 24.8593 s，经逐事件向上取整后额外安排 23,876 个受保护的物理步。另有 16 个固定半秒保持段。

**影响**　同一初态换工作站或改变负载会改变决策可用时刻。完整区间计时含跨阶段杂项，不能全部记成可省时间。

**修改建议**　将主机实耗与目标设备延迟分开。新分支可按执行事件回放延迟表，硬件方案按实测分布注入。传感器、控制与保护仍按物理步更新。

**验证方法**　以同一组事件将计算时间缩半、加倍，原实现分别 11,944 和 47,741 步。原函数加封装后均重放 23,876 步，异常回调、跳步和第 9 步护停仍会中断。尚无整机 A/B。

**定位**　[perception_latency.py L27–48](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/perception_latency.py#L27-L48) · [te_body_nut_regrasp.py L364–378](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L364-L378) · [te_body_nut_regrasp.py L470–478](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L470-L478) · [te_body_nut_regrasp.py L526–543](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L526-L543) · [te_body_nut_reindex.py L184–193](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L184-L193) · [te_body_nut_reindex.py L450–457](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L450-L457)

<a id="K02"></a>
### K02　旋转和保持标签容易误导优化

**P1 · 实测**　从第 173699 步到 289686 步，六段 rotation_turn 用时 747.58 s，只占整轮 7.65%。所有以 _hold 结尾的区间占 3,324.99 s，其中 grip_hold 用了 1,302.90 s，包含执行预紧。

**影响**　仅将旋转标签的墙钟开销降为零且其余不变，提速上限约 1.083 倍。停在原位仍会发生力调节、微滑和碰撞。

**修改建议**　按等待计算、主动建力、稳态维持、新观测、控制输出五个属性分别计时。等待区间保留随时间演化的物理接触。

**验证方法**　让每个事件拥有独立开始和结束时钟。原记录中 9 个只有规划等待步的区间共 884.44 s，全部 21 个含等待的区间共 1578.26 s。混合段需另测。

**定位**　[te_body_nut_regrasp.py L651–714](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_regrasp.py#L651-L714) · [te_body_nut_reindex.py L308–346](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_nut_reindex.py#L308-L346) · [controller.py L1101–1108](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1101-L1108)

<a id="K03"></a>
### K03　不同阶段对观测延迟的口径不一致

**P1 · 实测**　初始视觉与规划把 26.2571 s 转为 25,207 步。夹持后两次相位观测把相机创设、渲染、写读深度、推理和资源回收一起计时，共 4,350 步。掌部连续估计明确剔除渲染和 I/O。

**影响**　改缓存、录像或 GPU 后同一控制器接收到的数据时序也会变动，配置明确尚未标定硬件延迟。

**修改建议**　所有观测记录采集时刻、设备交付、估计完成、控制消费、主机分析时长五个字段。使用目标延迟表，跟踪原帧时标与最大年龄。

**验证方法**　从 30 次可直接对账的计算与观测事件已确认 57,109 个等待步，包括螺母 21 次。仅为可核对的子集。更换渲染器后检查控制输入和时序哈希。

**定位**　[run_grasp_lift.py L10544–10567](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/run_grasp_lift.py#L10544-L10567) · [four_camera_grasp_observation.py L41–63](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_grasp_observation.py#L41-L63) · [four_camera_grasp_observation.py L96–117](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_grasp_observation.py#L96-L117) · [four_camera_perception_session.py L184–201](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/four_camera_perception_session.py#L184-L201) · [te_body_key_entry.py L167–174](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_key_entry.py#L167-L174) · [assembly_task.yaml L645–650](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L645-L650)

<a id="area-L"></a>
## L　低速运动与交接

<a id="L01"></a>
### L01　入键的笛卡尔限速只覆盖导纳项，未覆盖后加的跟踪纠偏

**P1 · 实测**　35,303 条实际下发记录中，横向导纳项峰值 0.0122 mm/s。第 136030 步用测得姿态的雅可比和名义关节增量折算，工具横向约 0.480 mm/s，导纳贡献仅 0.0023 mm/s。使用接触前固定手物关系作杠杆臂，允许其位置有 10 mm 偏差仍约有 565 步下界超过 0.15 mm/s。

**影响**　低速时即使未触发关节速度限制，端部指令也可能明显超出预想。

**修改建议**　把前馈与纠偏合成到同一工具坐标，再做带关节约束的限速，限制累积跟踪误差。对限速后的关节解再投影复核。

**验证方法**　对漂移、延迟视觉更新、卡滞和无接触接近分别记录导纳请求、投影后速度与物体运动，发现失配暂停推进。

**定位**　[te_foundationpose_handoff_runtime.py L511–520](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L511-L520) · [te_foundationpose_handoff_runtime.py L584–614](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L584-L614) · [assembly_task.yaml L59–69](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L59-L69)

<a id="L02"></a>
### L02　原回合入键近接段存在位置通道与速度通道长期不闭合

**P1 · 实测**　135266 至 135745 步为接触前去偏保持。第六轴 480 个位置增量均为零，按 960 Hz 对导出速度左、右端积分都约为 1309 µrad。后面的 35,303 个已执行样本中该轴位置净变 −0.03313 rad，右端速度积分为 −0.12508 rad。相差的量级不能用错开一拍解释。

**影响**　微动中的限速、阻尼估计与卡住判别可能给出矛盾结论。回调端点速度和求解器内部积分速度口径可能不同，不能据此认定导出有错。

**修改建议**　同一基座和载荷下做无接触单轴匀速及多关节慢速回放。核对位置迭代内的浮点分辨率、求解器更新顺序和读取时间。保留两路数据并标明分歧。

**验证方法**　静止、慢动与回转三类分别报告多时间窗角度净变、速度积分及误差。改变迭代次数还要复核接触压入与保持。

**定位**　[evaluate_run.py L998–1007](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/evaluate_run.py#L998-L1007) · [controller.py L1034–1058](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/carts_v2/controller.py#L1034-L1058) · [te_foundationpose_handoff_runtime.py L325–329](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L325-L329)

<a id="L03"></a>
### L03　公开接近段在明显未入槽时出现横向偏摆

**P1 · 实测**　按观测步对齐，原始插头横向偏差从 18.38 µm 上升到 176.98 µm，再收回到 16.69 µm。最高点仍有约 2.86 mm 轴向间距。按真实位置相隔 50 ms 的弦速，最高横向 0.606、轴向 0.509 mm/s。用编码器和固定手物关系复核为 0.604 和 0.509 mm/s。

**影响**　单步速度受位置精度影响，较长窗口仍可见明显偏摆。只验到位姿态会漏掉接近段的动态风险，不能把接触前偏摆归因于键槽摩擦。

**修改建议**　接触前建立跟踪稳定性门，分离任务目标、关节目标、腕部和插头四条轨迹。记录未稳定时的保护行为。

**验证方法**　保持相同实物几何和实际速度限制，用 1、8、24、48、96、192 步窗口复核，区分自由阶段与入口附近。

**定位**　[te_foundationpose_handoff_runtime.py L388–404](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L388-L404) · [te_foundationpose_handoff_runtime.py L592–620](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L592-L620) · [assembly_task.yaml L58–69](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L58-L69)

<a id="L04"></a>
### L04　入键初始去偏不拦截恒定扭矩和波动过大的基线

**P1 · 反例**　把原接触生成器接到合成输入。零起点后 24 N·mm 扭矩第 49 个活动样本触发 15 N·mm 附加门。先有 12 N·mm 再到同一 24 N·mm，119 个活动样本都未触发该门。稳定 19 N·mm 也能被整体当作零点，正负交替 18 N·mm 仍能进入试探。

**影响**　带缆预扭或零点异常可混入扣除项。原工程独立腕部及单指保护另有职责，本项只评附加试探门。

**修改建议**　在明确离面的位置检查六维均值、方差与漂移，扣偏只供接触估计。完整载荷保护独立保留，力臂与载荷口径先统一。预扭过大时先处理来料与理线。

**验证方法**　同终值不同起始扭矩、波动、漂移、采样中断、恒偏和轴向负载分别测试。超出可辨识范围时禁止进入寻键。

**定位**　[te_foundationpose_handoff_runtime.py L365–399](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L365-L399) · [te_foundationpose_handoff_runtime.py L434–467](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L434-L467) · [assembly_task.yaml L93–98](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L93-L98)

<a id="L05"></a>
### L05　一次越过编码深度就会锁存，保持中退回仍通过在线交接

**P0 · 反例**　对原生成器合成一帧 7.86 mm，其余保持期为 7.55 mm。配置目标 7.85 mm。没有接触证据，483 个活动样本里仅 1 个越过目标，仍返回达到编码深度、待物理复核。第二个反例将轴向观测变化限制在 0.299 mm/s 内，末值 7.740 mm，同样只越过一帧，结果不变。已隔离下游动作与碰撞查询。

**影响**　单帧跳变、视觉关系重估或真实回弹都可能污染交接。该反例只命中在线候选，不表明旧回合实际失败或事后判断也会放行。

**修改建议**　进入保持可以锁存候选，向开手或换抓交接前重算带滞回的完整窗口。需要接触或独立通过证据、位移与手物关系一致、无持续回退，观察不足时拒绝。另附在临时副本接入的仿真拦截样例，复核接近变化、腕部输入、滤波记录及双重交接时效。

**验证方法**　给保持开头、中段、最后一拍各注入回退。检查交接、退让、二次进入和末窗刷新，不让旧候选复用。

**定位**　[te_foundationpose_handoff_runtime.py L492–500](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L492-L500) · [te_foundationpose_handoff_runtime.py L571–575](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L571-L575) · [te_body_key_entry.py L325–336](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_key_entry.py#L325-L336) · [assembly_task.yaml L71–80](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/reproducibility/adaptive_return_baseline_20260929/assembly_task.yaml#L71-L80)

<a id="L06"></a>
### L06　无效力矩样本可流入旋转求解才被发现

**P2 · 反例**　给原生成器一个非有限扭矩，附加试探比较没有先报告无效传感器，本次环境在旋转正交化时才抛出线性代数异常。外层有捕获和暂停。库版本与上游校验可改变首个失败位置。

**影响**　计算错误掩盖首个坏传感器样本，影响排查和失败归因。

**修改建议**　进控制器时检查帧号、时间戳、六维测值、齐次矩阵和滤波器状态，保留首个故障字段及来源。

**验证方法**　六个载荷分量和状态输入逐项注入非有限值，确认在构造新目标之前中止且记录明确。

**定位**　[te_foundationpose_handoff_runtime.py L434–468](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L434-L468) · [te_foundationpose_handoff_runtime.py L589–609](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_foundationpose_handoff_runtime.py#L589-L609) · [te_body_key_entry.py L313–321](https://github.com/dongtian12138/kcgtest1/blob/1bc81634344334411f403ba05ad67e94ea2b3532/src/kcg_connector/isaac/te_body_key_entry.py#L313-L321)

