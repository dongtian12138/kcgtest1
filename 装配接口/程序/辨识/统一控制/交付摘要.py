"""Generate the reader-facing section from the verified per-run CSV only."""
from pathlib import Path
from 比对实参 import read,sha,root,report
from 同一控制核验 import audit
from 整程对照表 import all_cases
import csv,sys
def display(x,n=2):return f'{float(x):.{n}f}'if x not in (None,'')else '—'
def table(rows):
    s=['| 来料 | 结果 | 主试仿真时间 s | 离手 60 秒最低止口力 N | 离手 60 秒最低牙面载荷 N | F1 / F2 / F3 瞬时峰 N | 最高 100 ms 均值 N |',
       '|---|---|---:|---:|---:|---:|---:|']
    for a in rows:
        c=a['来料'];u=c.replace('_L','');digits=' / '.join(display(a[f'F{k}瞬时峰_N'])for k in (1,2,3))
        s.append(f"| [{u}](验证/同版地面/V10/地面/整程/{c}.json) | {a['机械结果']} | {display(a['主试仿真秒'],1)} | {display(a['止口最低六十秒_N'])} | {display(a['牙面最低六十秒_N'])} | {digits} | {display(a['最高单指百毫秒_N'])} |")
    return '\n'.join(s)
def render(extra):
    audit('V10',True,extra);all_cases(['V7','V8','V9','V10'])
    summary=read(report/'同版汇总.json');f=report/'同版逐例.csv';assert sha(f)==summary['csv']
    with f.open(encoding='utf-8-sig')as g:rows=[a for a in csv.DictReader(g)if a['版本']=='V10']
    main=rows[:3];new=rows[3:]
    assert [c['来料'] for c in main]==['A_L01','A_L05','A_L09'] and all(a['六十秒通过']=='True'for a in main)
    assert all(x['保护触发次数']=='0'and x['是否抵肩前放行']=='False'and x['原判']=='INCOMPLETE' for x in main)
    assert all(len({a[k]for a in rows})==1 for k in ('运动参数_SHA256','动作表_SHA256','程序_SHA256','执行库_SHA256'))
    if extra:assert len(new)==2
    else:assert not new
    for x in main:
        tag=x['来料'];older=summary['reverse_order_evidence']['V10/'+tag]
        if tag in ('A_L01','A_L05'):
            assert any(not r['loaded']and not r['current_permission'] for r in older)
    h=read(report/'V10/独立起步/A_L05_同握回查.json')
    assert h['equal'] and h['steps']==341531 and len(h['streams'])==8
    assert read(report/'V10/地面/重复性/A_L09.json')['same_physics']
    full=summary['groups']['V10'];other=full['additional']
    step=460800*len(main)
    out=['## V10 同一控制器的结果',
        '**地面无针空座的三个开发来料全部通过机械整程和离手 60 秒复核。** 三条都从托盘独立开始，未拼接旧动作。共用同一份程序、展开后的运动参数、489 行动作表和同一个执行库。三例均没有提前撤手或触发力保护。',
        table(main),
        f'每例先在主试中独立完成抓取、寻键、进给、多次换抓、旋紧、松手和撤离。随后从已保存的撤手站位重新积分，先对齐原始末段的 8 路记录，再核对完整的 60 秒保持。三例合计 {step:,} 个保持步，止口与工作牙持续承载，没有手指与连接器、手指与法兰及手与线束的接触载荷。保持时间包含主试末 3 秒。',
        '**原 L 的三份结果均为 `INCOMPLETE`。** 三份原核验均通过记录一致性检查。每份仅 `pins_and_threads_retained` 为假，原规则要求 128 对插针和插孔承载，A 版没有金属配对。以上结论限于地面、J599 S3.0 A、实验室原精度和 32 芯等效线束。样件换向空程与模型仍不一致，材料和绝对力值未用本件实测标定。不能推及其他接触件状态、TE、微重力或实机。',
        '[逐例对照 CSV](验证/同版地面/同版逐例.csv) · [离线核验页](同版装配核验.html) · [实际参数核对](验证/同版地面/V10/实参.json) · [V10 复现说明](程序/辨识/统一控制/本机说明.md)']
    if new:
        out+=['### 同一控制器的追加检验',
            f"两条来料在三组整程完成前按原始表格的固定顺序选定。只在三组全部通过后启动，参数和程序均未变更。新增来料中 {other['held']}/{other['tested']} 通过。与开发组分别报告，不能据少量固定样本估计总体成功率。",
            table(new),
            'A13 在复握时触发指力保护。A17 复握时的运动段腕矩和固定相机覆盖都不足。两例都在最后一次开手时保持了止口承载，均未完成撤手。两次原核验拒绝了含先前单次认可的中止记录，原返回码和失败结果均已保留。较早的 A13 脱卡还受仿真步长影响。',
            '[查看追加两例的控制、接触与成像证据](新增来料复核.md) · [事前选取记录](验证/同版地面/追加顺序.json) · [分开计数](验证/同版地面/同版汇总.json)']
    else:out+=['### 追加检验','[预先选定的 A13 与 A17](验证/同版地面/追加顺序.json)尚未纳入本表。前三条均为开发时见过的来料，不能从中计算总体成功率。']
    out+=['### 先认可，再用另一抓验功',
          'A01 在动作 213 的深度约 14.9453 mm，A05 在动作 243 约 15.0044 mm。当时各自的旧逆序放行条件均满足，且止口都未承载。V10 保留第一次认可，要求新的独立复握完成测功和双视图检查，在动作 228 和 258 才准许撤手。A09 则在动作 228 明确看到正间隙，作废前次认可，于 243、258 重新取证。这里只核对同一条记录上的逻辑，未把截断或替代的分支作为整程计数。',
          'A05 独立整程从动作 238 直到最后的 341,531 步与先前同一起点短段的 8 路数据完全一致。A09 与此前同一来料的主试、保持可重复，不重复当作新来料。[A05 对照](验证/同版地面/V10/独立起步/A_L05_同握回查.json) · [A09 对照](验证/同版地面/V10/地面/重复性/A_L09.json)',
          '### 指力结果的边界',
          '上表保留原步长峰值。保持已记录的控制指令不变，将各自峰值附近约 12 毫秒的同一时窗细化 2 至 64 倍。A01 的局部峰为 25.92–26.01 N，A05 为 34.14–34.32 N，A09 为 28.27–28.72 N。A05 在更小步长下仍有较高瞬时力，100 ms 均值峰也高于 30 N。没有将细化值替换进整程成绩。30 N 是控制分析参考，不能作为硬件安全证明。[局部核验](验证/同版地面/V10/地面/峰窗回读/)',
          '在装配接口目录运行 `python3 -B 程序/辨识/统一控制/同版离线复核.py` 核对 V7、V8，再运行 `python3 -B 程序/辨识/统一控制/追加核验.py` 核对本次五条同版记录与短段证据。离线核对只验证证据之间的一致性。重新积分用本机包及相应依赖。']
    p=root/'同版装配.md';text=p.read_text();front=text.split('## V10 同一控制器的结果')[0].split('## 原协议与统一参数的结果')[0].strip()
    mark='## 原协议与统一参数的结果';rear=mark+text.split(mark,1)[1];p.write_text(front+'\n\n'+'\n\n'.join(out)+'\n\n'+rear)
if __name__=='__main__':assert __debug__;render('--extra'in sys.argv)
