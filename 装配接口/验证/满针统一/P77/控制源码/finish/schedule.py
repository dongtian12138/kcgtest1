"""Plan the sequence once. The wrist controller chooses when to finish.

Units here are s, mm, N, N mm, degrees and finger joint radians. hold_nm is in N m.
A row is [operation, seconds, ...]. The distinction between ordinary and final
opcodes lets the controller branch immediately on a confirmed seating event.
"""
from enum import IntEnum


class Op(IntEnum):
    WAIT = 0
    ADVANCE = 1
    OPEN = 2
    MOVE = 3
    GRIP = 4
    RELIEVE = 5
    TURN = 6
    LAST_OPEN = 7
    UNWIND = 8
    LAST_WAIT = 9
    LAST_MOVE = 10
    LAST_RELIEVE = 11
    REGISTER = 12


def adaptive(*, anchor=.61, gap=.037, z=25., pre=28., span=56., rate=13.,
             early=3., late=12., gain=.040, side=.10, drive=.94, steps=13,
             clearance=4., part=.636, span_z=7.4, elastic=.9, rise=485., load=10.,
             wait=.65, travel=5.8, climb=1., tests=2, probe_n=3.,
             hold_nm=.55, cap_deg_s=4., settle=.06, stroke_deg=5.5, back_range=5.,
             relief_mm=.35, relief_rate=0., preload_nmm=55., relief_limit=0., keep_height=1,
             confirm_retreat=.5, turn_fraction=.5, opposition_s=.08, confirm_deg=0., support_extension_mm=1.,
             support_probe_mm=0., support_pivot=.04, support_dwell=1., reverse_start=0):
    """Generate the full upper bound on actions. A contact can end a row early."""
    if not (isinstance(steps, int) and steps>0 and isinstance(tests, int) and tests>=1):
        raise ValueError("steps 和 tests 需要正整数")
    if min(rate, span, clearance, settle)<=0 or keep_height not in (0,1):
        raise ValueError("检查速度、角程、退开量、停稳时间和重抓基准")
    if relief_mm and preload_nmm<=0:
        raise ValueError("条件退让需要有效的负载参照")

    actions=[]
    def add(op, seconds, *params):
        actions.append([int(op),seconds,*params])

    def fingers(seconds, angle, final=False):
        add(Op.LAST_OPEN if final else Op.OPEN,seconds,angle,angle-.095,angle,0.)

    def grip():
        add(Op.REGISTER,12.)
        add(Op.GRIP,1.9,gap,.07,.545,.724)

    def clear_rim(final=False):
        # Clear the receptacle flange before spreading the tips fully.
        fingers(1.,part,final)
        add(Op.LAST_WAIT if final else Op.WAIT,.12)
        add(Op.LAST_MOVE if final else Op.MOVE,1.2,0.,0.,clearance)
        fingers(.7,.59,final)

    # Nominal travel from the 6 mm checkpoint to 7.85 mm. The axial reaction
    # can request a regrasp before that travel is spent.
    add(Op.WAIT,1.)
    if reverse_start not in (0,1) or support_probe_mm and support_dwell<=0:
        raise ValueError("检查首段复探设置")
    extra=[support_probe_mm,support_pivot,support_dwell,.14,reverse_start] if support_probe_mm or reverse_start else []
    add(Op.ADVANCE,12.,1.85,.74,.55,anchor,.35,support_extension_mm,*extra)
    add(Op.WAIT,.2)
    fingers(2.,.59)
    add(Op.WAIT,.4)
    add(Op.MOVE,4.,0.,0.,-z)
    add(Op.WAIT,.4)
    add(Op.MOVE,1.75,0.,0.,0.,0.,0.,pre)
    add(Op.WAIT,.25)
    grip()
    add(Op.WAIT,.5)
    if relief_mm:
        seconds=max(.75,relief_mm/relief_rate) if relief_rate>0. else .75
        if relief_limit and relief_limit<=relief_mm:
            raise ValueError('追加退让上限应大于第一次试探位移')
        if relief_limit:
            # 1.5 s for a gentle extension. Leave another .25 s to settle if needed.
            add(Op.MOVE,seconds+1.75,0.,0.,relief_mm,0.,0.,0.,0.,preload_nmm,float(keep_height),
                relief_limit,seconds,1.5)
        else:
            add(Op.MOVE,seconds,0.,0.,relief_mm,0.,0.,0.,0.,preload_nmm,float(keep_height))

    for k in range(steps):
        pressure, correction = (early,.06) if k<3 else (late,gain)
        add(Op.TURN,span/rate,span,pressure,correction,2.,side,rise,wait,
            drive,confirm_deg,travel,climb,load,.1,3.,span_z,elastic,tests,
            probe_n,5.,confirm_retreat,turn_fraction,opposition_s)
        if k+1==steps:
            break
        add(Op.WAIT,.25)
        add(Op.RELIEVE,1.75,1.1,.38,5.,4.,1.)
        clear_rim()
        add(Op.WAIT,.3)
        add(Op.MOVE,span/30.,0.,0.,0.,0.,0.,span,clearance)
        add(Op.WAIT,.25)
        fingers(.8,part)
        add(Op.MOVE,1.25,0.,0.,-clearance)
        grip()
        add(Op.WAIT,.25)

    # Only execute after the controller has confirmed resistance on a new grip.
    add(Op.LAST_WAIT,settle)
    add(Op.LAST_RELIEVE,1.75,1.1,.38,5.,back_range,1.,1000.*hold_nm,.006,cap_deg_s,stroke_deg)
    clear_rim(final=True)
    add(Op.LAST_WAIT,.35)
    add(Op.UNWIND,1.8)
    add(Op.LAST_MOVE,4.,0.,0.,39.)
    add(Op.LAST_WAIT,3.2)
    return actions
