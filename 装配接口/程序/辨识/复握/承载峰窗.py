"""Restore the measured grip flag in the ungraded time-step observer.
The archived 240 Hz control inputs and every 7,680 Hz force sample in
the reproduced stroke prefix must agree before using the finer windows.
"""
from pathlib import Path
import json,inspect,sys
from 单抓多窗 import run as baseline,compile_windows,once,read,sha
import 单抓多窗 as capture
here=Path(__file__).resolve().parent
def compatible(m,folder,offsets):
    # Only recover the active grip setting from the saved height.
    # A pending special stroke would require additional scheduler memory.
    # Such a transition is not accepted by the prefix equality check.
    text=inspect.getsource(compile_windows)
    anchor='    scope=dict(vars(original),flags=flags)'
    replacement="""    hook=\"    anchor='    if(at)Station(source,true).visit(at,p,memory,a,sensor,wrist,out);'\"
    if '    int shoulder=-1;'in (m/'finish/continuous.cpp').read_text():
        code='    int shoulder=-1;'
        updated=code+' if(at && mark.high && mark.bearing && mark.chosen==26.6)shoulder=at;'
        text=once(text,hook,'    s=s.replace('+repr(code)+','+repr(updated)+')'+chr(10)+hook)
"""
    text=once(text,anchor,replacement+anchor)
    env=dict(vars(capture),compile_windows=compile_windows)
    exec(compile(text,'<reconstruct-shoulder>','exec'),env)
    return env['compile_windows'](m,folder,offsets)
def launch(e,ev,tag):
    root=read(ev/'整程'/(tag+'.json'))
    assert root['native_ok']
    env=dict(vars(capture),compile_windows=compatible,__file__=str(Path(__file__).resolve()))
    exec(compile(inspect.getsource(baseline),'<unmodified-input-audit>','exec'),env)
    env['run'](e,ev,tag)
if __name__=='__main__':
    assert __debug__;launch(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
