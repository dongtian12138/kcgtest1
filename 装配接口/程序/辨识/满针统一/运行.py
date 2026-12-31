"""Same tray launcher. Cross-check actual expanded control against the
original profile loader after the process closes. No trial policy switches."""
from 公用 import *
from 展开核查 import checkrun
import 台位,inspect
def launch(v,t):
    source=inspect.getsource(台位.start)
    def replace(a,b):
        nonlocal source
        assert source.count(a)==1
        source=source.replace(a,b)
    replace("args=[sys.executable,'-Bu',m/'main.py'", "args=[sys.executable,'-Bu',HERE/'环境入口.py',m/'main.py'")
    replace("script=sha(Path(__file__))", "template=sha(Path(__file__)),script=sha(HERE/'运行.py'),sensor_loader=sha(HERE/'环境入口.py')")
    replace('    verify_inputs(v,t)','    checkrun(v,t,True)')
    scope=dict(vars(台位),checkrun=checkrun)
    exec(compile(source,'<same registered launch>','exec'),scope)
    scope['start'](v,t)
if __name__=='__main__':assert __debug__;launch(*sys.argv[1:])
