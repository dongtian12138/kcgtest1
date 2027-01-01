"""Compare two uses of measured motion at a new grip. Actual torque
criteria, sensor thresholds, travel and the protective layer are fixed."""
from 指令 import once
def retouch(s):
    # Re-use the existing low-force settling law when the previous
    # bearing step was not resolved on the axial encoder. A pressure
    # command has no bearing on the independent proof decision.
    k='             (repeated_support && measured<compression));'
    return once(s,k,'''             (repeated_support && (measured<compression ||
                    std::abs(mark.increment)<=trial.quant)));''')
def share_recovery(s):
    # In a loaded regrasp a large plunge can include captive-ring float.
    # Do not increase thrust or fight it with withdrawal against a seated
    # seal. Register excess for the upcoming ordinary opening only.
    k='''                if(flat && support && !repeated_support && mark.samples>=60. &&
                   !mark.reject && !reg.active && !bridge.bad){'''
    s=once(s,k,'''                if(flat && support && mark.samples>=60. &&
                   !mark.reject && !reg.active && !bridge.bad){''')
    return once(s,'''                    if(plunge>spread){
                        // Decompress the excess over one wrist observation
                        // window. Keep the existing speed and alarm limits.
                        v=std::clamp(v-(plunge-spread)/.10,-r[5],r[5]);
                        axial_relief=true;
                    }''','''                    const double allowed=repeated_support?
                        std::max(spread,article::half+trial.quant):spread;
                    if(plunge>allowed){
                        // Maintain steady support during a loaded regrasp.
                        // Share the clearance lift only after unloading.
                        if(!repeated_support)v=std::clamp(v-(plunge-allowed)/.10,-r[5],r[5]);
                        axial_relief=true;
                    }''')
