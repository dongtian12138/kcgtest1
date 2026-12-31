set -euo pipefail
cd "$AD"
v="$1";tag="$2";job="$3";u="$R/定版/新策略/同版地面";g="$u/$v";e="$g/新策略/联试整程";o="$AD/验证/同版地面/$v/地面";r="$e/整程/$tag";m="$e/A/模型";j="$AD/程序/辨识/复握";q="$AD/程序/辨识/统一控制";p="$L/.venv/bin/python";pub="$W/交付件/同版地面/$v"
export J35_REPLAY_DISPLAY="$W/交付件/校正双环境/回放数据" MALLOC_ARENA_MAX=2
unset PYTHONPATH
test -s "$o/整程/$tag.json" && test -s "$r/manifest.json"
case "$job" in
 monitors)
  c="$AD/程序/辨识/统一闭环"
  nice -n14 "$p" -Bu "$c/观测重算.py" "$u" "$v" "$tag"
  if test "$v" = G11 ;then
    nice -n14 "$p" -Bu "$c/放行边界.py" "$u" "$v" "$tag"
  else
    nice -n14 "$p" -Bu "$c/动窗实测.py" margin "$u" "$v" "$tag"
    nice -n14 "$p" -Bu "$c/牵引复算.py" "$u" "$v" "$tag"
    nice -n14 "$p" -Bu "$c/时窗反例.py" "$u" "$v" "$tag"
    if test "$v" = G14;then nice -n14 "$p" -Bu "$c/片段外推.py" "$u" "$v" "$tag";fi
    if python3 -B -c 'import json,sys;sys.exit(json.load(open(sys.argv[1])).get("charge")!="increment")' "$o/../统一登记.json";then
      nice -n14 "$p" -Bu "$c/压紧回读.py" "$u" "$v" "$tag" final
    fi
  fi
  nice -n14 "$p" -Bu "$c/深度复查.py" "$u" "$v" "$tag"
  nice -n14 "$p" -Bu "$c/受力全窗.py" "$u" "$v" "$tag"
  nice -n14 "$p" -Bu "$q/带载反转.py" "$u" "$v" "$tag"
  nice -n14 "$p" -Bu "$q/跨抓进给对照.py" "$u" "$v" "$tag"
  nice -n14 "$p" -Bu "$q/双相机覆盖.py" "$u" "$v" "$tag"
  (cd "$q";nice -n14 "$p" -Bu -c 'from 开手逐次 import summarize;from 保护回读 import guard;from pathlib import Path;import sys;args=(Path(sys.argv[1]),*sys.argv[2:]);summarize(*args);guard(*args)' "$u" "$v" "$tag")
  nice -n14 "$p" -Bu "$c/过程证据.py" "$u" "$v" "$tag"
  nice -n14 "$p" -Bu "$c/同窗传矩.py" "$u" "$v" "$tag"
  nice -n14 "$p" -Bu "$c/支点比对.py" "$u" "$v" "$tag"
  if test "$v" = G11 ;then
    nice -n14 "$p" -Bu "$c/运动测矩.py" "$u" "$v" "$tag"
    nice -n14 "$p" -Bu "$c/电桥连续.py" "$u" "$v" "$tag"
  fi
  ;;
 signals)
  test -s "$AD/验证/同版地面/$v/实参.json"
  nice -n15 "$p" -Bu "$q/停止旁证.py" "$u" "$v" "$tag"
  nice -n14 "$p" -Bu "$q/整程旁证.py" "$u" "$v" "$tag"
  nice -n15 "$p" -Bu "$q/指令与驱动.py" "$u" "$v" "$tag" --closed
  nice -n15 "$p" -Bu "$q/共同进给.py" "$u" "$v" "$tag"
  ;;
 hold)
  test "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["mechanical_observation"])' "$o/整程/$tag.json")" = True
  nice -n13 "$p" -Bu "$j/离手保持.py" "$e" "$tag" "$o/离手保持"
  nice -n13 "$p" -Bu "$j/离手转角.py" "$e" "$o" "$tag"
  ;;
 display)
  exec 8>"$g/回放写入锁"
  flock -x 8
  nice -n15 "$p" -Bu "$AD/程序/辨识/统一闭环/回放.py" "$W" "$L" "$u" "$v" "$tag"
  node "$j/../回放/检查.cjs" "$pub" "$g/界面/$tag" "$tag"
  ;;
 physics)
  if test -s "$r/clearance.json" && test -s "$r/finish/carry.npz";then
   nice -n15 "$p" -Bu 程序/辨识/线束自距.py "$r" "$o/线束自距"
   nice -n15 "$p" -Bu 程序/辨识/手线证据.py "$m" "$r" "$o"
  fi
  nice -n15 "$p" -Bu 程序/接触守恒.py "$r" --out "$o/步末反力"
  nice -n15 "$p" -Bu 程序/辨识/全程止推.py "$r" "$m" "$o"
  nice -n15 "$p" -Bu 程序/实手/分段指面.py "$m" "$r" --resultant --out "$o/合力面"
  nice -n15 "$p" -Bu 程序/辨识/试提复核.py "$m" "$r" --out "$o/试提"
  if test -s "$r/finish/m2_steps.f64" && test "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["native_ok"])' "$o/整程/$tag.json")" = True;then nice -n15 "$p" -Bu "$j/失载对照.py" "$r" "$o";fi
  ;;
 faces)
  nice -n15 "$p" -Bu 程序/分离记录.py "$m" "$r" --out "$o/分离"
  nice -n15 "$p" -Bu 程序/实手/逐帧表面.py "$m" "$r" --out "$o/逐帧指面"
  if test -s "$r/start/start.json";then
   nice -n15 "$p" -Bu 程序/辨识/寻键读数.py "$r" --out "$o/寻键读数"
   nice -n15 "$p" -Bu "$j/受载寻键.py" "$r" "$o/受载寻键"
  fi
  ;;
 *) echo "unsupported $job" >&2; exit 2;;
esac
df -B1 .
