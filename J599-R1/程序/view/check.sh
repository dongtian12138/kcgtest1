#!/bin/bash
source "$(dirname "$0")/../env.sh"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-/tmp/kcg-review.mNP5f2a8/browser}"
nice -n 16 "$T" 程序/view/打包几何.py >记录/图集.log 2>&1
bash 程序/view/build.sh
nice -n 16 taskset -c 14-17 "$T" -u 程序/view/test.py >记录/网页三.log 2>&1
bash 程序/view/build.sh
nice -n 16 taskset -c 14-15 "$T" -u 程序/view/test.py nogl >记录/网页备用.log 2>&1
tail -3 记录/网页备用.log
