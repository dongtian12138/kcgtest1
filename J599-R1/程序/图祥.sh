#!/bin/bash
source "$(dirname "$0")/env.sh"
pdftoppm -f "$2" -l "$2" -singlefile -r "$3" -x "$4" -y "$5" -W "$6" -H "$7" -png "资料/$1.pdf" "资料/图页/$1_${2}_$8"
