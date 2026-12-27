#!/bin/bash
source "$(dirname "$0")/env.sh"
n=$1;shift
for p in "$@";do
  f="资料/图页/${n}_$p"
  [[ -s "$f.png" ]] || pdftoppm -f "$p" -l "$p" -scale-to 1480 -png -singlefile "资料/$n.pdf" "$f"
done
