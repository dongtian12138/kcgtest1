#!/bin/bash
source "$(dirname "$0")/env.sh"
while IFS=$'\t' read -r n url;do
 (
   if [ ! -s "资料/$n.pdf" ];then
    curl -fsSL --max-time 90 --connect-timeout 15 "$url" -o "资料/$n.tmp" || exit 1
    if pdfinfo "资料/$n.tmp" 2>/dev/null|grep -q '^Pages:';then mv "资料/$n.tmp" "资料/$n.pdf";fi
   fi
   if [ -s "资料/$n.pdf" ];then
    pdftotext -layout "资料/$n.pdf" "资料/$n.txt"
    sha256sum "资料/$n.pdf"
   fi
 ) &
done < "${1:-程序/资料登记.tsv}"
wait
