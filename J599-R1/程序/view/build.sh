#!/bin/bash
source "$(dirname "$0")/../env.sh"
export NODE_PATH="${J599_NODE_MODULES:-/tmp/kcg-review.mNP5f2a8/work/close/render/node_modules}"
"$NODE_PATH/.bin/esbuild" 程序/view/inspect.js --bundle --minify --legal-comments=inline --outfile=构建/view.js
cp "$NODE_PATH/three/LICENSE" 视图/three-license.txt
"$T" 程序/view/build.py
