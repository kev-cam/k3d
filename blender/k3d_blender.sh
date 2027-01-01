#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# k3d_blender.sh TOOL ARGS...    run one of the tools in this folder inside Blender, with no display.
#
#   k3d_blender.sh scene  --event EVENT.json --solve DIR --room ROOM.ply -o SCENE.blend
#   k3d_blender.sh render --blend SCENE.blend --path SHOT.json -o OUT
#   k3d_blender.sh export --blend SCENE.blend --list
#
# Blender is taken from $K3D_BLENDER, /opt/k3d/blender/blender, or the PATH.
# The GPU is used only with "--device gpu" (or cuda, auto). Where the GPU is shared, put the
# machine's GPU queue in front:  k3d-gpu blender/k3d_blender.sh render ... --device gpu
# With "--engine eevee" or "--engine workbench" and "--device gpu" under WSL 2, the GPU is reached
# through Mesa's D3D12 driver; without it Blender draws these on the CPU, 20 to 40 times slower.
here=$(cd "$(dirname "$0")" && pwd)
tool=$1
shift
case "$tool" in
  scene|render|export) ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
b=${K3D_BLENDER:-}
[ -x "$b" ] || b=/opt/k3d/blender/blender
[ -x "$b" ] || b=$(command -v blender)
[ -x "$b" ] || { echo "k3d_blender.sh: Blender not found (set K3D_BLENDER)" >&2; exit 1; }
flags=()
gpu=no
case " $* " in *" --device gpu "*|*" --device cuda "*|*" --device auto "*) gpu=yes ;; esac
case " $* " in
  *" --engine eevee "*|*" --engine workbench "*)
    if [ $gpu = yes ] && [ -e /dev/dxg ]; then                 # WSL 2
      export GALLIUM_DRIVER=d3d12 MESA_LOADER_DRIVER_OVERRIDE=d3d12
      flags=(--gpu-backend opengl)
    fi ;;
esac
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
exec "$b" -b --factory-startup "${flags[@]}" -P "$here/k3d_$tool.py" -- "$@"
