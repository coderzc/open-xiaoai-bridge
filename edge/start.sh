#!/bin/sh
# Managed by the installer. Put custom commands in /data/init.sh.
umask 077
cd /data/xiaoai-bridge-edge || exit
for pid in $(pidof xiaoai-bridge-edge); do
    [ "$(readlink "/proc/$pid/exe")" = "$PWD/xiaoai-bridge-edge" ] || continue
    # A left over audio process is not the program.
    grep -q -- --aec-worker "/proc/$pid/cmdline" || exit 0
done
ulimit -c 0
exec ./xiaoai-bridge-edge </dev/null >/dev/null 2>&1
