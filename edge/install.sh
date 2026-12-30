#!/bin/sh
# Install, update or remove the speaker edition. Run it on the speaker as root.
#
#   sh install.sh                     download the latest build and install it
#   sh install.sh ./xiaoai-bridge-edge       install a local binary
#   sh install.sh --new-login         create a new web password
#   sh install.sh --uninstall         restore the previous startup, keep settings
#   sh install.sh --uninstall --purge also delete settings
#
# VERSION=main (default) follows the main branch. VERSION=0.1.0 pins a release.
# Environment:
#   SOURCE=auto|gitee|github  where to download from, auto by default
#   VERSION                   see above
#   DOWNLOAD_URL              a mirror folder, instead of SOURCE
#   FORCE=1                   install on an untested speaker model
#   ALLOW_DOWNGRADE=1         replace a newer program with the latest build
set -eu
umask 077

VERSION=${VERSION:-main}
case $VERSION in
main) tag=edge-main ;;
*) tag=edge-v$VERSION ;;
esac
SOURCE=${SOURCE:-auto}
GITHUB_URL=${GITHUB_URL:-https://github.com/coderzc/open-xiaoai-bridge/releases/download}
# A copy kept up to date by a scheduled job. Much faster from mainland China.
GITEE_URL=${GITEE_URL:-https://gitee.com/coderzc/open-xiaoai-bridge/releases/download}
DOWNLOAD_URL=${DOWNLOAD_URL:-}
ASSET=xiaoai-bridge-edge-armv7
DIR=/data/xiaoai-bridge-edge
BOOT=/data/init.sh
START=$DIR/start.sh
BIN=$DIR/xiaoai-bridge-edge

say() { echo "==> $*"; }
fail() {
    echo "错误：$*" >&2
    exit 1
}

running() {
    for pid in $(pidof xiaoai-bridge-edge || true); do
        [ "$(readlink "/proc/$pid/exe" | sed 's/ (deleted)$//')" = "$BIN" ] && echo "$pid"
    done
    true
}
# The program without its audio process, which shares the same binary.
main_process() {
    for pid in $(running); do
        grep -q -- --aec-worker "/proc/$pid/cmdline" 2>/dev/null || echo "$pid"
    done
}
# The bridge binds 127.0.0.1:9093 (hex 2385) before starting the web UI.
# Only LISTEN sockets matter. An unrelated HTTP response is not proof of startup.
listener() {
    awk '$2 ~ /^(0100007F|00000000):2385$/ && $4 == "0A" { print $10 }' /proc/net/tcp
}
owner() {
    for pid in $(main_process); do
        for fd in /proc/"$pid"/fd/*; do
            if [ "$(readlink "$fd" 2>/dev/null)" = "socket:[$1]" ]; then
                echo "$pid"
                return 0
            fi
        done
    done
    return 1
}
check_listener() {
    socket=$(listener) || fail "无法检查本机端口 9093，已取消安装"
    [ -z "$socket" ] || owner "$socket" >/dev/null ||
        fail "端口 9093 被安装目录以外的程序占用。请先停止临时版本或重启音箱，再重新安装"
}
stop() {
    [ -n "$(running)" ] || return 0
    # Only the program. Ending its audio process at the same time makes it start
    # another one, and the guard takes care of that process anyway.
    pids=$(main_process)
    [ -z "$pids" ] || kill $pids 2>/dev/null || true
    # The barge-in guard gives the microphone back after the program exits.
    i=0
    while [ -n "$(main_process)" ] || [ -d /tmp/xiaoai-aec ]; do
        i=$((i + 1))
        [ $i -le 25 ] || break
        sleep 1
    done
    # Anything left over, such as an audio process without a parent.
    for signal in TERM KILL; do
        pids=$(running)
        [ -n "$pids" ] || return 0
        kill -$signal $pids 2>/dev/null || true
        sleep 2
    done
    [ -z "$(running)" ] && return 0
    start_bridge
    fail "旧进程没有退出，请重启音箱后再试"
}
stop_for_install() {
    stop
    if ! socket=$(listener) || [ -n "$socket" ]; then
        rm -f "$BIN.new"
        fail "端口 9093 未释放，未替换程序。请重启音箱后再试"
    fi
}
start() { sh "$BOOT" </dev/null >/dev/null 2>&1 & }
healthy() {
    i=0
    until socket=$(listener) && [ -n "$socket" ] &&
        pid=$(owner "$socket") &&
        code=$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:9093/) &&
        { [ "$code" = 200 ] || [ "$code" = 401 ]; } &&
        cmp -s "/proc/$pid/exe" "$1"; do
        i=$((i + 1))
        [ $i -le 20 ] || return 1
        sleep 1
    done
}
restore() {
    [ -n "$previous" ] || return 0
    rm -f "$BIN"
    cp "$previous" "$BIN"
    install_start
    start_bridge
}
# Older binaries ignore extra arguments to --version and print just the version.
install_start() {
    "$BIN" --version --start-script >"$tmp/start.sh" || return 1
    if ! grep -qx '#!/bin/sh' "$tmp/start.sh"; then
        inline_boot_script >"$tmp/start.sh"
    fi
    if [ -f "$START" ] && [ ! -L "$START" ] && cmp -s "$tmp/start.sh" "$START"; then
        return
    fi
    cp "$tmp/start.sh" "$START.tmp" &&
        chmod 700 "$START.tmp" &&
        mv "$START.tmp" "$START"
}

# Never replay unrelated boot commands when restarting the bridge.
start_bridge() {
    if [ -f "$START" ]; then
        sh "$START" </dev/null >/dev/null 2>&1 &
    else
        sh -c "$(inline_boot_script)" </dev/null >/dev/null 2>&1 &
    fi
}

boot_script() {
    cat <<'EOF'
#!/bin/sh
sh /data/xiaoai-bridge-edge/start.sh </dev/null >/dev/null 2>&1 &
EOF
}

# Preserve both historical templates verbatim for migration and uninstall.
inline_boot_script() {
    cat <<'EOF'
#!/bin/sh
# Started by /etc/rc.local. Written by the open-xiaoai-bridge installer.
umask 077
cd /data/xiaoai-bridge-edge || exit
for pid in $(pidof xiaoai-bridge-edge); do
    [ "$(readlink "/proc/$pid/exe")" = "$PWD/xiaoai-bridge-edge" ] || continue
    # A left over audio process is not the program.
    grep -q -- --aec-worker "/proc/$pid/cmdline" || exit 0
done
ulimit -c 0
exec ./xiaoai-bridge-edge </dev/null >/dev/null 2>&1
EOF
}

legacy_boot_script() {
    cat <<'EOF'
#!/bin/sh
# Started by /etc/rc.local. Written by the open-xiaoai-bridge installer.
umask 077
cd /data/xiaoai-bridge-edge || exit
for pid in $(pidof xiaoai-bridge-edge); do
    [ "$(readlink "/proc/$pid/exe")" = "$PWD/xiaoai-bridge-edge" ] && exit 0
done
ulimit -c 0
exec ./xiaoai-bridge-edge </dev/null >/dev/null 2>&1
EOF
}

boot_kind() {
    if [ -L "$BOOT" ]; then
        echo custom
    elif [ ! -f "$BOOT" ]; then
        echo missing
    elif boot_script | cmp -s "$BOOT" -; then
        echo current
    elif inline_boot_script | cmp -s "$BOOT" - || legacy_boot_script | cmp -s "$BOOT" -; then
        echo legacy
    else
        echo custom
    fi
}

install_boot() {
    if ! install_start; then
        rm -f "$START.tmp"
        restore
        fail "无法安装启动脚本，已取消升级"
    fi
    case $(boot_kind) in
    current)
        [ -x "$BOOT" ] || chmod 700 "$BOOT"
        return
        ;;
    custom)
        # A custom script can survive uninstall even when the binary is gone.
        if [ -n "$previous" ] || [ -L "$BOOT" ] || grep -Fq "$DIR" "$BOOT"; then
            grep -Fq "$START" "$BOOT" 2>/dev/null ||
                say "保留自定义的 ${BOOT}，请将原小爱桥启动命令改为 sh $START &"
            return
        fi
        backup_client
        ;;
    esac
    boot_script >"$BOOT.tmp"
    chmod 700 "$BOOT.tmp"
    mv "$BOOT.tmp" "$BOOT"
}

backup_client() {
    # Usually the open-xiaoai client. Both would answer the same command.
    [ -e "$DIR/init.client" ] || cp -p "$BOOT" "$DIR/init.client"
    say "原来的开机脚本已备份到 $DIR/init.client"
    for pid in $(pidof client || true); do
        case $(readlink "/proc/$pid/exe") in
        /data/open-xiaoai/*) kill "$pid" && say "已停止 open-xiaoai Client" ;;
        esac
    done
}

uninstall() {
    say "停止服务"
    stop
    case $(boot_kind) in
    current|legacy)
        backup=$DIR/init.client
        if [ -s "$backup" ]; then
            cp -p "$backup" "$BOOT.tmp"
            mv "$BOOT.tmp" "$BOOT"
            say "已恢复安装前的开机脚本"
            start
        else
            rm -f "$BOOT"
        fi
        ;;
    custom) say "保留自定义的 ${BOOT}，请手动移除小爱桥启动命令" ;;
    esac
    if [ "${1:-}" = --purge ]; then
        rm -rf "$DIR"
        say "已删除程序和全部设置"
    else
        rm -f "$BIN" "$START"
        say "已删除程序，设置保留在 $DIR"
    fi
    sync
}

login() {
    set -- $(cd "$DIR" && "$BIN" --new-login)
    [ $# = 2 ] || fail "无法生成登录密码"
    USERNAME=$1
    PASSWORD=$2
}

fetch() {
    # Give up on a stalled transfer instead of waiting forever.
    curl -fL --connect-timeout 15 --retry 2 --speed-limit 512 --speed-time 60 -sS -o "$2" "$1"
}
# GitHub's checksum decides which build is current. Gitee can lag behind, so a
# file from there is only taken when it matches, or when GitHub is unreachable.
download() {
    case $SOURCE in
    auto) sums="$GITHUB_URL $GITEE_URL" files="$GITEE_URL $GITHUB_URL" ;;
    github) sums=$GITHUB_URL files=$GITHUB_URL ;;
    gitee) sums=$GITEE_URL files=$GITEE_URL ;;
    *) fail "SOURCE 只能是 auto、gitee 或 github" ;;
    esac
    [ -z "$DOWNLOAD_URL" ] || { sums=mirror files=mirror; }
    found=
    for base in $sums; do
        url=$base/$tag
        [ "$base" != mirror ] || url=$DOWNLOAD_URL
        fetch "$url/$ASSET.sha256" "$tmp/$ASSET.sha256" && found=1 && break
    done
    [ -n "$found" ] || return 1
    for base in $files; do
        url=$base/$tag
        [ "$base" != mirror ] || url=$DOWNLOAD_URL
        case $url in
        *gitee*) say "从 Gitee 下载" ;;
        *github*) say "从 GitHub 下载，可能需要几分钟" ;;
        esac
        fetch "$url/$ASSET" "$tmp/$ASSET" || continue
        (cd "$tmp" && sha256sum -c "$ASSET.sha256" >/dev/null 2>&1) && return 0
        say "这个源上的文件不是最新版或已损坏"
    done
    return 1
}

[ "$(id -u)" = 0 ] || fail "请用 root 登录音箱后运行"
[ -d /data ] && [ -f /usr/share/mico/version ] || fail "这里不是小爱音箱。请先 SSH 登录音箱，再运行本脚本"

case ${1:-} in
--uninstall)
    uninstall "${2:-}"
    exit
    ;;
--new-login)
    [ -x "$BIN" ] || fail "还没有安装"
    login
    stop
    start_bridge
    echo "新的用户名：$USERNAME"
    echo "新的密码：  $PASSWORD"
    exit
    ;;
-*) fail "不认识的参数 $1" ;;
esac

model=$(sed -n "s/.*option HARDWARE '\(.*\)'.*/\1/p" /usr/share/mico/version)
rom=$(sed -n "s/.*option ROM '\(.*\)'.*/\1/p" /usr/share/mico/version)
say "机型 ${model:-未知}，固件 ${rom:-未知}"
if [ "$model" != LX06 ] && [ "${FORCE:-}" != 1 ]; then
    fail "目前只在 LX06 上验证过。愿意试用的话，加上 FORCE=1 重新运行，并欢迎反馈结果"
fi
grep -q "$BOOT" /etc/rc.local || fail "固件开机时不会执行 ${BOOT}，请先按 open-xiaoai 的教程刷机"
command -v ubus >/dev/null || fail "找不到 ubus，这个固件不支持"

check_listener
tmp=/tmp/xiaoai-bridge-edge-install
rm -rf "$tmp"
mkdir "$tmp"
trap 'rm -rf "$tmp"' EXIT
if [ -n "${1:-}" ]; then
    [ -f "$1" ] || fail "找不到文件 $1"
    cp "$1" "$tmp/$ASSET"
else
    say "下载 $VERSION"
    hint=
    [ "$SOURCE" = auto ] || hint="可以改用自动选择（SOURCE=auto）。"
    download || fail "下载失败。${hint}也可以在电脑上下载 $ASSET，传到音箱后运行：sh install.sh ./$ASSET"
fi
chmod 700 "$tmp/$ASSET"
# "name time". Builds from before the time was recorded print only the name.
about=$("$tmp/$ASSET" --version) || fail "程序无法在这台音箱上运行"
new=${about%% *}
# Following main never goes backwards. A local file or a pinned version is a choice.
if [ -z "${1:-}" ] && [ "$VERSION" = main ] && [ "${ALLOW_DOWNGRADE:-}" != 1 ] && [ -x "$BIN" ]; then
    current=$("$BIN" --version)
    was=${current#* }
    time=${about#* }
    [ "$was" != "$current" ] || was=0
    [ "$time" != "$about" ] || time=0
    if [ "$was" -gt "$time" ]; then
        fail "下载源上的版本 $new 比当前的 ${current%% *} 旧，已取消。确实要换成它，加上 ALLOW_DOWNGRADE=1"
    fi
fi

mkdir -p "$DIR"
chmod 700 "$DIR"
size=$(($(wc -c <"$tmp/$ASSET") / 1024 + 512))
free=$(df -k /data | awk 'END { print $(NF - 2) }')
old=0
[ ! -f "$BIN" ] || old=$(($(wc -c <"$BIN") / 1024))
[ $((free + old)) -gt "$size" ] || fail "/data 空间不足，需要 ${size} KB，剩余 ${free} KB"

say "安装 $new"
previous=
if [ -f "$BIN" ]; then
    cp "$BIN" "$tmp/old"
    previous=$tmp/old
fi
if [ "$free" -gt "$size" ]; then
    cp "$tmp/$ASSET" "$BIN.new" && cmp -s "$tmp/$ASSET" "$BIN.new" || {
        rm -f "$BIN.new"
        fail "写入 /data 失败"
    }
    stop_for_install
    mv "$BIN.new" "$BIN"
else
    # No room for two copies on /data. The old one stays in memory.
    stop_for_install
    rm -f "$BIN"
    sync
    if ! cp "$tmp/$ASSET" "$BIN" || ! cmp -s "$tmp/$ASSET" "$BIN"; then
        restore
        fail "写入 /data 失败，已换回旧版"
    fi
fi
install_boot
USERNAME=
[ -s "$DIR/lan.json" ] || login
sync
start_bridge

if ! healthy "$tmp/$ASSET"; then
    if [ -n "$previous" ]; then
        stop
        restore
        healthy "$previous" && fail "新版本启动验证失败，已换回旧版"
    fi
    fail "服务没有启动，请在音箱上运行 cd $DIR && ./xiaoai-bridge-edge 查看原因"
fi
ip=$(ip route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p')
echo
echo "安装完成：$new"
echo "  网页    http://${ip:-音箱IP}:9080/"
if [ -n "$USERNAME" ]; then
    echo "  用户名  $USERNAME"
    echo "  密码    $PASSWORD"
    echo
    echo "密码只显示这一次。登录后可以在「设备 → 登录与令牌」里修改。"
else
    echo "  用户名和密码保持不变"
fi
