#!/bin/sh
set -e
# Join whatever groups own the mounted GPU nodes so /dev/kfd and /dev/dri work
# on any host (no RENDER_GID/VIDEO_GID needed), then drop to the app user.
for dev in /dev/kfd /dev/dri/render*; do
    [ -e "$dev" ] || continue
    gid=$(stat -c %g "$dev")
    grp=$(getent group "$gid" | cut -d: -f1)
    [ -n "$grp" ] || {
        grp="gpu$gid"
        groupadd -g "$gid" "$grp"
    }
    usermod -aG "$grp" voicebox
done
# Docker creates missing mount folders as root, and the app user could then
# neither download models nor save audio.
for dir in /app/data /app/data/generations /home/voicebox/.cache /home/voicebox/.cache/huggingface; do
    [ -d "$dir" ] || continue
    gosu voicebox test -w "$dir" || chown voicebox:voicebox "$dir" ||
        echo "warning: the voicebox user can't write to $dir" >&2
done
exec gosu voicebox "$@"
