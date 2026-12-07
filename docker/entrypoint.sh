#!/bin/sh
set -eu

# Ensure a writable HOME directory even when invoked with an arbitrary --user UID:GID
if [ -z "${HOME:-}" ] || [ ! -w "${HOME:-}" ]; then
    export HOME=/tmp
fi

run_with_xvfb() {
    if [ "${TEXTURANG_NO_XVFB:-0}" = "1" ] || [ -n "${DISPLAY:-}" ]; then
        exec "$@"
    fi
    exec xvfb-run \
        --auto-servernum \
        --server-args="-screen 0 1280x720x24 -ac +extension GLX +render -noreset" \
        "$@"
}

# Default invocation: no args or CLI flags (e.g. --project /work/foo.txproj --output-dir /output)
if [ "$#" -eq 0 ] || [ "${1#-}" != "$1" ]; then
    has_headless=0
    for arg in "$@"; do
        case "$arg" in
            --headless|--headless=*)
                has_headless=1
                break
                ;;
        esac
    done

    if [ "$has_headless" -eq 1 ]; then
        run_with_xvfb python /app/main.py "$@"
    else
        run_with_xvfb python /app/main.py --headless "$@"
    fi
fi

# Wrap explicit Python commands (e.g. unit tests or scripts) with Xvfb so ModernGL works headlessly
case "$1" in
    python|python3|/usr/local/bin/python|/usr/local/bin/python3)
        run_with_xvfb "$@"
        ;;
    *)
        exec "$@"
        ;;
esac
