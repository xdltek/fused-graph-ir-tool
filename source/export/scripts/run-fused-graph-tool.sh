#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: run-fused-graph-tool.sh [OPTIONS] -- COMMAND [ARGUMENTS...]

  --module-intercept       Convert supported memory module loads to named files.
                           Disabled by default; the tool command selects export/run.
  --module-cache-dir DIR   Parent directory for a private cache (default: TMPDIR or /tmp).
  -h, --help              Show this help.

The command, its arguments, and the current working directory are preserved.
Example: libexec/run-fused-graph-tool.sh --module-intercept -- \
         libexec/fused-graph-tool export --config network.yaml
Use AEOS_MODULE_INTERCEPT_LIBRARY to select a nonstandard interception library.
The cache remains after exit; remove the printed directory after export completes.
USAGE
}

die() { printf 'run-fused-graph-tool: %s\n' "$*" >&2; exit 2; }

intercept=0
cache_parent=''
cache_requested=0
while (($#)); do
    case "$1" in
        --module-intercept) intercept=1; shift ;;
        --module-cache-dir)
            (($# >= 2)) || die '--module-cache-dir requires a directory'
            [[ -n "$2" ]] || die '--module-cache-dir requires a nonempty directory'
            cache_parent=$2; cache_requested=1; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        *) die "unknown option: $1 (place the command after --)" ;;
    esac
done
(($#)) || die 'a command is required after --'
(( !cache_requested || intercept )) || die '--module-cache-dir requires --module-intercept'

# Both controls default to off, even if inherited from a previous shell run.
export AEOS_FUSED_EXPORT_IR=$intercept
export AEOS_MODULE_INTERCEPT=$intercept
if ((intercept)); then
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    library=${AEOS_MODULE_INTERCEPT_LIBRARY:-}
    if [[ -z "$library" ]]; then
        for candidate in \
            "$script_dir/libaeos_module_intercept.so" \
            "$script_dir/../commons/aeos-plugin-utils/libaeos_module_intercept.so" \
            "$script_dir/../build/commons/aeos-plugin-utils/libaeos_module_intercept.so" \
            "$script_dir/../libaeos_module_intercept.so" \
            "$script_dir/../lib/libaeos_module_intercept.so" \
            /usr/local/rpp/lib/libaeos_module_intercept.so; do
            if [[ -f "$candidate" && -r "$candidate" ]]; then library=$candidate; break; fi
        done
    fi
    [[ -n "$library" && -f "$library" && -r "$library" ]] ||
        die 'interception library not found; build/install aeos_module_intercept or set AEOS_MODULE_INTERCEPT_LIBRARY'
    library=$(realpath -- "$library")
    [[ "$library" != *[[:space:]:]* ]] || die 'LD_PRELOAD library paths cannot contain whitespace or colons'
    cache_parent=${cache_parent:-${TMPDIR:-/tmp}}
    mkdir -p -- "$cache_parent"
    cache_parent=$(cd -- "$cache_parent" && pwd -P)
    export AEOS_MODULE_CACHE_DIR
    AEOS_MODULE_CACHE_DIR=$(mktemp -d -- "$cache_parent/fused-graph-ir.XXXXXXXX")
    export LD_PRELOAD="$library${LD_PRELOAD:+:$LD_PRELOAD}"
    printf '[aeos-module-intercept] enabled library=%s cache=%s\n' "$library" "$AEOS_MODULE_CACHE_DIR" >&2
fi
exec -- "$@"
