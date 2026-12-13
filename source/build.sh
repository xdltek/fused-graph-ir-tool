#!/usr/bin/env bash
# Build, test and install the selected tools for direct use.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"
case "${1:-all}" in
  all) roles=(export run) ;;
  export|run) roles=("$1") ;;
  *) echo "Usage: source/build.sh [export|run|all]" >&2; exit 2 ;;
esac
for role in "${roles[@]}"; do
    build="$root/.work/build/$role"
    if [[ $role == export ]]; then
        optional_test="-DFGT_TEST_MODEL=${FGT_TEST_MODEL:-}"
    else
        optional_test="-DGRAPHIR_TEST_VARIANT=${GRAPHIR_TEST_VARIANT:-}"
    fi
    cmake -S "source/$role" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
        -DRPP_DRIVER_ROOT="${RPP_DRIVER_ROOT:-/usr/local/rpp}" "$optional_test"
    cmake --build "$build" --parallel "${JOBS:-4}"
    (cd "$build" && ctest --output-on-failure)
    cmake --install "$build" --strip --prefix "$root/dist/$role"
    "$root/dist/$role/graphir-$role" --help >/dev/null
    printf 'Ready: %s/dist/%s/graphir-%s\n' "$root" "$role" "$role"
done
