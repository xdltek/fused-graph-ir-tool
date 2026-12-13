#!/usr/bin/env bash
# Build each tool independently. Optionally create checked archives in dist/archives/.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"
case "${1:-all}" in
  all) roles=(export run) ;;
  export|run) roles=("$1") ;;
  *) echo "Usage: source/package.sh [export|run|all]" >&2; exit 2 ;;
esac
./source/build.sh "${1:-all}"
mkdir -p .work/packages dist/archives
stage=$(mktemp -d "$root/.work/packages/release.XXXXXXXX")
archives=()
for role in "${roles[@]}"; do
    build="$root/.work/build/$role"
    (cd "$build" && cpack -B "$stage/$role")
    files=("$stage/$role"/graphir-"$role"-*.tar.gz)
    [[ ${#files[@]} == 1 && -f "${files[0]}" ]]
    archive=${files[0]}
    (cd "$stage/$role" && sha256sum -c *.sha256)
    mkdir "$stage/$role/check"
    tar -xzf "$archive" -C "$stage/$role/check" --strip-components=1
    (
        cd "$stage/$role/check"
        ./graphir-"$role" --help >/dev/null
        if [[ $role == export ]]; then
            expected=(README.md SUPPORTED_MODELS.md graphir-export requirements.txt libexec/{cpu_reference.py,fused-graph-tool,libaeos_module_intercept.so,prepare_model.py,run-fused-graph-tool.sh,test640.png,verify_graph.py})
        else
            expected=(LICENSE.stb_image README.md graphir-run)
        fi
        diff -u <(printf '%s\n' "${expected[@]}" | sort) <(find . ! -type d -printf '%P\n' | sort)
        if grep -raEl '/home/|192[.]168[.]|git@|ssh://' .; then
            echo "Unexpected local path in package" >&2
            exit 1
        fi
    )
    archives+=("$archive")
done
for archive in "${archives[@]}"; do
    cp "$archive" "dist/archives/${archive##*/}"
done
(cd dist/archives && sha256sum graphir-*.tar.gz > "$stage/SHA256SUMS" && mv "$stage/SHA256SUMS" SHA256SUMS)
printf 'Release files: %s/dist/archives/\n' "$root"
