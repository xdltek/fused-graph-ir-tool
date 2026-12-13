#!/usr/bin/env python3
"""Convert a static YOLO11-seg ONNX to GraphIR and check replay on the device."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
INSTALLED = (HERE / 'libexec').is_dir()
HELPERS = HERE / 'libexec' if INSTALLED else HERE
SAMPLE = HELPERS / 'test640.png' if INSTALLED else HERE.parent / 'assets/test640.png'


def check_replay(package):
    """Compare valid NMS pairs only. The unused index buffer is unspecified."""
    reports = package / 'reports'
    timing = json.loads((reports / 'fused-ir-timing.json').read_text())
    checks = timing['repeatability']
    if not checks or not all(check['pass'] for check in checks):
        raise ValueError('Replay repeatability failed')
    reference = package / 'fused/reference'
    replay = reports / 'fused-ir/frame0'
    for name in ('count', 'indices', 'boxes', 'prediction', 'prototype'):
        expected = (reference / (name + '.bin')).read_bytes()
        actual = (replay / (name + '.bin')).read_bytes()
        if name == 'count':
            count = int.from_bytes(expected, 'little', signed=True)
            if len(expected) != 4 or not 0 <= count <= 512:
                raise ValueError('Invalid NMS count')
        if name == 'indices':
            if len(actual) != len(expected) or len(expected) < count * 8:
                raise ValueError('Invalid NMS indices')
            expected, actual = expected[:count * 8], actual[:count * 8]
        if expected != actual:
            raise ValueError('Export and replay differ for ' + name)


def publish_graph(package, destination):
    """Only expose a runnable directory once all checks and copies are complete."""
    fused = package / 'fused'
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.publish-') as staging:
        bundle = Path(staging) / 'deploy'
        bundle.mkdir()
        shutil.copyfile(fused / 'run.txt', bundle / 'run.txt')
        shutil.copytree(fused / 'stage0', bundle / 'stage0')
        bundle.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-m', '--model', type=Path, required=True, help='FP32 ONNX, 1x3x640x640')
    parser.add_argument('-o', '--output', type=Path, required=True, help='New directory for deploy/ and validation/')
    parser.add_argument('--image', type=Path, default=SAMPLE,
                        help='640x640 JPEG or PNG (default: bundled sample)')
    parser.add_argument('--verify', action='store_true',
                        help='Also export staged IR, compare four paths and check CPU boxes and masks')
    if not INSTALLED:
        parser.add_argument('--build-dir', type=Path, required=True, help='CMake build directory')
    args = parser.parse_args()
    model, image, destination = (p.resolve() for p in (args.model, args.image, args.output))
    binaries = HELPERS if INSTALLED else args.build_dir.resolve()
    tool = binaries / 'fused-graph-tool'
    launcher = binaries / 'run-fused-graph-tool.sh'
    if not launcher.is_file():
        launcher = binaries / 'scripts/run-fused-graph-tool.sh'
    for path in (model, image, tool, launcher):
        if not path.is_file():
            parser.error('Missing file: ' + str(path))
    if destination.exists():
        parser.error('Choose a new output directory: ' + str(destination))
    try:
        import cv2
    except ImportError as exc:
        parser.error(f'{exc}. Install dependencies with python3 -m pip install -r requirements.txt')
    frame = cv2.imread(str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if frame is None or frame.shape[:2] != (640, 640) or image.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
        parser.error('Expected a readable 640x640 JPEG or PNG')
    deploy = destination / 'deploy'
    output = destination / 'validation'
    destination.mkdir(parents=True)
    output.mkdir()
    package = output / 'graph'
    prepared = output / 'model.rpprt.onnx'
    summary = {'model': model.name, 'verify': args.verify, 'pass': False, 'steps': {}}

    def run(label, *command, allowed=(0,)):
        print(label + ' ...', flush=True)
        log = output / (label + '.log')
        with log.open('w') as stream:
            code = subprocess.run(list(map(str, command)), cwd=work, stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        summary['steps'][label] = code
        if code not in allowed:
            tail = log.read_text(errors='replace').splitlines()[-4:]
            raise RuntimeError(f'{label} failed. See {log}\n' + '\n'.join(tail))
        return code

    try:
        with tempfile.TemporaryDirectory(prefix='fgt-') as work:
            run('prepare', sys.executable, '-B', HELPERS / 'prepare_model.py', '--source', model,
                '--output', prepared, '--image', image)
            run('export', launcher, '--module-intercept', '--module-cache-dir', work, '--',
                tool, 'export', '--model', prepared, '--preset', 'yolo_seg', '--image', image,
                '--package', package, '--variants', 'all' if args.verify else 'fused')
            run('inspect', tool, 'inspect', '--package', package)
            options = ('--package', package, '--warmup', 2, '--iterations', 20)
            run('replay', tool, 'run', '--variant', 'fused-ir', *options)
            check_replay(package)
            if args.verify:
                strict = run('compare', tool, 'compare', *options, allowed=(0, 2))
                cpu = run('segmentation', sys.executable, '-B', HELPERS / 'verify_segmentation.py',
                          '--package', package, '--model', model, '--image', image,
                          '--require-nonempty', allowed=(0, 1))
                if strict or cpu:
                    raise ValueError(f'Comparison failed. Check {package / "reports"} and {output / "segmentation.log"}')
        publish_graph(package, deploy)
        summary['pass'] = True
        print('GraphIR ready:', deploy)
        print('Copy only this deploy/ directory to the machine running graphir-run.')
        return 0
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        summary['error'] = str(error)
        print(error, file=sys.stderr)
        return 1
    finally:
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    sys.exit(main())
