#!/usr/bin/env python3
"""Convert a static 640x640 ONNX image model to GraphIR and check replay on the device."""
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


def check_replay(package, task):
    """Compare valid NMS pairs only. The unused index buffer is unspecified."""
    reports = package / 'reports'
    timing = json.loads((reports / 'fused-ir-timing.json').read_text())
    checks = timing['repeatability']
    if not checks or not all(check['pass'] for check in checks):
        raise ValueError('Replay repeatability failed')
    reference = package / 'fused/reference'
    replay = reports / 'fused-ir/frame0'
    limit = 512 if task == 'segmentation' else 200
    outputs = ['count', 'indices', 'boxes', 'prediction']
    if task == 'segmentation':
        outputs.append('prototype')
    elif task == 'raw':
        outputs = ['output_0']
    for name in outputs:
        expected = (reference / (name + '.bin')).read_bytes()
        actual = (replay / (name + '.bin')).read_bytes()
        if name == 'count':
            count = int.from_bytes(expected, 'little', signed=True)
            if len(expected) != 4 or not 0 <= count <= limit:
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
        with (fused / 'run.txt').open() as index_file:
            header = index_file.readline().split()
        if len(header) != 3 or header[:2] != ['graphir-run', '1'] or int(header[2]) < 1:
            raise ValueError('Invalid graph stage count')
        for index in range(int(header[2])):
            stage = f'stage{index}'
            shutil.copytree(fused / stage, bundle / stage)
        bundle.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-m', '--model', type=Path, required=True, help='FP32 ONNX, 1x3x640x640')
    parser.add_argument('-o', '--output', type=Path, required=True, help='New directory for deploy/ and validation/')
    parser.add_argument('--image', type=Path, default=SAMPLE,
                        help='640x640 JPEG or PNG (default: bundled sample)')
    parser.add_argument('--raw', action='store_true',
                        help='Export a single raw FP32 output without detector postprocessing')
    parser.add_argument('--verify', action='store_true',
                        help='Compare device paths and verify outputs against CPU ONNX')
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
                '--output', prepared, '--image', image, *(['--raw'] if args.raw else []))
            interface = json.loads(prepared.with_suffix('.validation.json').read_text())['interface']
            summary['interface'] = interface
            task = 'detection' if interface.startswith('detection_') else interface
            preset = {'segmentation': 'yolo_seg', 'detection': 'yolo_detect', 'raw': 'onnx'}[task]
            print(f'Model interface: {interface}', flush=True)

            def export_graph(selected):
                run('export', launcher, '--module-intercept', '--module-cache-dir', work, '--',
                    tool, 'export', '--model', prepared, '--preset', selected, '--image', image,
                    '--package', package, '--variants', 'all' if args.verify else 'fused')

            try:
                export_graph(preset)
            except RuntimeError:
                log = output / 'graph.export.log'
                if task != 'detection' or not log.is_file() or package.exists():
                    raise
                with log.open(errors='replace') as stream:
                    if not any('memory allocation failed' in line.lower() for line in stream):
                        raise
                print('Insufficient SRAM for full fusion. Retrying with staged detection.', flush=True)
                summary['steps']['full_fusion_attempt'] = summary['steps'].pop('export')
                for path in output.glob('graph.export.*'):
                    path.rename(output / ('full_fusion.' + path.name))
                (output / 'export.log').rename(output / 'full_fusion.export.log')
                preset = 'yolo_detect_staged'
                export_graph(preset)
            summary['preset'] = preset
            run('inspect', tool, 'inspect', '--package', package)
            saved_input = package / 'fused/stage0/input__input_images.bin'
            if saved_input.read_bytes() != frame[:, :, ::-1].transpose(2, 0, 1).tobytes():
                raise ValueError('Graph input differs from the selected image. Try a 640x640 RGB PNG.')
            options = ('--package', package, '--warmup', 2, '--iterations', 20)
            run('replay', tool, 'run', '--variant', 'fused-ir', *options)
            check_replay(package, task)
            if args.verify:
                summary['verification'] = 'FAIL'
                strict = run('compare', tool, 'compare', *options, allowed=(0, 2))
                cpu = run(task, sys.executable, '-B', HELPERS / 'verify_graph.py', '--task', task,
                          '--package', package, '--model', model, '--image', image,
                          '--require-nonempty', allowed=(0, 1))
                report = package / 'reports' / task / 'summary.json'
                if strict:
                    raise ValueError(f'Graph comparison failed. See {package / "reports/correctness.json"}')
                if cpu or not report.is_file():
                    detail = report if report.is_file() else output / (task + '.log')
                    raise ValueError(f'CPU {task} comparison failed. See {detail}')
                check = json.loads(report.read_text())
                if not check['pass'] or check['status'] not in ('PASS', 'PASS_WITH_WARNING'):
                    raise ValueError(f'Invalid verification result. See {report}')
                summary['verification'] = check['status']
                if check['status'] == 'PASS_WITH_WARNING':
                    print('WARNING: matched pre-NMS candidates crossed the score threshold. '
                          f'Final detection counts differ. See {report}', file=sys.stderr)
        publish_graph(package, deploy)
        summary['pass'] = True
        print('GraphIR ready:', deploy)
        print('Use this directory with graphir-run --package.')
        return 0
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        summary['error'] = str(error)
        print(error, file=sys.stderr)
        return 1
    finally:
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    sys.exit(main())
