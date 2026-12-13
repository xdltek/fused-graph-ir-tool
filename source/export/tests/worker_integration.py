#!/usr/bin/env python3
"""Exercise the production CLI supervisor with a host-only runtime stub."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument('--program', type=Path, required=True)
args = parser.parse_args()
with tempfile.TemporaryDirectory(prefix='fgt-worker-') as temporary:
    root = Path(temporary)
    binary = root / 'renamed worker with spaces'
    binary.symlink_to(args.program.resolve())
    for mode in ('normal', 'exit2', 'error', 'signal', 'timeout'):
        config = root / (mode + ' config.yaml')
        config.write_text("""schema_version: 1
name: %s
graph:
  inputs: [{name: x, dtype: bf16, shape: [2]}]
  nodes: [{id: identity, kind: op, op: Identity, inputs: {input: '$input.x'}}]
  outputs: [{name: y, source: identity.output}]
validation: {warmup: 3, iterations: 7}
""" % mode)
        package = root / (mode + ' package')
        command = [str(binary), 'export', '--config', str(config), '--package', package.name if mode == 'normal' else str(package),
                   '--variants', 'fused', '--timeout', '1' if mode == 'timeout' else '5']
        start = time.monotonic()
        process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        parent_pid = process.pid
        stdout, stderr = process.communicate(timeout=10)
        elapsed = time.monotonic() - start
        log = Path(str(package) + '.export.log').read_text()
        assert 'worker stderr' in log, (mode, log, stderr)
        assert 'worker stderr' not in stderr, (mode, stderr)
        marker = Path(str(package) + '.cleanup')
        if mode in ('normal', 'exit2'):
            result = json.loads(stdout)
            assert result['loaded_pid'] == result['worker_pid'] != parent_pid, result
            assert result['command'] == 'export' and result['selection'] == 'fused', result
            assert root / result['package'] == package and result['config'] == str(config), result
            assert result['warmup'] == 3 and result['iterations'] == 7, result
            assert process.returncode == (0 if mode == 'normal' else 2), stderr
            assert marker.is_file(), 'runtime scope cleanup was skipped'
        else:
            assert process.returncode == 1, (mode, stderr, log)
            diagnostics = json.loads(Path(str(package) + '.export.diagnostics.json').read_text())
            if mode == 'error':
                assert diagnostics['phase'] == 'test' and 'requested worker failure' in log, diagnostics
                assert marker.is_file(), 'exception skipped runtime scope cleanup'
            elif mode == 'signal':
                assert 'Worker terminated by signal' in diagnostics['message'], diagnostics
            else:
                assert 'BUILD_OR_EXECUTION_TIMEOUT' in diagnostics['message'], diagnostics
                assert 1 <= elapsed < 5, elapsed
                pid = int(log.split('worker stderr ')[1].split()[0])
                assert not Path('/proc/%d' % pid).exists(), 'timed-out worker was not reaped'
print('Worker exec identity, argv, renamed paths, stderr, scope cleanup, failures, signals and timeout PASS')
