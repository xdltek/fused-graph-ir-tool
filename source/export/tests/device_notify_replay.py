#!/usr/bin/env python3
"""Explicit device test: transfer + HOST_NOTIFY IR, event borrowing and multi-frame D2H.

This fixture is constructed independently of the server exporter, so it can also
exercise replay on a server whose exporter has not yet retained event flags.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--runner', required=True, type=pathlib.Path)
args = parser.parse_args()
root = pathlib.Path(tempfile.mkdtemp(prefix='fgt-notify-'))
try:
    stage = root / 'fused' / 'stage0'
    stage.mkdir(parents=True)
    inputs = []
    for i, value in enumerate([17, 193, 41, 255]):
        p = root / f'input{i}.bin'
        p.write_bytes(bytes([value]) * 64)
        inputs.append(p.name)
    config = {
        'schema_version': 1, 'name': 'notify_replay',
        'graph': {'inputs': [{'name': 'x', 'dtype': 'uint8', 'shape': [64]}],
                  'nodes': [{'id': 'copy', 'kind': 'op', 'op': 'Identity',
                             'inputs': {'input': '$input.x'}}],
                  'outputs': [{'name': 'y', 'source': 'copy.output', 'transfer': {'d2h': 'early'}}]},
        'validation': {'inputs': {'x': inputs}, 'warmup': 2, 'iterations': 20}}
    (root / 'resolved.yaml').write_text(json.dumps(config))
    tensors = [{'name': name, 'role': role, 'memory_ref': memory, 'memory_offset': 0,
                'bytes': 64, 'dtype': 'u8', 'dims': [64], 'layout': 'linear',
                'persist': {'path': name + '.bin', 'offset': 0, 'bytes': 64}}
               for name, role, memory in [('x', 'input', 'input_ddr'), ('y', 'output', 'output_ddr')]]
    for tensor in tensors:
        (stage / tensor['persist']['path']).write_bytes(bytes([17]) * 64)
    endpoint = lambda memory: {'memory_ref': memory, 'offset': 0, 'pitch': 1, 'height': 1}
    ir = {'ir_version': '1.3', 'format': 'rpp.graph.ir', 'modules': [],
          'memory': {k: {'type': 'ddr', 'size': 64} for k in ['input_ddr', 'output_ddr']},
          'graphs': [{'graph_id': 'notify_fixture', 'flags': 0, 'memory': {}, 'tensors': tensors,
                      'events': {'notify': {'flags': 4, 'scope': 'graph'}},
                      'streams': {'stream0': [
                          {'id': 'copy', 'type': 'transfer', 'params': {
                              'src': endpoint('input_ddr'), 'dst': endpoint('output_ddr'),
                              'extent': {'width': 64, 'height': 1, 'depth': 1, 'batch': 1}}},
                          {'id': 'record', 'type': 'event_record', 'params': {'event_ref': 'notify'}}]}}]}
    (stage / 'ir_rpp_graph.json').write_text(json.dumps(ir))
    description = {'directory': 'fused/stage0', 'ir': 'ir_rpp_graph.json',
                   'notifications': {'copy.output': 'notify'},
                   'bindings': [{'port': port, 'name': name, 'input': is_input,
                                 'dtype': 'uint8', 'shape': [64], 'bytes': 64, 'layout': 0}
                                for port, name, is_input in [('$input.x', 'x', True), ('copy.output', 'y', False)]]}
    def checksum(path):
        h = 14695981039346656037
        for byte in path.read_bytes():
            h = ((h ^ byte) * 1099511628211) & ((1 << 64) - 1)
        return f'{h:016x}'
    files = [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size, 'fnv1a64': checksum(p)}
             for p in root.rglob('*') if p.is_file()]
    manifest = {'schema_version': 1, 'complete': True, 'config': 'resolved.yaml',
                'variants': {'fused': [description]}, 'files': files}
    (root / 'manifest.yaml').write_text(json.dumps(manifest))
    subprocess.run([str(args.runner.resolve()), '--package', str(root), '--timeout', '30'], check=True)
    for i, file in enumerate(inputs):
        output = root / 'reports' / 'fused-ir' / f'frame{i}' / 'y.bin'
        if output.read_bytes() != (root / file).read_bytes():
            raise AssertionError(f'stale/corrupt output for frame {i}')
    print('HOST_NOTIFY replay: 4 distinct frames, borrowed DDR/event handles, reset/gate and D2H passed.')
except Exception:
    print(f'Failure artifacts retained in {root}')
    raise
else:
    shutil.rmtree(root)
