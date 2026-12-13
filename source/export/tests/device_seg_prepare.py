#!/usr/bin/env python3
"""Device regression for parameterized FP32 segmentation preparation and IR replay."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
import yaml

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--tool', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
results = []
for anchors, classes, masks, threshold in [(8400, 80, 32, .25), (353, 7, 5, .4)]:
    folder = a.output / str(anchors)
    folder.mkdir()
    values = np.arange((4 + classes + masks) * anchors, dtype=np.float32).reshape(-1, anchors)
    values[:4] /= 1000
    values[4:] = (values[4:] % 101) / 100
    values[4, :3] = np.array([threshold - .0001, threshold, threshold + .0001], np.float32)
    values.tofile(folder / 'input.bin')
    config = {'schema_version': 1, 'graph': {
        'inputs': [{'name': 'prediction', 'dtype': 'float32', 'shape': list(values.shape)}],
        'nodes': [{'id': 'pre', 'kind': 'plugin', 'creator': 'SegNMSPrepare',
                   'inputs': {'input': '$input.prediction'},
                   'params': {'anchors': anchors, 'classes': classes, 'mask_channels': masks,
                              'score_threshold': threshold}}],
        'outputs': [{'name': name, 'source': 'pre.' + name} for name in ['boxes', 'scores']]},
        'validation': {'inputs': {'prediction': str(folder / 'input.bin')},
                       'warmup': 1, 'iterations': 2}}
    file = folder / 'config.yaml'
    file.write_text(yaml.safe_dump(config))
    commands = [
        [str(a.tool), 'export', '--config', str(file), '--package', str(folder/'graph'), '--variants', 'all'],
        [str(a.tool), 'compare', '--package', str(folder/'graph'), '--warmup', '1', '--iterations', '2']]
    for i, command in enumerate(commands):
        with (folder / f'command{i}.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    expected_scores = values[4:4+classes].T.copy()
    expected_scores[expected_scores < np.float32(threshold)] = 0
    for variant in ['fused-native', 'fused-ir', 'baseline-native', 'baseline-ir']:
        outputs = folder / 'graph/reports' / variant / 'frame0'
        boxes = np.fromfile(outputs/'boxes.bin', np.float32).reshape(anchors, 4)
        scores = np.fromfile(outputs/'scores.bin', np.float32).reshape(anchors, classes)
        np.testing.assert_array_equal(boxes, values[:4].T)
        np.testing.assert_array_equal(scores, expected_scores)
    results.append({'anchors': anchors, 'classes': classes, 'mask_channels': masks,
                    'threshold': threshold, 'four_path_exact': True, 'cpu_exact': True})
(a.output/'summary.json').write_text(json.dumps({'pass': True, 'cases': results}, indent=2))
print('Parameterized segmentation preparation passed: four paths and CPU are byte identical')
