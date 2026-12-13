#!/usr/bin/env python3
"""Host-side integration for direct image CLI and real model metadata."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import yaml

p = argparse.ArgumentParser()
p.add_argument('--tool', type=Path, required=True)
p.add_argument('--root', type=Path, required=True)
p.add_argument('--model', type=Path, required=True)
a = p.parse_args()
with tempfile.TemporaryDirectory(prefix='fgt-image-cli-') as tmp:
    tmp = Path(tmp)
    model = a.model.resolve()
    image = a.root / 'assets/test.jpeg'
    command = [str(a.tool), 'resolve', '--model', str(model), '--image', str(image), '--preset', 'yolo_seg']
    result = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load(result.stdout)
    nodes = {n['id']: n for n in config['graph']['nodes']}
    assert config['graph']['inputs'][0]['encoding'] == 'image'
    assert nodes['resize']['params'] == {'shape': [3, 400, 640], 'mode': 'linear',
                                        'coordinate_transformation': 'half_pixel'}
    assert nodes['identity']['op'] == 'Identity'
    assert nodes['identity']['params']['dtype'] == 'bf16'
    assert nodes['feature']['params'] == {'min': 0, 'max': 255}
    assert nodes['prenms']['params']['anchors'] == 8400
    assert config['export']['directory'] == str(tmp / 'artifacts' / model.stem.replace('.', '_').replace('-', '_'))
    assert config['build']['baseline']['partitions'][0] == ['resize', 'identity', 'letterbox', 'feature']
    saved = tmp / 'full.yaml'
    saved.write_text(yaml.safe_dump(config))
    checked = subprocess.run([str(a.tool), 'validate', '--config', str(saved), '--level', 'schema'], cwd=tmp, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    bad = tmp / 'bad.png'; bad.write_bytes(b'not an image')
    wrong = subprocess.run(command[:command.index('--image') + 1] + [str(bad), '--preset', 'yolo_seg'], cwd=tmp, capture_output=True, text=True)
    assert wrong.returncode != 0 and 'image' in wrong.stderr.lower()
print('Direct JPEG CLI, model dimensions, preprocessing nodes, default package and malformed-image rejection PASS')
