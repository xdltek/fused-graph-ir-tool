"""Host checks for model validation and the single-command export workflow."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_model import validate_model
from yolo11_seg import check_replay, publish_graph


class ConversionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_model_interface(self):
        def tensor(name, shape):
            return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)

        model = helper.make_model(helper.make_graph([], 'seg',
            [tensor('images', [1, 3, 640, 640])],
            [tensor('output0', [1, 116, 8400]), tensor('output1', [1, 32, 160, 160])]))
        validate_model(model)
        for width in (960, 0):
            model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = width
            with self.assertRaisesRegex(ValueError, 'images'):
                validate_model(model)
        model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = 640
        del model.graph.output[1]
        with self.assertRaisesRegex(ValueError, 'output1'):
            validate_model(model)

    def test_preflight(self):
        script = ROOT / 'scripts/yolo11_seg.py'
        # Only file presence is needed here. No SDK or device work should start.
        for filename in ('fused-graph-tool', 'run-fused-graph-tool.sh'):
            (self.root / filename).touch()
        model = self.root / 'test.onnx'
        out = self.root / 'out'
        command = [sys.executable, script, '--build-dir', self.root, '-m', model, '-o', out]
        for options, message in [([], 'Missing file'), (['--image', ROOT / 'assets/test.jpeg'], '640x640'),
                                 ([], 'new output')]:
            result = subprocess.run(command + options, cwd=self.root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(message, result.stderr)
            if not model.exists():
                model.touch()
            elif not out.exists():
                out.mkdir()
        self.assertFalse(list(out.iterdir()))

    def test_deployment_contains_only_runnable_graph(self):
        graph = self.root / 'validation/graph'
        fused = graph / 'fused'
        target = self.root / 'deploy'
        (fused / 'reference').mkdir(parents=True)
        (fused / 'run.txt').write_text('graphir-run 1 1')
        (graph / 'resolved.yaml').touch()
        (graph / 'model.onnx').touch()
        with self.assertRaises(FileNotFoundError):
            publish_graph(graph, target)
        self.assertFalse(target.exists())
        (fused / 'stage0').mkdir()
        (fused / 'stage0/weights.bin').write_bytes(b'test')
        publish_graph(graph, target)
        self.assertEqual(sorted(p.name for p in target.iterdir()), ['run.txt', 'stage0'])
        self.assertEqual((target / 'stage0/weights.bin').read_bytes(), b'test')

    def test_replay_checks_only_valid_indices(self):
        reference = self.root / 'fused/reference'
        output = self.root / 'reports/fused-ir/frame0'
        timing = self.root / 'reports/fused-ir-timing.json'
        for folder in (reference, output):
            folder.mkdir(parents=True)
            for name in ('boxes', 'prediction', 'prototype'):
                (folder / (name + '.bin')).write_bytes(b'1234')
            (folder / 'count.bin').write_bytes(struct.pack('<i', 1))
            (folder / 'indices.bin').write_bytes(struct.pack('<4i', 0, 5, 0, 0))
        timing.write_text(json.dumps({'repeatability': [{'pass': True}]}))
        (output / 'indices.bin').write_bytes(struct.pack('<4i', 0, 5, 1, 9))
        check_replay(self.root)
        (output / 'indices.bin').write_bytes(struct.pack('<4i', 0, 6, 1, 9))
        with self.assertRaisesRegex(ValueError, 'indices'):
            check_replay(self.root)
        timing.write_text(json.dumps({'repeatability': [{'pass': False}]}))
        with self.assertRaisesRegex(ValueError, 'repeatability'):
            check_replay(self.root)


if __name__ == '__main__':
    unittest.main()
