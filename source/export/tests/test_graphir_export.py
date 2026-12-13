"""Host checks for model validation and the single-command export workflow."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_model import validate_model
from verify_graph import decode, match, planar, compare_tensor
from graphir_export import check_replay, publish_graph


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
        self.assertEqual(validate_model(model), 'segmentation')
        for width in (960, 0):
            model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = width
            with self.assertRaisesRegex(ValueError, 'images'):
                validate_model(model)
        model.graph.input[0].type.tensor_type.shape.dim[3].dim_value = 640
        del model.graph.output[1]
        with self.assertRaisesRegex(ValueError, 'output1'):
            validate_model(model)

    def test_detection_contracts(self):
        for dims, expected in [([1, 25200, 85], 'detection_objectness'),
                               ([1, 84, 8400], 'detection_planar'),
                               ([1, 85, 25200], None), ([1, 300, 6], None), ([1, 84, 0], None)]:
            with self.subTest(shape=dims):
                graph = helper.make_graph([], 'detector',
                    [helper.make_tensor_value_info('images', onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
                    [helper.make_tensor_value_info('output0', onnx.TensorProto.FLOAT, dims)])
                model = helper.make_model(graph)
                if expected:
                    self.assertEqual(validate_model(model), expected)
                else:
                    with self.assertRaisesRegex(ValueError, 'Unsupported outputs'):
                        validate_model(model)

    def test_detection_scores_and_nms(self):
        classic = np.zeros((1, 25200, 85), np.float32)
        self.assertFalse(decode(classic).indices)
        classic[0, :3, :4] = [40, 50, 10, 20]
        classic[0, :3, 4] = [.5, .4, .8]
        classic[0, :2, 5] = [.8, .9]
        classic[0, 2, 6] = .75
        classic[0, 3, 4:6] = [.1, .99]  # Below threshold after multiplying objectness.
        self.assertAlmostEqual(planar(classic)[4, 0], .4)
        classic_result = decode(classic)
        self.assertEqual(classic_result.classes[classic_result.indices].tolist(), [1, 0])
        head = np.zeros((1, 84, 8400), np.float32)
        head[0, :, :4] = planar(classic)[:, :4]
        self.assertTrue(match(classic_result, decode(head))['pass'])
        head[0, 5, 2] = 0.1
        self.assertFalse(match(classic_result, decode(head))['pass'])
        head[0, 5, 2] = np.nan
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            decode(head)

    def test_threshold_crossing_does_not_modify_device_outputs(self):
        for channels in (84, 116):
            with self.subTest(channels=channels):
                head = np.zeros((1, channels, 8400), np.float32)
                head[0, :4, 0] = [20, 20, 10, 10]
                head[0, :4, 1] = [90, 90, 40, 40]
                head[0, 5, 0] = .90
                head[0, 6, 1] = .27
                proto = None
                if channels == 116:
                    head[0, 84, :] = 1
                    proto = np.ones((32, 160, 160), np.float32)
                ref = decode(head, prototype=proto)
                device = head.copy()
                device[0, 6, 1] = .24
                candidate = decode(device, prototype=proto)
                self.assertFalse(match(ref, candidate)['pass'])
                result = match(ref, candidate, allow_crossings=True)
                self.assertTrue(result['pass'])
                self.assertFalse(result['strict_pass'])
                self.assertEqual(result['threshold_crossings'][0]['candidate_index'], 1)
                self.assertEqual(candidate.indices, [0])
                self.assertFalse(match(candidate, ref, allow_crossings=True)['pass'])
                if proto is not None:
                    bad = device.copy()
                    bad[0, 84, 1] = -1
                    self.assertFalse(match(ref, decode(bad, prototype=proto), True)['pass'])
                for channel, index, value in [(0, 1, 180), (6, 1, .10), (7, 1, .245), (5, 0, 0.)]:
                    bad = device.copy()
                    bad[0, channel, index] = value
                    self.assertFalse(match(ref, decode(bad, prototype=proto), True)['pass'])

    def test_crossing_cannot_hide_duplicate_detections(self):
        head = np.zeros((1, 84, 8400), np.float32)
        head[0, :4, 0] = [20, 20, 10, 10]
        head[0, :4, 1] = [24, 20, 10, 10]
        head[0, 4, :2] = [.9, .27]
        ref = decode(head)
        self.assertEqual(ref.indices, [0, 1])
        head[0, 4, 1] = .24
        self.assertTrue(match(ref, decode(head), allow_crossings=True)['pass'])
        # Small coordinate shift across the same-class NMS threshold.
        head[0, 0, 1] = 23.6
        self.assertFalse(match(ref, decode(head), allow_crossings=True)['pass'])

    def test_raw_tensor_mode(self):
        for task, dims in [('classify', [1, 1000]), ('obb', [1, 20, 8400]), ('pose', [1, 56, 8400])]:
            model = helper.make_model(helper.make_graph([], 'arbitrary-name',
                [helper.make_tensor_value_info('images', onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
                [helper.make_tensor_value_info('output0', onnx.TensorProto.FLOAT, dims)]))
            self.assertEqual(validate_model(model, raw=True), 'raw')
            helper.set_model_props(model, {'task': task})
            self.assertEqual(validate_model(model), 'raw')
            model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 0
            with self.assertRaisesRegex(ValueError, 'static'):
                validate_model(model, raw=True)

        vector = np.array([.5, .49, .01])
        self.assertTrue(compare_tensor(vector, vector, True)['pass'])
        self.assertFalse(compare_tensor(vector, vector * .1, False)['pass'])
        self.assertFalse(compare_tensor(vector, vector[[1, 0, 2]], True)['pass'])
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            compare_tensor(vector, np.array([np.nan, 1, 2]), False)

    def test_preflight(self):
        script = ROOT / 'scripts/graphir_export.py'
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
        (fused / 'run.txt').write_text('graphir-run 1 3')
        with self.assertRaises(FileNotFoundError):
            publish_graph(graph, self.root / 'incomplete')
        self.assertFalse((self.root / 'incomplete').exists())
        for stage in ('stage1', 'stage2'):
            (fused / stage).mkdir()
            (fused / stage / 'ir_rpp_graph.json').touch()
        publish_graph(graph, self.root / 'multi')
        self.assertTrue((self.root / 'multi/stage2/ir_rpp_graph.json').is_file())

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
        check_replay(self.root, "segmentation")
        (output / 'prototype.bin').unlink()
        check_replay(self.root, "detection")
        (output / 'indices.bin').write_bytes(struct.pack('<4i', 0, 6, 1, 9))
        with self.assertRaisesRegex(ValueError, 'indices'):
            check_replay(self.root, "segmentation")
        timing.write_text(json.dumps({'repeatability': [{'pass': False}]}))
        with self.assertRaisesRegex(ValueError, 'repeatability'):
            check_replay(self.root, "segmentation")


if __name__ == '__main__':
    unittest.main()
