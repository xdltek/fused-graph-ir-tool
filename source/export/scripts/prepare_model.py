#!/usr/bin/env python3
"""Validate static YOLO interfaces and prepare an equivalent ONNX for RPPRT.
Python/ORT are build-time validation dependencies, not C++ runtime backends.
"""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify
from onnx import helper, numpy_helper

def expand_nonoverlapping_deconvolution(model):
    """Exact rewrite for this model's kernel=2, stride=2 prototype upsampler."""
    initializers = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    nodes, rewritten = [], []
    for node in model.graph.node:
        if node.op_type != 'ConvTranspose':
            nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        supported = (attrs.get('group', 1) == 1 and attrs.get('kernel_shape') == [2, 2]
                     and attrs.get('strides') == [2, 2] and attrs.get('pads', [0]*4) == [0]*4
                     and attrs.get('dilations', [1, 1]) == [1, 1]
                     and attrs.get('output_padding', [0, 0]) == [0, 0]
                     and 'output_shape' not in attrs
                     and attrs.get('auto_pad', b'NOTSET') == b'NOTSET')
        if not supported or len(node.input) != 3:
            raise ValueError('Unsupported ConvTranspose rewrite: '+node.name)
        weight, bias = initializers[node.input[1]], initializers[node.input[2]]
        if weight.ndim != 4 or tuple(weight.shape[2:]) != (2, 2) or bias.shape != (weight.shape[1],):
            raise ValueError('Unexpected ConvTranspose weights: '+node.name)
        packed = weight.transpose(1, 2, 3, 0).reshape(weight.shape[1]*4, weight.shape[0], 1, 1)
        wn, bn, intermediate = node.input[1]+'.rpprt_packed', node.input[2]+'.rpprt_packed', node.output[0]+'.rpprt_packed'
        model.graph.initializer.extend([numpy_helper.from_array(packed, wn),
                                        numpy_helper.from_array(np.repeat(bias, 4), bn)])
        nodes.extend([helper.make_node('Conv', [node.input[0], wn, bn], [intermediate],
                                       name=node.name+'.rpprt_conv1x1', kernel_shape=[1, 1]),
                      helper.make_node('DepthToSpace', [intermediate], list(node.output),
                                       name=node.name+'.rpprt_pixelshuffle', blocksize=2, mode='CRD')])
        rewritten.append(node.name)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input} | {v.name for v in model.graph.output}
    kept = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    if not rewritten:
        raise ValueError('Expected a YOLO segmentation prototype ConvTranspose node')
    return rewritten

def validate_model(model, raw=False):
    """Validate the static model interface before running the simplifier."""
    def tensors(values):
        return {v.name: (v.type.tensor_type.elem_type,
                         tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
                for v in values}

    fp32 = onnx.TensorProto.FLOAT
    if tensors(model.graph.input) != {'images': (fp32, (1, 3, 640, 640))}:
        raise ValueError('Expected FP32 input images [1,3,640,640]')
    outputs = tensors(model.graph.output)
    # An explicit raw request never enables a YOLO decoder based on shape alone.
    task = next((p.value for p in model.metadata_props if p.key == 'task'), '')
    if raw or task in ('classify', 'obb', 'pose'):
        if len(outputs) == 1 and 'output0' in outputs:
            dtype, dims = outputs['output0']
            if dtype == fp32 and len(dims) >= 2 and dims[0] == 1 and all(x > 0 for x in dims):
                return 'raw'
        raise ValueError('Raw export requires one static FP32 output0 with batch 1')
    if outputs == {'output0': (fp32, (1, 116, 8400)), 'output1': (fp32, (1, 32, 160, 160))}:
        return 'segmentation'
    if outputs == {'output0': (fp32, (1, 25200, 85))}:
        return 'detection_objectness'
    if outputs == {'output0': (fp32, (1, 84, 8400))}:
        return 'detection_planar'
    raise ValueError('Unsupported outputs. Expected FP32 output0 [1,25200,85], [1,84,8400], '
                     'or [1,116,8400] with output1 [1,32,160,160]. '
                     'Use --raw for a single static FP32 tensor without postprocessing.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--raw', action='store_true')
    a = p.parse_args()
    if a.output.exists() or a.output.with_suffix('.validation.json').exists():
        p.error('Choose a new output path')
    original = onnx.load(str(a.source))
    interface = validate_model(original, a.raw)
    simplified, ok = simplify(original, check_n=1)
    if not ok:
        raise RuntimeError('ONNX simplifier equivalence check failed')
    rewritten = expand_nonoverlapping_deconvolution(simplified) if interface == 'segmentation' else []
    onnx.checker.check_model(simplified)
    image = cv2.imread(str(a.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError('Cannot read '+str(a.image))
    from cpu_reference import letterbox
    data, _ = letterbox(image, 640, 640)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sessions = [ort.InferenceSession(m.SerializeToString(), sess_options=opts,
                                    providers=['CPUExecutionProvider']) for m in (original, simplified)]
    expected = sessions[0].run(None, {'images': data})
    actual = sessions[1].run(None, {'images': data})
    names = [x.name for x in sessions[0].get_outputs()]
    if names != [x.name for x in sessions[1].get_outputs()]:
        raise RuntimeError('Output names/order changed')
    report = {'interface': interface, 'task': next((p.value for p in original.metadata_props if p.key == 'task'), ''), 'source': str(a.source.resolve()), 'output': str(a.output.resolve()),
              'source_sha256': hashlib.sha256(a.source.read_bytes()).hexdigest(),
              'source_nodes': len(original.graph.node), 'prepared_nodes': len(simplified.graph.node), 'rewritten_conv_transpose': rewritten,
              'random_equivalence_passed': True, 'image': str(a.image.resolve()),
              'preprocess': 'letterbox', 'outputs': {}}
    for name, ref, result in zip(names, expected, actual):
        if not np.isfinite(ref).all() or not np.isfinite(result).all():
            raise RuntimeError('Non-finite output '+name)
        np.testing.assert_allclose(result, ref, rtol=1e-4, atol=1e-4, err_msg=name)
        report['outputs'][name] = {'shape': list(ref.shape), 'max_abs': float(np.max(np.abs(ref-result)))}
    random_input = np.random.default_rng(0).random(data.shape).astype(np.float32)
    random_reference = sessions[0].run(None, {'images': random_input})
    random_actual = sessions[1].run(None, {'images': random_input})
    report['rewrite_random_outputs'] = {}
    for name, ref, result in zip(names, random_reference, random_actual):
        if not np.isfinite(ref).all() or not np.isfinite(result).all():
            raise RuntimeError('Non-finite random output '+name)
        np.testing.assert_allclose(result, ref, rtol=1e-4, atol=1e-4, err_msg=name)
        report['rewrite_random_outputs'][name] = {'max_abs': float(np.max(np.abs(ref-result)))}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = a.output.with_suffix(a.output.suffix+'.partial')
    onnx.save(simplified, str(temporary))
    temporary.replace(a.output)
    report['output_sha256'] = hashlib.sha256(a.output.read_bytes()).hexdigest()
    report_path = a.output.with_suffix('.validation.json')
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    print('Validated RPPRT-compatible ONNX:', a.output)

if __name__ == '__main__':
    main()
