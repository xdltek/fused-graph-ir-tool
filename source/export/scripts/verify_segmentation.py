#!/usr/bin/env python3
"""Verify exported segmentation outputs with same-prediction CPU NMS and CPU ONNX.

The GraphIR runner does not depend on this script, Python, or OpenCV.
"""
import argparse
import ast
import cpu_reference as reference
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

PATHS = ('fused-native', 'fused-ir', 'baseline-native', 'baseline-ir')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def box_iou(box, boxes):
    intersection = np.maximum(np.minimum(box[2:], boxes[:, 2:]) -
                              np.maximum(box[:2], boxes[:, :2]), 0).prod(axis=1)
    area = np.maximum(box[2:] - box[:2], 0).prod()
    other = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area + other - intersection, 1e-7)


def cpu_nms(prediction, num_classes):
    rows = prediction.T
    classes = rows[:, 4:4 + num_classes].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + classes]
    boxes = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2,
                            rows[:, :2] + rows[:, 2:4] / 2), axis=1)
    active = np.flatnonzero(scores >= 0.25)
    require(len(active) <= 512, 'RT NMS active candidate limit exceeded: ' + str(len(active)))
    order = active[np.argsort(-scores[active], kind='stable')]
    keep = []
    while len(order) and len(keep) < 100:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        overlap = box_iou(boxes[i], boxes[rest])
        order = rest[(overlap <= 0.45) | (classes[rest] != classes[i])]
    return keep, classes, scores, boxes, len(active)


def restore(indices, prediction, prototype, boxes, transform, image_shape, input_shape):
    gain, left, top, resized_w, resized_h = transform
    gain_x, gain_y = gain if isinstance(gain, (tuple, list)) else (gain, gain)
    height, width = image_shape[:2]
    restored = boxes[indices].copy()
    restored[:, [0, 2]] = ((restored[:, [0, 2]] - left) / gain_x).clip(0, width)
    restored[:, [1, 3]] = ((restored[:, [1, 3]] - top) / gain_y).clip(0, height)
    masks = []
    for index, box in zip(indices, restored):
        logits = (prediction[-prototype.shape[0]:, index] @
                  prototype.reshape(prototype.shape[0], -1)).reshape(prototype.shape[1:])
        logits = cv2.resize(logits, (input_shape[1], input_shape[0]))
        logits = logits[top:top + resized_h, left:left + resized_w]
        mask = cv2.resize(logits, (width, height)) > 0
        x1, y1, x2, y2 = box
        mask &= ((np.arange(width)[None, :] >= x1) & (np.arange(width)[None, :] < x2) &
                 (np.arange(height)[:, None] >= y1) & (np.arange(height)[:, None] < y2))
        masks.append(mask)
    return restored, masks


def save_images(directory, image, boxes, classes, scores, masks, names, draw_boxes=True,
                use_original=True):
    directory.mkdir(parents=True, exist_ok=True)
    overlay = image.copy() if use_original else np.zeros_like(image)
    for j, (box, cls, score, mask) in enumerate(zip(boxes, classes, scores, masks)):
        require(cv2.imwrite(str(directory / ('mask_%03d.png' % j)),
                            mask.astype(np.uint8) * 255), 'Cannot save mask')
        color = np.asarray(((int(cls) * 53 + 60) % 255, 180, 70), np.uint8)
        overlay[mask] = ((overlay[mask] * 0.6 + color * 0.4).astype(np.uint8)
                         if use_original else color)
        if not draw_boxes:
            continue
        x1, y1, x2, y2 = np.rint(box).astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = names.get(int(cls), names.get(str(int(cls)), str(int(cls))))
        cv2.putText(overlay, f'{label} {score:.3f}', (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    require(cv2.imwrite(str(directory / 'overlay.png'), overlay), 'Cannot save PNG overlay')
    require(cv2.imwrite(str(directory / 'overlay.jpg'), overlay), 'Cannot save JPG overlay')
    return overlay


def save_panel(destination, panels):
    width = 640
    height = round(panels[0][1].shape[0] * width / panels[0][1].shape[1])
    header = 36
    columns = 3
    rows = (len(panels) + columns - 1) // columns
    canvas = np.full((rows * (height + header), columns * width, 3), 28, np.uint8)
    for i, (title, panel) in enumerate(panels):
        x, y = (i % columns) * width, (i // columns) * (height + header)
        canvas[y + header:y + header + height, x:x + width] = cv2.resize(panel, (width, height))
        cv2.putText(canvas, title, (x + 12, y + 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1, cv2.LINE_AA)
    require(cv2.imwrite(str(destination), canvas), 'Cannot save comparison panel')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True, help='Original FP32 CPU reference ONNX')
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--require-nonempty', action='store_true', help='Reject empty reference/results for a positive sample')
    parser.add_argument('--paths', nargs='+', choices=PATHS, default=list(PATHS))
    parser.add_argument('--min-box-iou', type=float, default=0.90)
    parser.add_argument('--min-mask-iou', type=float, default=0.95)
    args = parser.parse_args()
    require(0 <= args.min_box_iou <= 1 and 0 <= args.min_mask_iou <= 1, 'Invalid IoU threshold')
    cv2.setNumThreads(4)
    manifest = yaml.safe_load((args.package / 'manifest.yaml').read_text())
    require(manifest['complete'], 'Incomplete graph package')
    config = yaml.safe_load((args.package / manifest['config']).read_text())
    external = config['graph']['inputs'][0]
    files = config['validation']['inputs'][external['name']]
    require(isinstance(files, list) and len(files) == 1, 'This image check requires exactly one input frame')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=['CPUExecutionProvider'])
    input_shape = session.get_inputs()[0].shape
    require(len(input_shape) == 4 and input_shape[:2] == [1, 3] and
            all(isinstance(d, int) and d > 0 for d in input_shape), 'Expected static NCHW input')
    height, width = input_shape[2:]
    output_shapes = {v.name: tuple(v.shape[1:]) for v in session.get_outputs()}
    prediction_shape, prototype_shape = output_shapes['output0'], output_shapes['output1']
    anchors = prediction_shape[1]
    num_classes = prediction_shape[0] - 4 - prototype_shape[0]
    require(num_classes > 0, 'Invalid segmentation channels')
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    require(image is not None, 'Cannot read reference image')
    if external.get('encoding', 'tensor') == 'image':
        packaged_image = cv2.imread(str(args.package / files[0]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        require(packaged_image is not None and np.array_equal(packaged_image, image),
                'Packaged image differs from the CPU reference image')
        require(external['shape'] == [3, *image.shape[:2]], 'Packaged source image dimensions differ')
        operators = {node['id']: node for node in config['graph']['nodes']}
        preprocess_reference = reference.letterbox if "letterbox" in operators else reference.resize_rgb
        data, transform = preprocess_reference(image, height, width,
            operators['resize']['params'].get('mode', 'nearest'),
            operators['feature']['params'].get('max', 255),
            operators['identity']['params']['dtype'])
    else:
        data = np.fromfile(args.package / files[0], np.float32).reshape(input_shape)
        expected_input, transform = reference.letterbox(image, height, width)
        require(np.array_equal(data, expected_input), 'Packaged FP32 input differs from existing image preprocessing')
    cpu_prediction, cpu_prototype = session.run(['output0', 'output1'], {'images': data})
    cpu_boxes, cpu_scores, cpu_classes, cpu_masks = reference.decode(
        cpu_prediction, cpu_prototype, image.shape, (height, width), transform)
    report = {'pass': True, 'cpu_count': len(cpu_boxes), 'reference_model': str(args.model.resolve()),
              'image': str(args.image.resolve()),
              'preprocess_exact': None if external.get('encoding') == 'image' else True,
              'nonempty_accuracy_evaluated': bool(len(cpu_boxes)),
              'preprocess_mode': ('graph_letterbox' if 'letterbox' in operators else 'graph_resize') if external.get('encoding') == 'image' else 'host_letterbox',
              'thresholds': {'box_iou': args.min_box_iou, 'mask_iou': args.min_mask_iou}, 'paths': {}}
    if args.require_nonempty and not len(cpu_boxes):
        report['pass'] = False
        report['error'] = 'Positive sample produced zero CPU detections; nonempty accuracy not evaluated'
    output = args.package / 'reports/segmentation'
    output.mkdir(parents=True, exist_ok=True)
    names = ast.literal_eval(session.get_modelmeta().custom_metadata_map.get('names', '{}'))
    if isinstance(names, list):
        names = dict(enumerate(names))
    cpu_overlay = save_images(output / 'cpu-reference', image, cpu_boxes, cpu_classes,
                              cpu_scores, cpu_masks, names)
    overlays = {}
    for path in args.paths:
        directory = args.package / 'reports' / path / 'frame0'
        try:
            prediction = np.fromfile(directory / 'prediction.bin', np.float32).reshape(prediction_shape)
            prototype = np.fromfile(directory / 'prototype.bin', np.float32).reshape(prototype_shape)
            boxes = np.fromfile(directory / 'boxes.bin', np.float32).reshape(anchors, 4)
            require(np.isfinite(prediction).all() and np.isfinite(prototype).all(), 'Non-finite model outputs')
            require(np.array_equal(boxes, prediction[:4].T), 'PreNMS boxes differ from original prediction')
            keep, classes, scores, decoded_boxes, active = cpu_nms(prediction, num_classes)
            counts = np.fromfile(directory / 'count.bin', np.int32)
            require(counts.size == 1, 'Invalid NMS count payload')
            count = int(counts[0])
            require(0 <= count <= 512, 'Invalid NMS count')
            raw_indices = np.fromfile(directory / 'indices.bin', np.int32)
            require(raw_indices.size % 2 == 0 and count * 2 <= raw_indices.size, 'Invalid index payload')
            pairs = raw_indices.reshape(-1, 2)[:count]
            indices = [int(index) for _, index in pairs]
            require(len(set(indices)) == len(indices), 'Duplicate RT NMS index')
            for cls, index in pairs:
                require(0 <= cls < num_classes and 0 <= index < anchors, 'Out-of-range RT NMS index')
                require(classes[index] == cls and scores[index] >= 0.25, 'Class/score does not match prediction')
            indices.sort(key=lambda index: (-float(scores[index]), index))
            indices = indices[:100]
            same_indices = set(indices) == set(keep)
            restored, masks = restore(indices, prediction, prototype, decoded_boxes, transform, image.shape, (height, width))
            result = {'pass': same_indices, 'same_prediction_nms_equal': same_indices,
                      'active_candidates': active, 'raw_nms_count': count,
                      'cpu_indices': sorted(keep), 'rt_indices': sorted(indices),
                      'count': len(indices), 'matches': [], 'unmatched_reference': [], 'unmatched_rt': [],
                      'cpu_box_mask_pass': True}
            if args.require_nonempty and not indices:
                result['pass'] = False
                result['error'] = 'Positive sample produced zero device detections'
            result['detections'] = [
                {'candidate_index': index, 'class_id': int(classes[index]),
                 'score': float(scores[index]), 'box_xyxy': box.tolist(),
                 'mask_file': 'mask_%03d.png' % j}
                for j, (index, box) in enumerate(zip(indices, restored))]
            used = set()
            for i, (box, cls, mask) in enumerate(zip(cpu_boxes, cpu_classes, cpu_masks)):
                choices = [j for j, index in enumerate(indices) if j not in used and classes[index] == cls]
                if not choices:
                    result['unmatched_reference'].append(i)
                    continue
                overlaps = box_iou(box, restored[choices])
                best = int(overlaps.argmax())
                j = choices[best]
                used.add(j)
                intersection = np.logical_and(mask, masks[j]).sum()
                union = np.logical_or(mask, masks[j]).sum()
                mask_iou = float(intersection / union) if union else 1.0
                result['matches'].append({'class_id': int(cls), 'candidate_index': indices[j],
                                          'box_iou': float(overlaps[best]), 'mask_iou': mask_iou,
                                          'cpu_score': float(cpu_scores[i]), 'rt_score': float(scores[indices[j]])})
                result['cpu_box_mask_pass'] &= bool(overlaps[best] >= args.min_box_iou and
                                                       mask_iou >= args.min_mask_iou)
            result['unmatched_rt'] = [j for j in range(len(indices)) if j not in used]
            result['cpu_box_mask_pass'] &= not (result['unmatched_reference'] or result['unmatched_rt'])
            result['pass'] &= result['cpu_box_mask_pass']
            destination = output / path
            destination.mkdir(exist_ok=True)
            overlays[path] = save_images(destination, image, restored, classes[indices],
                                          scores[indices], masks, names, use_original=False)
            (destination / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
            report['paths'][path] = result
            report['pass'] &= bool(result['pass'])
        except (ValueError, OSError) as error:
            report['paths'][path] = {'pass': False, 'error': str(error)}
            report['pass'] = False
    report['cross_path'] = {}
    for first, second in (('fused-native', 'fused-ir'), ('baseline-native', 'baseline-ir'),
                          ('baseline-ir', 'fused-ir')):
        if first not in args.paths or second not in args.paths:
            continue
        a = report['paths'][first].get('detections')
        b = report['paths'][second].get('detections')
        comparison = {'pass': False, 'matches': []}
        if a is not None and b is not None:
            comparison['pass'] = len(a) == len(b)
            used = set()
            for detection in a:
                choices = [j for j, candidate in enumerate(b)
                           if j not in used and candidate['class_id'] == detection['class_id']]
                if not choices:
                    comparison['pass'] = False
                    continue
                overlaps = box_iou(np.asarray(detection['box_xyxy']),
                                   np.asarray([b[j]['box_xyxy'] for j in choices]))
                best = int(overlaps.argmax())
                j = choices[best]
                used.add(j)
                reference_mask = cv2.imread(str(output / first / detection['mask_file']),
                                            cv2.IMREAD_GRAYSCALE)
                candidate_mask = cv2.imread(str(output / second / b[j]['mask_file']),
                                            cv2.IMREAD_GRAYSCALE)
                require(reference_mask is not None and candidate_mask is not None,
                        'Missing mask for cross-path comparison')
                union = np.logical_or(reference_mask, candidate_mask).sum()
                intersection = np.logical_and(reference_mask, candidate_mask).sum()
                mask_iou = float(intersection / union) if union else 1.0
                comparison['matches'].append({'class_id': detection['class_id'],
                                               'box_iou': float(overlaps[best]), 'mask_iou': mask_iou,
                                               'score_abs': abs(detection['score'] - b[j]['score'])})
                comparison['pass'] &= bool(overlaps[best] >= args.min_box_iou and
                                           mask_iou >= args.min_mask_iou)
            comparison['pass'] &= len(used) == len(b)
        report['cross_path'][first + '_vs_' + second] = comparison
        report['pass'] &= bool(comparison['pass'])
    panels = [('CPU ONNX FP32', cpu_overlay)]
    for path in ('fused-native', 'fused-ir'):
        if path in overlays:
            panels.append((path, overlays[path]))
    panels.append(('Original image', image))
    for path in ('baseline-native', 'baseline-ir'):
        if path in overlays:
            panels.append((path, overlays[path]))
    save_panel(output / 'comparison_panel.png', panels)
    report['comparison_panel'] = 'reports/segmentation/comparison_panel.png'
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
