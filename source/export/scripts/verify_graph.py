"""Compare GraphIR and ONNX outputs by tensor layout, independent of model name."""
import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from cpu_reference import (CONF_THRESHOLD, IOU_THRESHOLD, box_iou, cpu_nms,
                           letterbox, require, restore)

MAX_SCORE_DELTA = 0.05
MIN_BOX_IOU = 0.90
MIN_MASK_IOU = 0.95
PATHS = ('fused-native', 'fused-ir', 'baseline-native', 'baseline-ir')


def save_images(directory, image, boxes, classes, scores, masks, names):
    directory.mkdir(parents=True, exist_ok=True)
    overlay = image.copy()
    for j, (box, cls, score, mask) in enumerate(zip(boxes, classes, scores, masks)):
        if mask is not None:
            require(cv2.imwrite(str(directory / ('mask_%03d.png' % j)),
                            mask.astype(np.uint8) * 255), 'Cannot save mask')
            color = np.asarray(((int(cls) * 53 + 60) % 255, 180, 70), np.uint8)
            overlay[mask] = (overlay[mask] * 0.6 + color * 0.4).astype(np.uint8)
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


def planar(prediction):
    """Convert objectness rows or planar scores to the same [channels, anchors] layout."""
    require(np.isfinite(prediction).all(), 'Non-finite prediction')
    if prediction.shape == (1, 25200, 85):
        rows = prediction[0]
        return np.concatenate((rows[:, :4], rows[:, 4:5] * rows[:, 5:]), axis=1).T
    require(prediction.shape in ((1, 84, 8400), (1, 116, 8400)), 'Unsupported prediction layout')
    return prediction[0]


@dataclass
class Candidates:
    indices: list
    classes: np.ndarray
    scores: np.ndarray
    boxes: np.ndarray
    masks: dict
    prediction: np.ndarray
    prototype: np.ndarray = None

    def mask(self, index):
        if self.prototype is None:
            return None
        if index not in self.masks:
            # A crossing is checked on the pre-threshold mask too, but never added to results.
            _, masks = restore([index], self.prediction, self.prototype, self.boxes,
                               (1., 0, 0, 640, 640), (640, 640), (640, 640))
            self.masks[index] = masks[0]
        return self.masks[index]


def decode(raw, directory=None, prototype=None):
    pred = planar(raw)
    segmentation = prototype is not None
    if segmentation:
        require(np.isfinite(prototype).all(), 'Non-finite mask prototype')
    limit = 512 if segmentation else 200
    keep, classes, scores, boxes = cpu_nms(pred, 80, limit)
    if directory is not None:
        anchors = pred.shape[1]
        stored = np.fromfile(directory / 'boxes.bin', np.float32).reshape(anchors, 4)
        require(np.array_equal(stored, pred[:4].T), 'NMS boxes differ from prediction')
        count, = np.fromfile(directory / 'count.bin', np.int32)
        require(0 <= count <= limit, 'Invalid NMS count')
        pairs = np.fromfile(directory / 'indices.bin', np.int32).reshape(anchors, 2)[:count]
        expected = {(int(classes[i]), i) for i in keep}
        require(len(expected) == count and expected == set(map(tuple, pairs)),
                'Device NMS differs from CPU NMS on the same device predictions')
        keep = [int(i) for _, i in pairs]
    return Candidates(keep, classes, scores, boxes, {}, pred, prototype)


def compare_pair(cpu, device, i, j):
    overlap = float(box_iou(cpu.boxes[i], device.boxes[[j]])[0])
    row = dict(class_id=int(cpu.classes[i]), cpu_index=i, candidate_index=j, box_iou=overlap,
               cpu_score=float(cpu.scores[i]), rt_score=float(device.scores[j]),
               score_abs=float(abs(cpu.scores[i] - device.scores[j])))
    if cpu.prototype is not None:
        a, b = cpu.mask(i), device.mask(j)
        row['mask_iou'] = float(np.logical_and(a, b).sum() / max(1, np.logical_or(a, b).sum()))
    return row


def match(cpu, device, allow_crossings=False, min_iou=MIN_BOX_IOU):
    """Keep strict matches separate from accepted, pre-NMS threshold crossings."""
    remaining = set(device.indices)
    matched, missing, crossings = [], [], []
    for i in cpu.indices:
        candidates = [j for j in sorted(remaining) if device.classes[j] == cpu.classes[i]]
        if candidates:
            overlaps = box_iou(cpu.boxes[i], device.boxes[candidates])
            j = candidates[int(overlaps.argmax())]
            row = compare_pair(cpu, device, i, j)
            if row['box_iou'] >= min_iou and row.get('mask_iou', 1) >= MIN_MASK_IOU:
                matched.append(row)
                remaining.remove(j)
                continue
        missing.append(i)
    # No exceptions for extra device detections, empty results, wrong classes,
    # changed anchor identity, suppressed above-threshold boxes or mask mismatches.
    if allow_crossings and matched and not remaining:
        retained = list(device.indices)
        for i in missing:
            if (device.classes[i] != cpu.classes[i] or i in device.indices or
                    not device.scores[i] < CONF_THRESHOLD <= cpu.scores[i]):
                continue
            # Reject duplicates that would be suppressed even if the score qualified.
            same_class = [j for j in retained if device.classes[j] == device.classes[i]]
            if same_class and np.any(box_iou(device.boxes[i], device.boxes[same_class]) > IOU_THRESHOLD):
                continue
            row = compare_pair(cpu, device, i, i)
            if (row['box_iou'] >= min_iou and row.get('mask_iou', 1) >= MIN_MASK_IOU
                    and row['score_abs'] <= MAX_SCORE_DELTA):
                crossings.append(row)
                retained.append(i)
    strict = not missing and not remaining
    return {'pass': not remaining and len(missing) == len(crossings), 'strict_pass': strict,
            'matches': matched, 'threshold_crossings': crossings,
            'unmatched_reference': missing, 'unmatched_rt': sorted(remaining),
            'count': len(device.indices), 'rt_indices': device.indices, 'cpu_indices': cpu.indices}


def compare_tensor(cpu, device, classification):
    """Check raw graph output numerics. No task-specific decoding is implied."""
    require(np.isfinite(cpu).all() and np.isfinite(device).all(), 'Non-finite tensor')
    x, y = cpu.astype(np.float64).ravel(), device.astype(np.float64).ravel()
    norm = np.linalg.norm(x)
    other = np.linalg.norm(y)
    error = np.linalg.norm(x - y)
    cosine = float(x @ y / (norm * other)) if norm and other else float(error == 0)
    relative = float(error / max(norm, 1e-12))
    result = {'pass': cosine >= .99 and relative <= .10, 'cosine': cosine, 'relative_l2': relative,
              'max_abs': float(np.abs(x - y).max()), 'shape': list(cpu.shape)}
    if classification:
        result.update(cpu_top1=int(x.argmax()), rt_top1=int(y.argmax()))
        result['pass'] &= result['cpu_top1'] == result['rt_top1']
    return result


def annotate(out, image, candidates, names):
    ids = candidates.indices
    return save_images(out, image, candidates.boxes[ids], candidates.classes[ids],
                       candidates.scores[ids], [candidates.mask(i) for i in ids], names)


def verify(args):
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    require(image is not None and image.shape[:2] == (640, 640), 'Expected a 640x640 image')
    tensor, _ = letterbox(image, 640, 640)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=['CPUExecutionProvider'])
    metadata = session.get_modelmeta().custom_metadata_map
    raw = args.task == 'raw'
    classification = raw and metadata.get('task') == 'classify'
    outputs = session.run(['output0', 'output1'] if args.task == 'segmentation' else ['output0'],
                          {'images': tensor})
    reports = args.package / 'reports'
    out = reports / args.task
    out.mkdir(exist_ok=True)
    report = {'pass': True, 'model': args.model.name, 'task': args.task,
              'model_task': metadata.get('task', ''), 'paths': {}, 'cross_path': {}}
    panels, decoded = [], {}
    if not raw:
        names = ast.literal_eval(metadata.get('names', '{}'))
        if isinstance(names, list):
            names = dict(enumerate(names))
        cpu = decode(outputs[0], prototype=outputs[1][0] if len(outputs) == 2 else None)
        report.update(cpu_count=len(cpu.indices), thresholds={'box_iou': MIN_BOX_IOU, 'mask_iou': MIN_MASK_IOU,
                      'score': CONF_THRESHOLD, 'max_crossing_delta': MAX_SCORE_DELTA})
        if args.require_nonempty and not cpu.indices:
            report['pass'] = False
            report['error'] = 'Positive sample produced zero CPU detections'
        panels.append(('CPU ONNX FP32', annotate(out / 'cpu-reference', image, cpu, names)))
    for path in PATHS:
        directory = reports / path / 'frame0'
        try:
            filename = 'output_0.bin' if raw else 'prediction.bin'
            prediction = np.fromfile(directory / filename, np.float32).reshape(outputs[0].shape)
            if raw:
                result = compare_tensor(outputs[0], prediction, classification)
            else:
                prototype = None
                if len(outputs) == 2:
                    prototype = np.fromfile(directory / 'prototype.bin', np.float32).reshape(outputs[1].shape)[0]
                device = decode(prediction, directory, prototype)
                decoded[path] = device
                result = match(cpu, device, allow_crossings=True)
                result['same_prediction_nms_equal'] = True
                panels.append((path, annotate(out / path, image, device, names)))
                (out / path / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
        except (ValueError, OSError) as exc:
            result = {'pass': False, 'error': str(exc)}
        report['paths'][path] = result
        report['pass'] &= result['pass']
    if not raw:
        for first, second in (('fused-native', 'fused-ir'), ('baseline-native', 'baseline-ir'),
                              ('baseline-ir', 'fused-ir')):
            if first in decoded and second in decoded:
                result = match(decoded[first], decoded[second], min_iou=.99)
                report['cross_path'][first + '_vs_' + second] = result
                report['pass'] &= result['pass']
        panels.insert(3, ('Original image', image))
        save_panel(out / 'comparison_panel.png', panels)
    warnings = any(p.get('threshold_crossings') for p in report['paths'].values())
    report['status'] = ('PASS_WITH_WARNING' if warnings else 'PASS') if report['pass'] else 'FAIL'
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['pass'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'image', 'package'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--task', choices=['detection', 'segmentation', 'raw'], required=True)
    parser.add_argument('--require-nonempty', action='store_true')
    raise SystemExit(verify(parser.parse_args()))
