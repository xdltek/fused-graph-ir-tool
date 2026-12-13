"""CPU preprocessing, class-aware NMS and mask reconstruction for image models."""
import cv2
import numpy as np

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45


def letterbox(image, height, width, mode="linear", maximum=255.0, dtype="float32"):
    """Resize with aspect ratio preserved and pad to the model input size."""
    h, w = image.shape[:2]
    gain = min(height / h, width / w)
    resized_w, resized_h = max(1, round(w * gain)), max(1, round(h * gain))
    left = (width - resized_w) // 2
    top = (height - resized_h) // 2
    resized = cv2.resize(image, (resized_w, resized_h), interpolation={"linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}[mode])
    padded = cv2.copyMakeBorder(
        resized, top, height - resized_h - top,
        left, width - resized_w - left, cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    # OpenCV BGR -> RGB; HWC -> NCHW; uint8 -> normalized float32.
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None],
                                dtype=np.float32) / np.float32(maximum)
    if dtype == "bf16":
        bits = tensor.view(np.uint32)
        tensor = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)
    return tensor, (gain, left, top, resized_w, resized_h)


def resize_rgb(image, height, width, mode='nearest', maximum=255.0, dtype='float32'):
    """Reference for graph Resize -> Identity -> scale; no letterbox."""
    interpolation = {'nearest': cv2.INTER_NEAREST, 'linear': cv2.INTER_LINEAR}[mode]
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    tensor = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1)[None],
                                dtype=np.float32) * np.float32(1.0 / maximum)
    if dtype == 'bf16':
        # UINT8 integers convert exactly; round normalized values to BF16/RNE.
        bits = tensor.view(np.uint32)
        tensor = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)
    gains = (width / image.shape[1], height / image.shape[0])
    return tensor, (gains, 0, 0, width, height)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def box_iou(box, boxes):
    intersection = np.maximum(np.minimum(box[2:], boxes[:, 2:]) -
                              np.maximum(box[:2], boxes[:, :2]), 0).prod(axis=1)
    area = np.maximum(box[2:] - box[:2], 0).prod()
    other = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area + other - intersection, 1e-7)


def cpu_nms(prediction, num_classes, limit):
    rows = prediction.T
    classes = rows[:, 4:4 + num_classes].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + classes]
    boxes = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2,
                            rows[:, :2] + rows[:, 2:4] / 2), axis=1)
    active = np.flatnonzero(scores >= CONF_THRESHOLD)
    require(len(active) <= 512, 'RT NMS active candidate limit exceeded: ' + str(len(active)))
    order = active[np.argsort(-scores[active], kind='stable')]
    keep = []
    while len(order) and len(keep) < limit:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        overlap = box_iou(boxes[i], boxes[rest])
        order = rest[(overlap <= IOU_THRESHOLD) | (classes[rest] != classes[i])]
    return keep, classes, scores, boxes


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
