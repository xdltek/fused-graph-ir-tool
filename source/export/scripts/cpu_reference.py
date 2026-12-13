"""CPU preprocessing, class-aware NMS and mask reconstruction for YOLO segmentation."""
import cv2
import numpy as np

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 100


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


def class_aware_nms(boxes, scores, classes):
    """Greedy NMS on xyxy boxes; boxes of different classes do not suppress."""
    order = scores.argsort()[::-1]
    keep = []
    area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    while order.size and len(keep) < MAX_DETECTIONS:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        intersection = np.prod(np.maximum(rb - lt, 0), axis=1)
        iou = intersection / np.maximum(area[i] + area[rest] - intersection, 1e-7)
        order = rest[(iou <= IOU_THRESHOLD) | (classes[rest] != classes[i])]
    return np.asarray(keep, dtype=np.int64)


def decode(prediction, prototypes, image_shape, input_shape, transform):
    """Decode YOLO-seg raw outputs (no objectness channel or built-in NMS)."""
    rows = prediction[0].T
    channels = prototypes.shape[1]
    num_classes = rows.shape[1] - 4 - channels
    if num_classes <= 0:
        raise ValueError("Unexpected YOLO segmentation output layout")
    classes = rows[:, 4:4 + num_classes].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + classes]
    selected = scores >= CONF_THRESHOLD
    rows, scores, classes = rows[selected], scores[selected], classes[selected]
    boxes = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2,
                            rows[:, :2] + rows[:, 2:4] / 2), axis=1)
    keep = class_aware_nms(boxes, scores, classes)
    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    coefficients = rows[keep, 4 + num_classes:]
    gain, left, top, resized_w, resized_h = transform
    gain_x, gain_y = gain if isinstance(gain, (tuple, list)) else (gain, gain)
    h, w = image_shape[:2]
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / gain_x).clip(0, w)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / gain_y).clip(0, h)
    masks = []
    for box, coefficient in zip(boxes, coefficients):
        # Reconstruct logits, remove letterbox padding, restore original size.
        logits = (coefficient @ prototypes[0].reshape(channels, -1)).reshape(
            prototypes.shape[2:])
        logits = cv2.resize(logits, (input_shape[1], input_shape[0]))
        logits = logits[top:top + resized_h, left:left + resized_w]
        mask = cv2.resize(logits, (w, h)) > 0  # sigmoid(logit) > 0.5
        x1, y1, x2, y2 = box
        mask &= ((np.arange(w)[None, :] >= x1) &
                 (np.arange(w)[None, :] < x2) &
                 (np.arange(h)[:, None] >= y1) &
                 (np.arange(h)[:, None] < y2))
        masks.append(mask)
    return boxes, scores, classes, masks
