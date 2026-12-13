#!/usr/bin/env python3
"""CPU regressions for image preprocessing and nonuniform box/mask restoration."""
import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from cpu_reference import resize_rgb, decode, letterbox
from verify_segmentation import restore

class ImageReferenceTest(unittest.TestCase):
    def test_rgb_resize_scale(self):
        image = np.zeros((2, 4, 3), np.uint8)
        image[0, 0] = [0, 128, 255]
        value, transform = resize_rgb(image, 4, 2)
        self.assertEqual(value.shape, (1, 3, 4, 2))
        np.testing.assert_array_equal(value[0, :, 0, 0], np.array([255, 128, 0], np.float32) * np.float32(1/255))
        self.assertEqual(transform, ((.5, 2.), 0, 0, 2, 4))

    def test_nonuniform_boxes_and_nonempty_masks(self):
        transform = ((.5, 2.), 0, 0, 2, 4)
        prediction = np.array([[1], [2], [2], [4], [1], [1]], np.float32)
        prototype = np.ones((1, 2, 1), np.float32)
        boxes = np.array([[0, 0, 2, 4]], np.float32)
        restored, masks = restore([0], prediction, prototype, boxes, transform, (2, 4, 3), (4, 2))
        np.testing.assert_array_equal(restored, [[0, 0, 4, 2]])
        self.assertEqual(masks[0].shape, (2, 4))
        self.assertTrue(masks[0].all())
        result = decode(prediction[None], prototype[None], (2, 4, 3), (4, 2), transform)
        np.testing.assert_array_equal(result[0], [[0, 0, 4, 2]])
        self.assertTrue(result[3][0].all())

    def test_letterbox_fill_and_inverse_geometry(self):
        image = np.full((2, 4, 3), 255, np.uint8)
        tensor, transform = letterbox(image, 8, 4)
        self.assertEqual(transform, (1.0, 0, 3, 4, 2))
        np.testing.assert_array_equal(tensor[0, :, 3:5], 1.0)
        np.testing.assert_allclose(tensor[0, :, :3], np.float32(114/255))
        prediction = np.array([[2], [4], [4], [2], [1], [1]], np.float32)
        prototype = np.ones((1, 4, 2), np.float32)
        restored, masks = restore([0], prediction, prototype, np.array([[0, 3, 4, 5]], np.float32), transform, image.shape, (8, 4))
        np.testing.assert_array_equal(restored, [[0, 0, 4, 2]])
        self.assertTrue(masks[0].all())
        horizontal, t = letterbox(np.full((4, 2, 3), 255, np.uint8), 4, 8)
        self.assertEqual(t, (1.0, 3, 0, 2, 4))
        np.testing.assert_allclose(horizontal[0, :, :, :3], np.float32(114/255))

    def test_legacy_letterbox_still_supported(self):
        value, transform = letterbox(np.zeros((2, 4, 3), np.uint8), 4, 4)
        self.assertEqual(value.shape, (1, 3, 4, 4))
        self.assertIsInstance(transform[0], float)
        self.assertEqual(transform[1:3], (0, 1))

if __name__ == '__main__':
    unittest.main()
