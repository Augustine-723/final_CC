import unittest
import numpy as np
from src.frame_stack import FrameStack
from src.observations import native_to_frame, dqn_input, recurrent_input


class TestObservation(unittest.TestCase):
    def test_order_and_reset(self):
        h = FrameStack()
        frame = lambda v: np.full((84, 84), v, dtype=np.uint8)
        h.reset(frame(10))
        for v in (20, 30, 40, 50):
            stack = h.append(frame(v))
        np.testing.assert_array_equal(stack[:, 0, 0], [20, 30, 40, 50])
        stack[:] = 0
        self.assertEqual(h.state()[0, 0, 0], 20)
        self.assertTrue(np.all(h.reset(frame(99)) == 99))

    def test_layouts(self):
        stack = np.stack([np.full((84, 84), v, np.uint8) for v in (0, 85, 170, 255)])
        cnn = dqn_input(stack)
        rnn = recurrent_input(stack)
        self.assertEqual(cnn.shape, (84, 84, 4))
        self.assertEqual(rnn.shape, (4, 84, 84, 1))
        self.assertEqual(cnn.dtype, np.float32)
        np.testing.assert_allclose(cnn[0, 0], [0, 1/3, 2/3, 1])
        np.testing.assert_allclose(rnn[:, 0, 0, 0], cnn[0, 0])
        self.assertEqual(dqn_input(stack[None]).shape, (1, 84, 84, 4))

    def test_native_axes(self):
        native = np.zeros((1, 84, 84), dtype=np.uint8)
        native[0, 5, 10] = 99
        self.assertEqual(native_to_frame(native)[10, 5], 99)


if __name__ == "__main__":
    unittest.main()
