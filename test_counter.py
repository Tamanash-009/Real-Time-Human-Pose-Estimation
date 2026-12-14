import unittest
from curl_counter import CurlCounter


class Repetitions(unittest.TestCase):
    def test_sequences(self):
        for expected, series in [
            (0, [35, 30, 155, 150]),
            (0, [160, 160, 80, 155, 155]),
            (0, [160, 160, 40, 155, 155]),
            (0, [160, 160, 40, 40, None, 160, 160]),
            (1, [145, 145, 110, 40, 40, 35, 110, 145, 145, 145]),
            (2, [150, 150, 35, 35, 145, 145] * 2),
        ]:
            with self.subTest(series=series):
                counter = CurlCounter()
                for angle in series:
                    counter.update(angle)
                self.assertEqual(counter.count, expected)
