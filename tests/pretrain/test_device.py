import unittest

from bloom.pretrain.train import resolve_device


class DeviceResolutionTests(unittest.TestCase):
    def test_unindexed_cuda_uses_local_rank(self):
        self.assertEqual(resolve_device("cuda", 1, True), "cuda:1")

    def test_explicit_devices_are_preserved(self):
        for device in ("cuda:0", "cpu", "mps"):
            self.assertEqual(resolve_device(device, 1, True), device)

    def test_automatic_selection(self):
        self.assertEqual(resolve_device(None, 2, True), "cuda:2")
        self.assertEqual(resolve_device(None, 0, False), "cpu")


if __name__ == "__main__":
    unittest.main()
