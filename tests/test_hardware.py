import unittest

from mlx_engine.errors import HardwareNotSupported
from mlx_engine.hardware import HardwareProfile, parse_chip_name, require_supported_hardware


class HardwareTests(unittest.TestCase):
    def test_parse_supported_chip_names(self):
        cases = [
            ("Apple M5 Max", 5, "Max"),
            ("M5 Ultra", 5, "Ultra"),
            ("Apple M6 Max", 6, "Max"),
            ("Apple M12 Ultra", 12, "Ultra"),
        ]
        for name, generation, tier in cases:
            with self.subTest(name=name):
                self.assertEqual(parse_chip_name(name), (generation, tier))

    def test_rejects_out_of_scope_chip_names(self):
        for name in ["Apple M5", "Apple M5 Pro", "Intel Xeon"]:
            with self.subTest(name=name), self.assertRaises(HardwareNotSupported):
                parse_chip_name(name)

    def test_parses_but_does_not_admit_m4_max(self):
        generation, tier = parse_chip_name("Apple M4 Max")
        profile = HardwareProfile(
            chip_name="Apple M4 Max",
            generation=generation,
            tier=tier,
            memory_bytes=128 * 2**30,
            cpu_count=16,
            machine="arm64",
            macos_version="27.0",
            metal_available=True,
        )
        with self.assertRaises(HardwareNotSupported):
            require_supported_hardware(profile)

    def test_requires_m5_max_floor(self):
        supported = HardwareProfile(
            chip_name="Apple M5 Max",
            generation=5,
            tier="Max",
            memory_bytes=128 * 2**30,
            cpu_count=16,
            machine="arm64",
            macos_version="27.0",
            metal_available=True,
        )
        self.assertIs(require_supported_hardware(supported), supported)

    def test_requires_macos_27_floor(self):
        unsupported = HardwareProfile(
            chip_name="Apple M5 Max",
            generation=5,
            tier="Max",
            memory_bytes=128 * 2**30,
            cpu_count=16,
            machine="arm64",
            macos_version="26.6",
            metal_available=True,
        )
        with self.assertRaises(HardwareNotSupported):
            require_supported_hardware(unsupported)


if __name__ == "__main__":
    unittest.main()
