import unittest

from scripts.check_lean_layout import violations


class LeanLayout(unittest.TestCase):
    # keep: (a) only the root escapes the size cap, and it still counts toward prefix groups
    def test_root_size_exemption(self):
        imports = "import Example\n" * 1_001
        files = {
            "BinaryJoltQed/BinaryJoltQed.lean": imports,
            "BinaryJoltQed/A/BinaryJoltQed.lean": imports,
            "BinaryJoltQed/BinaryExpr.lean": "",
            "BinaryJoltQed/BinaryFlow.lean": "",
        }
        self.assertEqual(
            [message.split(":")[0] for message in violations(files)],
            ["BinaryJoltQed/A/BinaryJoltQed.lean", "BinaryJoltQed"],
        )

    # keep: (a) public contract of the Lean layout check
    def test_rules(self):
        lines = lambda count: "x\n" * count
        files = {
            "BinaryJoltQed/A/Tests/Big.lean": lines(2_000),
            "BinaryJoltQed/A/Big.lean": lines(1_001),
            "BinaryJoltQed/A/Protocol.lean": "",
            "BinaryJoltQed/A/ProtocolExpr.lean": "",
            "BinaryJoltQed/A/ProtocolFlow.lean": "",
            "BinaryJoltQed/B/ShiftSound.lean": "",
            "BinaryJoltQed/B/ShiftDecode.lean": "",
            "BinaryJoltQed/B/ShiftComplete.lean": "",
        }
        self.assertEqual(
            [message.split(":")[0] for message in violations(files)],
            ["BinaryJoltQed/A/Big.lean", "BinaryJoltQed/B"],
        )


if __name__ == "__main__":
    unittest.main()
