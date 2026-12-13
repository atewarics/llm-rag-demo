import unittest

from rag import split_text


class SplitTextTests(unittest.TestCase):
    def test_splits_long_text_with_overlap(self):
        chunks = split_text("one two three four five six", chunk_size=12, overlap=4)

        self.assertEqual(chunks[0], "one two")
        self.assertEqual(chunks[1], "two three")
        self.assertEqual(chunks[2], "three four")
        self.assertEqual(chunks[3], "four five")
        self.assertEqual(chunks[4], "five six")

    def test_normalizes_whitespace_and_keeps_short_text(self):
        self.assertEqual(split_text("  first\n\tsecond  "), ["first second"])

    def test_long_unbroken_text_still_makes_progress(self):
        self.assertEqual(
            split_text("abcdefghijklmnop", chunk_size=5, overlap=1),
            ["abcde", "efghi", "ijklm", "mnop"],
        )

    def test_rejects_invalid_chunk_configuration(self):
        with self.assertRaises(ValueError):
            split_text("text", chunk_size=0)
        with self.assertRaises(ValueError):
            split_text("text", chunk_size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
