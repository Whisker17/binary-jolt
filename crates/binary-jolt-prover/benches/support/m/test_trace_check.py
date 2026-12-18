"""Chronology and memory regressions for streaming Chrome trace validation."""

import json
from pathlib import Path
import tracemalloc
import unittest
from unittest import mock

import trace_check as validator


class RepeatedText:
    """A virtual large field, so the fixture itself does not allocate that field."""

    def __init__(self, prefix, character, count, suffix):
        self.prefix, self.character, self.count, self.suffix = prefix, character, count, suffix
        self.position = 0
        self.returned = 0
        self.read_sizes = []
        self.length = len(prefix) + count + len(suffix)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, size=-1):
        if not 0 < size <= validator.BUFFER_SIZE:
            raise AssertionError(f"unbounded read: {size}")
        self.read_sizes.append(size)
        start, end = self.position, min(self.position + size, self.length)
        self.position = end
        parts = []
        for offset, length, text in ((0, len(self.prefix), self.prefix),
                                     (len(self.prefix), self.count, None),
                                     (len(self.prefix) + self.count, len(self.suffix), self.suffix)):
            left, right = max(start, offset), min(end, offset + length)
            if left < right:
                parts.append(self.character * (right - left) if text is None
                             else text[left - offset:right - offset])
        result = "".join(parts)
        self.returned += len(result)
        return result


class StreamingTraceTests(unittest.TestCase):
    completed = '{"name":"prove","ph":"X","ts":0,"dur":1}'

    def check(self, source):
        with mock.patch.object(Path, "open", return_value=source):
            validator.check_trace(Path("virtual-trace.json"))

    def events(self, rows):
        return RepeatedText(json.dumps(rows), "", 0, "")

    def test_child_cannot_end_after_its_parent(self):
        rows = [{"name": "outer", "ph": "B", "pid": 1, "tid": 2, "ts": 10},
                {"name": "inner", "ph": "B", "pid": 1, "tid": 2, "ts": 12},
                {"ph": "E", "pid": 1, "tid": 2, "ts": 20},
                {"ph": "E", "pid": 1, "tid": 2, "ts": 15}]
        with self.assertRaisesRegex(ValueError, "timestamp regresses"):
            self.check(self.events(rows))

    def test_nested_starts_and_siblings_follow_the_last_child_end(self):
        def begin(time):
            return {"name": "span", "ph": "B", "pid": 1, "tid": 2, "ts": time}
        def end(time):
            return {"ph": "E", "pid": 1, "tid": 2, "ts": time}
        for rows in ([begin(10), begin(9), end(12), end(15)],
                     [begin(10), begin(12), end(11), end(15)],
                     [begin(10), begin(12), end(20), begin(19), end(21), end(22)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.check(self.events(rows))
        valid = [begin(10), begin(12), end(20), begin(20), end(21), end(21)]
        self.check(self.events(valid))
        independent = [begin(10), {**begin(0), "tid": 3}, {**end(1), "tid": 3}, end(10)]
        self.check(self.events(independent))
        self.check(self.events([begin(10), end(10), begin(0), end(1)]))

    def test_impossible_string_times_fail_before_reading_the_large_field(self):
        for field in ("ts", "dur"):
            prefix = '[{"name":"prove","ph":"X",' + json.dumps(field) + ':"'
            source = RepeatedText(prefix, "x", 16 * validator.BUFFER_SIZE, '"}]')
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "must be numeric"):
                self.check(source)
            self.assertLessEqual(source.returned, validator.BUFFER_SIZE)
            self.assertLess(source.returned, source.length)

    def test_retained_numeric_and_identity_fields_have_a_fixed_capture_bound(self):
        for field in ("ts", "dur", "pid", "tid", "name", "ph"):
            prefix = '[{' + json.dumps(field) + ':1'
            source = RepeatedText(prefix, "0", 16 * validator.BUFFER_SIZE, '}]')
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(source)
            self.assertLessEqual(source.returned, validator.BUFFER_SIZE)
        for field in ("pid", "tid"):
            source = RepeatedText('[{' + json.dumps(field) + ':"', "x",
                                  16 * validator.BUFFER_SIZE, '"}]')
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "identity exceeds"):
                self.check(source)
            self.assertLessEqual(source.returned, validator.BUFFER_SIZE)

    def test_large_discarded_number_is_grammar_checked_with_bounded_memory(self):
        source = RepeatedText('{"metadata":1', "0", 16 * validator.BUFFER_SIZE,
                              ',"traceEvents":[' + self.completed + ']}')
        tracemalloc.start()
        try:
            self.check(source)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(source.returned, source.length)
        self.assertLess(peak, 8 * validator.BUFFER_SIZE)
        self.assertGreater(len(source.read_sizes), 16)

    def test_discarded_scalar_grammar_is_checked_even_after_a_completed_span(self):
        prefix = '{"traceEvents":[' + self.completed + '],"metadata":'
        valid = ["-0", "0.01", "1e+03", "-1.25E-02", "true", "false", "null",
                 "1" + "0" * 1000, "0." + "0" * 1000 + "1e+" + "9" * 1000]
        invalid = ["01", "-01", "1.", "1e", "1e+", "--1", "truefalse", "nul",
                   "NaN", "Infinity", "0x10", ".1", "-.1", "[1,]", '{"x":1,}']
        with mock.patch.object(validator, "BUFFER_SIZE", 7):
            for token in valid:
                with self.subTest(token=token[:30]):
                    self.check(RepeatedText(prefix + token, "", 0, "}"))
            for token in invalid:
                with self.subTest(token=token), self.assertRaises(ValueError):
                    self.check(RepeatedText(prefix + token, "", 0, "}"))
            for tail in ("", " trailing", "[]"):
                source = RepeatedText(prefix, "1", 1000, tail)
                with self.subTest(tail=tail), self.assertRaises(ValueError):
                    self.check(source)


if __name__ == "__main__":
    unittest.main()
