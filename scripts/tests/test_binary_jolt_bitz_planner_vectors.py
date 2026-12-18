"""Frozen-vector coverage, model isolation and stale-artifact rejection."""

import contextlib
from fractions import Fraction
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import binary_jolt_bitz_planner_vectors as vectors
from scripts.binary_jolt_bitz_planner import LayoutTooLarge, TraceExponentTooLarge, m_admission, proof


class SharedAdmissionTests(unittest.TestCase):
    def test_trace_exponent_cap_applies_before_planning(self):
        counts = {'MUL': 1}
        for planner in (m_admission, proof):
            with self.subTest(planner=planner.__name__):
                self.assertIsNotNone(planner(counts, 31))
                with self.assertRaises(TraceExponentTooLarge):
                    planner(counts, 32)

    # keep: (b) the whole-proof planner prices a bigint-only singleton as the base did
    def test_bigint_only_singleton_keeps_its_base_plan(self):
        for name in ('bn254_mul', 'secp256k1_mul'):
            with self.subTest(name=name):
                p = proof({name: 1}, 0)
                self.assertEqual((p['d'], p['bytes']), (0, 2480))

    def test_tight_fallback_for_a_scoped_division_corner(self):
        counts = {'REM': 4_194_305, 'DIV': 2_097_153, 'REMU': 2_097_150}
        primary = m_admission(counts, 24)
        self.assertIsNone(primary['shared_width'])
        self.assertEqual(primary['work'], 182_457)
        # One unit below the cheapest primary schedule forces the shared retry.
        self.assertEqual(m_admission(counts, 24, least_work=True)['work'], 71_546)
        p = m_admission(counts, 24, budget=71_545)
        self.assertEqual((p['m'], p['n'], p['shared_width']), (23, 32, 9))
        self.assertEqual(p['fq_multiplications'], 694)
        self.assertEqual(p['work'], 70_753)
        self.assertEqual(round(p['bytes']), 297_620)
        self.assertEqual([r for _, r, _ in p['levels']], [8] + [9] * 6 + [10, 10])

    def test_primary_census_overflow_cut_has_no_layout(self):
        counts = {'MUL': 5_559_379, 'MULHU': 5_171_967, 'DIVU': 1}
        self.assertEqual(m_admission(counts, 26)['n'], 32)
        with self.assertRaises(LayoutTooLarge):
            m_admission(counts, 26, log_n_max=31)


class ProjectionBoundaryTests(unittest.TestCase):
    # keep: (b) a reduced write must not prevent the next default sweep
    def test_bootstrap_short_tables_only_on_write(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tables.rs'
            reference = vectors.ROOT / 'scripts'
            planner = vectors.load_reference(reference)
            reduced = vectors.tables_text(planner, vectors.sources(planner, reference), 11)
            path.write_text(reduced)
            self.assertEqual(vectors.prepare_tables(path, write=False), (False, None))
            self.assertEqual(path.read_text(), reduced)
            self.assertEqual(vectors.prepare_tables(path), (True, vectors.TABLES.read_text()))
            self.assertEqual(path.read_bytes(), vectors.TABLES.read_bytes())
            self.assertEqual(vectors.prepare_tables(path), (True, None))

    def test_joint_prime_loss_adds_a_bit_at_a_projection_tie(self):
        planner = vectors.load_reference(vectors.ROOT / 'scripts')
        low, high = Fraction(1 << 116), Fraction(1 << 118)
        with patch.object(planner, 'prime_count_floor', return_value=1 << 127):
            self.assertEqual(planner.projection_grind(128, low, high), 2)
            self.assertEqual(planner.projection_grind(116, low, high), 0)

    def test_projection_excludes_a_product_equal_to_the_defect_bound(self):
        planner = vectors.load_reference(vectors.ROOT / 'scripts')
        low, high = 1 << 116, 1 << 118
        self.assertEqual(planner.bad_prime_count(116, low), 0)
        self.assertEqual(planner.bad_prime_count(232, low), 1)
        self.assertEqual(planner.projection_grind(232, Fraction(low), Fraction(high)), 17)
        self.assertEqual(planner.bad_prime_count(233, low), 2)


class PlannerVectorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = vectors.ROOT / 'scripts'
        cls.planner = vectors.load_reference(cls.reference)
        cls.hashes = vectors.sources(cls.planner, cls.reference)
        cls.data = vectors.vectors_data(cls.planner, cls.hashes)

    def test_every_case_and_generated_byte_matches_the_frozen_artifacts(self):
        frozen = json.loads(vectors.VECTORS.read_text())
        text = vectors.vectors_text(self.data)
        generated = json.loads(text)
        for key, value in frozen.items():
            if isinstance(value, list):
                with self.subTest(cases=key):
                    self.assertEqual(len(generated[key]), len(value))
                    self.assertEqual(generated[key], value)
        self.assertEqual(text, vectors.VECTORS.read_text())
        self.assertEqual(vectors.tables_text(self.planner, self.hashes), vectors.TABLES.read_text())

    def test_check_rejects_an_altered_vector(self):
        with tempfile.TemporaryDirectory(dir=vectors.ROOT) as directory:
            root = Path(directory)
            tables, fixture = root / 'tables.rs', root / 'vectors.json'
            tables.write_text(vectors.tables_text(self.planner, self.hashes))
            altered = json.loads(vectors.vectors_text(self.data))
            altered['schedules'][0]['input']['n'] += 1
            fixture.write_text(vectors.vectors_text(altered))
            stderr, stdout = io.StringIO(), io.StringIO()
            with (patch.object(vectors, 'TABLES', tables),
                  patch.object(vectors, 'VECTORS', fixture),
                  patch.object(vectors, 'load_reference', return_value=self.planner),
                  patch('sys.argv', ['vectors', '--check']),
                  contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout)):
                self.assertEqual(vectors.main(), 1)
            self.assertEqual(stdout.getvalue(), '')
            self.assertEqual(stderr.getvalue(), f'stale: {fixture.relative_to(vectors.ROOT)}\n')


if __name__ == '__main__':
    unittest.main()
