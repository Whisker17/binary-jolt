#!/usr/bin/env python3
"""Certify the minimum joint Chernoff cap for the BitZ sampled-prime phase.

Let A(z)=z/(2-z) dominate one logical draw's raw range attempts and
C(z)=A(z)*3*A(z)/(4-A(z)) dominate a composite candidate and its rejecting
bases. The uncapped first-prime search has moment bounded by
M(z)=A(z)^71/(45-44*C(z)). Candidate and individual range caps, and accepting
a composite, can only stop the implemented search earlier. Thus its extra
raw-cap abort probability is at most M(z)/z^(N+1) at cap N. The certificate
adds the candidate and range exhaustion bounds before comparing with 2^-128.
"""

import argparse
from fractions import Fraction
from functools import lru_cache
import json
import unittest

PRIME_DENSITY = Fraction(1, 45)
RANGE_ACCEPT = Fraction(1, 2)
COMPOSITE_REJECT = Fraction(3, 4)
BASES = 70
CANDIDATES = 4096
RANGE_ATTEMPTS = 256


def model(z):
    """Return M(z) and its logarithmic derivative M'(z)/M(z), exactly."""
    one_draw = RANGE_ACCEPT * z / (1 - (1 - RANGE_ACCEPT) * z)
    draw_log_derivative = 1 / (z * (1 - (1 - RANGE_ACCEPT) * z))
    prime = one_draw ** (1 + BASES)
    reject = 1 - (1 - COMPOSITE_REJECT) * one_draw
    composite = one_draw * COMPOSITE_REJECT * one_draw / reject
    gap = 1 - (1 - PRIME_DENSITY) * composite
    if gap <= 0:
        return None
    composite_log_derivative = (1 + 1 / reject) * draw_log_derivative
    derivative = ((1 + BASES) * draw_log_derivative
                  + (1 - PRIME_DENSITY) * composite * composite_log_derivative / gap)
    return PRIME_DENSITY * prime / gap, derivative


def compare(moment, z, exponent, target):
    """Compare moment/z**exponent with target by integer cross-products."""
    left = moment.numerator * target.denominator * z.denominator ** exponent
    right = moment.denominator * target.numerator * z.numerator ** exponent
    return (left > right) - (left < right)


def bracket(exponent, precision):
    """Bracket the optimum using convexity of log(M(z)) in log(z)."""
    lo, hi = precision, 1005 * precision // 1000
    if model(Fraction(1))[1] >= exponent:
        return Fraction(1), Fraction(1)
    assert model(Fraction(hi, precision)) is None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        z = Fraction(mid, precision)
        result = model(z)
        if result is None or z * result[1] >= exponent:
            hi = mid
        else:
            lo = mid
    return Fraction(lo, precision), Fraction(hi, precision)


def check(cap, target):
    """Certify whether any Chernoff tilt proves this integer raw-draw cap."""
    precision = 10**9
    exponent = cap + 1
    while True:
        lower, upper = bracket(exponent, precision)
        moment = model(lower)[0]
        if compare(moment, lower, exponent, target) <= 0:
            return True, (lower, upper)
        # M increases. This lower bound over the minimizing bracket certifies
        # that the preceding integer cap cannot meet the requested budget.
        if compare(moment, upper, exponent, target) > 0:
            return False, (lower, upper)
        precision *= 10


def minimum_cap(target):
    lo, hi = 0, 1 << 15
    while not check(hi, target)[0]:
        hi *= 2
    assert not check(lo, target)[0]
    while hi - lo > 1:
        cap = (lo + hi) // 2
        if check(cap, target)[0]:
            hi = cap
        else:
            lo = cap
    assert check(hi, target)[0] and not check(hi - 1, target)[0]
    return hi


def ratio(value):
    return {'numerator': value.numerator, 'denominator': value.denominator}


@lru_cache(maxsize=None)
def certificate(budget_bits=128):
    """Return exact witnesses for all sampler aborts under the worst-case model."""
    if not isinstance(budget_bits, int) or budget_bits not in (40, 128):
        raise ValueError('supported honest abort budgets are 40 and 128 bits')
    target = Fraction(1, 1 << budget_bits)
    candidate_tail = (1 - PRIME_DENSITY)**CANDIDATES
    range_tail = Fraction(CANDIDATES * (BASES + 1), 1 << RANGE_ATTEMPTS)
    remaining = target - candidate_tail - range_tail
    cap = minimum_cap(remaining)
    accepted, witness = check(cap, remaining)
    predecessor, previous_witness = check(cap - 1, remaining)
    assert accepted and not predecessor
    expected = {128: (19788, 2474), 40: (6847, 856)}[budget_bits]
    phase_bytes = 8 + 16 * cap
    blocks = -(-phase_bytes // 128)  # transcript duplex rate in bytes
    assert (cap, blocks) == expected
    return {
        'method': 'joint Chernoff with exact rational optimization and integer comparisons',
        'scope': 'one honest sampled-prime invocation after its projection nonce passes',
        'budget_bits': budget_bits,
        'abort_budget': ratio(target),
        'worst_case_parameters': {
            'prime_density_lower_bound': ratio(PRIME_DENSITY),
            'composites_survive_trial_division': True,
            'range_acceptance_lower_bound': ratio(RANGE_ACCEPT),
            'composite_base_rejection_lower_bound': ratio(COMPOSITE_REJECT),
            'miller_rabin_bases': BASES,
            'candidate_cap': CANDIDATES,
            'attempts_per_uniform_integer': RANGE_ATTEMPTS,
        },
        'existing_abort_bounds': {
            'candidate_exhaustion': '(44/45)^4096',
            'range_exhaustion': '4096*71/2^256',
        },
        'raw_draw_cap': cap,
        'maximum_squeeze_bytes': phase_bytes,
        'maximum_rate_blocks': blocks,
        'rational_tilt_witness': ratio(witness[0]),
        'accepted_inequality': 'M(z)/z^(N+1)+(44/45)^4096+4096*71/2^256 <= 2^-budget_bits',
        'predecessor_minimizer_bracket': [ratio(value) for value in previous_witness],
        'predecessor_rejection': 'M(z_lo)/z_hi^N+(44/45)^4096+4096*71/2^256 > 2^-budget_bits',
    }


class PrimeCapTests(unittest.TestCase):
    def test_total_abort_minimum(self):
        self.assertEqual(certificate()['raw_draw_cap'], 19788)
        self.assertEqual(certificate()['maximum_rate_blocks'], 2474)
        self.assertEqual(certificate(40)['raw_draw_cap'], 6847)
        self.assertEqual(certificate(40)['maximum_rate_blocks'], 856)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            certificate(64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-bits', type=int, choices=(40, 128), default=128)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if args.test:
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(PrimeCapTests))
        return 0 if result.wasSuccessful() else 1
    print(json.dumps(certificate(args.budget_bits), sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
