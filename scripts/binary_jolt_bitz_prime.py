"""BitZ P2 defect bound, P3 prime intervals and sampler replay."""

from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import math


def bad_prime_count(defect: int, low: int) -> int:
    """Largest k with low^k < 2^D: a nonzero |residual| < 2^D has at most k prime
    divisors that are at least `low`."""
    if defect == 0:
        return 0
    # low >= 2^floor(log2(low)), so any admissible k is at most this upper bound.
    first, last = 0, (defect - 1) // (low.bit_length() - 1)
    while first < last:
        mid = (first + last + 1) // 2
        if pow(low, mid).bit_length() <= defect:
            first = mid
        else:
            last = mid - 1
    return first


def log2_prime_lower(low: Fraction, high: Fraction) -> float:
    lo, hi = float(low), float(high)
    return math.log2(((hi-lo)-(hi/math.log(hi)+lo/math.log(lo))/80)/math.log(hi))


@lru_cache(None)
def prime_count_floor(low: Fraction, high: Fraction) -> int:
    """Certified floor of the section 9.1 bound at integral interval endpoints."""
    assert low.denominator == high.denominator == 1
    with localcontext() as context:
        context.prec = 80
        logs = [Decimal(x.numerator).ln() for x in (low, high)]
        (ll, lu), (hl, hu) = [(Fraction(x.next_minus()), Fraction(x.next_plus())) for x in logs]
    lower = ((high-low)-(high/hl+low/ll)/80)/hu
    upper = ((high-low)-(high/hu+low/lu)/80)/hl
    assert int(lower) == int(upper) and lower > 0, 'prime-count floor is unresolved'
    return int(lower)


def projection_grind(defect: int, low: Fraction, high: Fraction, floor=prime_count_floor) -> int:
    """Joint projection/composite price: k*2^128 <= floor(P0)*(2^g-1)."""
    k, primes, g = bad_prime_count(defect, math.ceil(low)), floor(low, high), 0
    while primes*((1 << g)-1) < k << 128:
        g += 1
    return g


def exact_q_grind(coefficient: int, q: int) -> int:
    """Least g >= 0 with 2^g * q >= 2^128 * coefficient (spec 9.1)."""
    g = 0
    while (q << g) < coefficient << 128:
        g += 1
    return g


def expected_grind_work(coefficient: int, low: Fraction, high: Fraction) -> Fraction:
    """E[2^g(q)] for q uniform on [low, high): a pricing model only."""
    total, g = Fraction(0), 0
    while True:
        threshold = Fraction(coefficient << 128, 1 << g)   # g suffices iff q >= threshold
        top = Fraction(coefficient << 128, 1 << (g-1)) if g else high
        a, b = max(low, threshold), min(high, top)
        if b > a:
            total += (b-a)*(1 << g)
        if threshold <= low:
            return total/(high-low)
        g += 1


def fq_sites(m: int, n: int, guards: int):
    """(coefficient, count) of every post-q Fq challenge boundary."""
    return [(m+1 if guards else m, 1), (2, m), (1, 1), (2, n)]


INTERVAL_CANDIDATES = (Fraction(1, 4), Fraction(3, 8), Fraction(1, 2), Fraction(5, 8), Fraction(3, 4))


def choose_interval(defect: int, m: int, n: int, r: int, guards: int = 1):
    """P3: minimize 2^g_proj + sum of expected post-q site work over the
    versioned candidates; ties go to the wider interval."""
    high = Fraction(1 << (128-r))
    best = None
    for frac in INTERVAL_CANDIDATES:
        low = high*frac
        gp = projection_grind(defect, low, high)
        work = (1 << gp if gp else 0) + sum(count*expected_grind_work(c, low, high)
                                             for c, count in fq_sites(m, n, guards))
        if best is None or work < best[0]:
            best = (work, frac, gp)
    return best


# ---- sampler replay (spec 9.2, 12.1, 13.2) ----------------------------------------------
MR_BASES, SAMPLER_CAP, DRAW_CAP = 70, 4096, 256
TD_PRIMES = tuple(p for p in range(3, 258) if all(p % d for d in range(2, p)))


def mr_test_mults(bits: int, worst: bool = False) -> int:
    """Modular products of one strong test a^(n-1) mod n, n < 2^bits, by a 4-bit
    sliding window: one squaring and seven products for the odd-power table,
    bits-1 squarings, and one product per window (bits/5 expected, bits/4 worst)."""
    return 8+(bits-1)+(math.ceil(bits/4) if worst else math.ceil((bits-1)/5))


@lru_cache(None)
def sampler_cost(low: Fraction, high: Fraction, bases: int = MR_BASES, liars: bool = True,
                 tails: bool = False, *, w_fq, w_perm, w_td, sponge_rate):
    """Expected verifier work, fail-closed limit, and a Chernoff bound on
    P(work > c * expected) for c in (2, 3), of replaying the interval sampler on
    [low, high), high a power of two. Squeezes cost w_perm*16/sponge_rate each."""
    m = (high-low)/2
    b = math.ceil(math.log2(m))
    tries = float((1 << b)/m)                       # expected squeezes per candidate
    k = float(m)/2**log2_prime_lower(low, high)       # E[candidates] <= m / #primes
    p = 1/k
    survive, divisions, stops = 1.0, 0.0, []       # stops[i]: P(first divisor is prime i)
    for d in TD_PRIMES:
        divisions, survive = divisions+survive, survive*(1-1/d)
        stops.append(survive*d/(d-1)/d)
    rho = (survive-p)/(1-p)                         # composite survives trial division
    bits = int(high).bit_length()-1
    lo, base_tries = float(low), 0.0                # E[2^bitlen(n-3)/(n-3)] over [low, high)
    for e in range(int(low).bit_length()-1, bits):
        a, z = max(lo, 2.0**e), 2.0**(e+1)
        base_tries += z*math.log(z/a)
    base_tries /= float(high-low)
    sq = float(w_perm)*16/sponge_rate
    test = float(w_fq)*mr_test_mults(bits)+sq*base_tries
    tests = rho*(4/3 if liars else 1)               # a liar continues with probability <= 1/4
    expected = (k*(sq*tries+w_td*divisions)+(k-1)*tests*test
                + bases*test-w_td*(divisions-len(TD_PRIMES)))
    worst_test = float(w_fq)*mr_test_mults(bits, True)
    limit = SAMPLER_CAP*(DRAW_CAP*sq+w_td*len(TD_PRIMES)+bases*(worst_test+DRAW_CAP*sq))

    def attempts(lam, cost, success):               # MGF of cost * Geometric(success)
        x = math.exp(lam*cost)
        return success*x/(1-(1-success)*x) if (1-success)*x < 1 else math.inf

    def tail(c):
        """min over k, lambda of P(K > k) + e^(-lambda c E) E[e^(lambda W_k)], where W_k,
        the prime's cost plus k composites' at the worst test cost, dominates the work
        given K <= k. Composites survive trial division with probability `survive` >= rho."""
        best = 1.0
        for k_max in range(int(k), SAMPLER_CAP+1, 8):
            rest = 1.0
            for step in range(1, 200):
                lam = step*2e-5
                one = math.exp(lam*worst_test)*attempts(lam, sq, 0.5)
                if one*0.25 >= 1:
                    break
                cand = attempts(lam, sq, float(m/(1 << b)))
                full = math.exp(lam*w_td*len(TD_PRIMES))
                td = sum(f*math.exp(lam*w_td*(j+1)) for j, f in enumerate(stops))
                comp = cand*(td+survive*full*0.75*one/(1-0.25*one))
                log_bound = (-lam*c*expected+k_max*math.log(comp)+math.log(cand*full)
                             + bases*math.log(one))
                rest = min(rest, math.exp(min(0.0, log_bound)))
            best = min(best, (1-p)**k_max+rest)
        return best
    return dict(expected=math.ceil(expected), limit=math.ceil(limit), candidates=k, divisions=divisions,
                composites=(k-1)*rho, tests=bases+(k-1)*tests,
                mults=round(bases*mr_test_mults(bits)+(k-1)*tests*mr_test_mults(bits)),
                tail={c: tail(c) for c in (2, 3)} if tails else None)


def is_probable_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    d, s = n-1, 0
    while d % 2 == 0:
        d, s = d//2, s+1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        x = pow(a, d, n)
        if x in (1, n-1):
            continue
        for _ in range(s-1):
            x = x*x % n
            if x == n-1:
                break
        else:
            return False
    return True


@lru_cache(None)
def fixed_prime(r: int):
    """P3: the largest Proth prime q0 = k*2^64+1 < 2^(128-r), with its witness."""
    k = (1 << (64-r))-1
    while not is_probable_prime((k << 64)+1):
        k -= 1
    q0 = (k << 64)+1
    witness = next(a for a in range(3, 1000) if pow(a, (q0-1)//2, q0) == q0-1)
    return k, q0, witness


def check_proth(k: int, q0: int, witness: int) -> bool:
    """Proth's theorem: q0 = k*2^s+1 with k < 2^s is prime iff some a has
    a^((q0-1)/2) = -1 mod q0."""
    s = 64
    return q0 == (k << s)+1 and 0 < k < 1 << s and pow(witness, (q0-1)//2, q0) == q0-1
