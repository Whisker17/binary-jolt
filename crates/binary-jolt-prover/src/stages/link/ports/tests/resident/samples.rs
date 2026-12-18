//! Evaluate the late relations directly from integer digits and word bits.
//! Each digit indicator is extended in the record variables separately.
//! Extending the whole integer equality instead would give the right Boolean
//! sum but a different polynomial after the first record bind.

use super::*;
use std::ops::Range;

struct Digit {
    bits: Range<usize>,
    mass: Vec<F128>,
}

impl Digit {
    fn values(&self) -> impl Iterator<Item = (usize, F128)> + '_ {
        self.mass
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, w)| !w.is_zero())
    }

    fn equality(&self, point: &[F128]) -> F128 {
        self.values()
            .map(|(v, w)| w * at(&point[self.bits.clone()], v))
            .sum()
    }
}

fn certificate(
    digits: &[Digit],
    point: &[F128],
    coefficients: &[MirrorCoefficients],
    used: F128,
) -> F128 {
    assert_eq!(digits.len(), coefficients.len());
    digits
        .iter()
        .zip(coefficients)
        .map(|(digit, beta)| {
            let unused = (F128::one() + used) * beta.padding * (F128::one() + digit.mass[0]);
            let Some(mirror) = beta.mirror else {
                return unused;
            };
            let r = &point[digit.bits.clone()];
            let reflected: F128 = digit
                .values()
                .map(|(v, w)| w * at(r, digit.mass.len() - 1 - v))
                .sum();
            let constant: F128 = r.iter().map(|&x| x * (F128::one() + x)).product();
            unused + mirror * (digit.equality(point) * reflected + constant)
        })
        .sum()
}

// At each digit enumerate the two incoming carries and all Boolean
// lane offsets in that digit. Only paths without final overflow contribute.
fn shifted(digits: &[Digit], lane: &[F128], ram: &[F128]) -> F128 {
    let mut state = [F128::one(), F128::zero()];
    for digit in digits {
        let offsets = &lane[digit.bits.start.min(lane.len())..digit.bits.end.min(lane.len())];
        let radix = digit.mass.len();
        let mut next = [F128::zero(); 2];
        for offset in 0..1 << offsets.len() {
            let lane_mass = at(offsets, offset);
            if lane_mass.is_zero() {
                continue;
            }
            for (base, mass) in digit.values() {
                for (carry, weight) in state.into_iter().enumerate() {
                    let sum = base + offset + carry;
                    next[sum / radix] +=
                        weight * mass * lane_mass * at(&ram[digit.bits.clone()], sum % radix);
                }
            }
        }
        state = next;
    }
    state[0]
}

fn overflow(digits: &[Digit], addend: usize) -> F128 {
    let mut carry = F128::zero();
    for digit in digits {
        let radix = digit.mass.len();
        let offset = (addend >> digit.bits.start) % radix;
        let mut next = F128::zero();
        for (v, weight) in digit.values() {
            if v + offset >= radix {
                next += weight;
            } else if v + offset == radix - 1 {
                next += weight * carry;
            }
        }
        carry = next;
    }
    carry
}

struct Sample<'a> {
    case: &'a Case,
    point: &'a [F128],
    lane: &'a [F128],
    record: &'a [F128],
    weights: Vec<F128>,
    bits: &'a [F128; 64],
}

impl Sample<'_> {
    fn word(&self, mut word: u64) -> F128 {
        let mut value = F128::zero();
        while word != 0 {
            value += self.bits[word.trailing_zeros() as usize];
            word &= word - 1;
        }
        value
    }

    fn column(&self, f: impl Fn(&PortRecord) -> F128) -> F128 {
        self.case
            .fixture
            .records
            .iter()
            .zip(&self.weights)
            .filter(|(row, w)| row.flavour.is_some() && !w.is_zero())
            .map(|(row, &w)| w * f(row))
            .sum()
    }

    fn flag(&self, h: usize) -> F128 {
        self.column(|row| F128::from_raw(u128::from(row.flavour == Some(h))))
    }

    fn live(&self) -> F128 {
        self.column(|row| F128::from_raw(u128::from(row.flavour.is_some())))
    }

    fn digits(&self, layout: &PointerLayout, value: impl Fn(&PortRecord) -> usize) -> Vec<Digit> {
        layout
            .chunks()
            .iter()
            .map(|chunk| {
                let bits = chunk.bits.clone();
                let radix = 1 << bits.len();
                let mut mass = vec![F128::zero(); radix];
                for (g, &weight) in self.weights.iter().enumerate() {
                    let integer = self.case.fixture.records.get(g).map_or(0, &value);
                    mass[(integer >> bits.start) % radix] += weight;
                }
                Digit { bits, mass }
            })
            .collect()
    }

    fn cycle(&self) -> Vec<Digit> {
        self.digits(&self.case.fixture.family.cycle, |row| row.cycle)
    }

    fn phi(&self, point: &[F128]) -> F128 {
        self.cycle()
            .iter()
            .map(|digit| digit.equality(point))
            .product()
    }

    fn base(&self, port: usize) -> Vec<Digit> {
        self.digits(&self.case.fixture.family.bases[port], |row| row.bases[port])
    }

    fn address(&self, port: usize) -> F128 {
        let origin = self.case.fixture.family.ram.lowest_address();
        let mut result = F128::zero();
        let mut state = [F128::one(), F128::zero()];
        for digit in self.base(port) {
            let shift = 3 + digit.bits.start;
            let radix = digit.mass.len();
            let offset = (origin >> shift) as usize % radix;
            let mut next = [F128::zero(); 2];
            for (carry, prior) in state.into_iter().enumerate() {
                for (v, mass) in digit.values() {
                    let sum = offset + v + carry;
                    next[sum / radix] += prior * mass;
                    result += prior * mass * self.word(((sum % radix) as u64) << shift);
                }
            }
            state = next;
        }
        let span = 1_u64 << (3 + RAM_BITS);
        let high = origin & !(span - 1);
        result + state[0] * self.word(high) + state[1] * self.word(high + span)
    }

    // (number of words, selected record mass) for each port of the fixture.
    fn port(&self, port: usize) -> (usize, F128) {
        match (
            &self.case.fixture.source,
            &self.case.fixture.family.selector,
        ) {
            (Source::Crossing(_), _) => (2, self.live()),
            (_, Selector::Tiles(_)) => (4, self.live()),
            (_, Selector::Flags) => match port {
                0 => (25, self.flag(0) + self.flag(1)),
                1 => (17, self.flag(1)),
                _ => panic!("unexpected Sponge port"),
            },
        }
    }

    fn port_sum(&self, relation: RecordRelation) -> F128 {
        let case = self.case;
        let draws = &case.draws;
        let points = &draws.points;
        let family = &case.fixture.family;
        let mut total = F128::zero();
        for port in 0..family.bases.len() {
            let (len, selected) = self.port(port);
            let digits = self.base(port);
            total += match relation {
                RecordRelation::PortBounds => {
                    selected * case.parameters.eta[port] * overflow(&digits, len - 1)
                }
                RecordRelation::PortOneHot => certificate(
                    &digits,
                    &points.a_ram,
                    &case.parameters.mirror[port],
                    selected,
                ),
                RecordRelation::PortAccess => {
                    let mask: F128 = (0..len).map(|lane| at(self.lane, lane)).sum();
                    let weight =
                        mask * draws.virtual_fold * eq(self.point, &draws.pushed[port]).unwrap();
                    selected * weight * shifted(&digits, self.lane, &points.a_ram)
                }
                _ => panic!("unexpected port sum"),
            };
        }
        total
            * match relation {
                RecordRelation::PortAccess => self.phi(&points.r_4),
                _ => eq(self.record, &case.parameters.tau).unwrap(),
            }
    }

    fn write(&self) -> F128 {
        let case = self.case;
        let points = &case.draws.points;
        let (writer, source) = match case.fixture.source {
            Source::Crossing(Family::StraddleStore) => (0, WordSource::Delta(0)),
            Source::Crossing(Family::StraddleLoad) => panic!("unexpected load write"),
            Source::Virtual(_) => {
                let writer = match case.fixture.family.selector {
                    Selector::Flags => 0,
                    Selector::Tiles(_) => case.fixture.family.bases.len() - 1,
                };
                (writer, WordSource::Increment(writer))
            }
        };
        let increment = self.live()
            * self.column(|row| {
                words(row, source)
                    .iter()
                    .enumerate()
                    .map(|(lane, &word)| at(self.lane, lane) * self.word(word))
                    .sum::<F128>()
            });
        let cycle = self.phi(&points.r_5)
            + case
                .parameters
                .mu
                .map_or_else(F128::zero, |mu| mu * self.phi(&points.r_4));
        let residual = case.parameters.mu_prime.map_or_else(F128::zero, |mu| {
            mu * view_scale(PortView::Out) * eq(self.point, &case.draws.pushed[writer]).unwrap()
        });
        increment * (shifted(&self.base(writer), self.lane, &points.a_ram) * cycle + residual)
    }

    fn crossing(&self, kind: Family, relation: RecordRelation) -> F128 {
        let router = self.case.draws.points.straddle.as_ref().unwrap();
        let link = router.link(kind).unwrap();
        let e = eq(self.record, &link.u).unwrap();
        match relation {
            RecordRelation::LinkWeights => {
                let joint: F128 = self
                    .weights
                    .iter()
                    .enumerate()
                    .take(self.case.fixture.records.len())
                    .map(|(g, &w)| w * at(&link.u, g))
                    .sum();
                at(self.lane, 0) * joint * self.phi(&router.r_3)
            }
            RecordRelation::LinkCount => self.live() * self.phi(&router.r_3),
            RecordRelation::OneHot => {
                e * certificate(
                    &self.cycle(),
                    &router.r_3,
                    self.case.parameters.mirror.last().unwrap(),
                    self.live(),
                )
            }
            RecordRelation::LinkTable => {
                let [k, a] = link.alpha;
                let base = self.column(|row| self.word(8 * row.bases[0] as u64));
                let public: F128 = self
                    .case
                    .fixture
                    .records
                    .iter()
                    .enumerate()
                    .map(|(g, row)| {
                        let pair = kind.pairs()[row.flavour.unwrap()];
                        at(&link.u, g)
                            * (k * kind_projection(pair.kind)
                                + a * self.word(u64::from(pair.offset)))
                    })
                    .sum();
                e * (public + a * self.live() * base)
            }
            _ => panic!("unexpected crossing relation"),
        }
    }

    fn relation(&self, relation: RecordRelation) -> F128 {
        match relation {
            RecordRelation::PortWrite => self.write(),
            RecordRelation::PortBounds
            | RecordRelation::PortOneHot
            | RecordRelation::PortAccess => self.port_sum(relation),
            _ => match self.case.fixture.source {
                Source::Crossing(kind) => self.crossing(kind, relation),
                Source::Virtual(_) => {
                    let link = &self.case.link.as_ref().unwrap().link;
                    let e = eq(self.record, &link.record).unwrap();
                    match relation {
                        RecordRelation::LinkWeights => {
                            e * self.live() * self.phi(self.case.draws.points.r_3.as_ref().unwrap())
                        }
                        RecordRelation::LinkAddr => {
                            e * link
                                .terms
                                .iter()
                                .map(|term| {
                                    let selected = match term.selector {
                                        LinkSelector::Flag(h) => self.flag(h),
                                        LinkSelector::Live => self.live(),
                                    };
                                    selected * term.coefficient * self.address(term.port)
                                })
                                .sum::<F128>()
                        }
                        _ => panic!("unexpected virtual link"),
                    }
                }
            },
        }
    }
}

pub(super) fn check(
    case: &Case,
    member: &PortMember,
    point: &[F128],
    round: usize,
    samples: &[F128],
) {
    let relation = member.check().relation();
    assert_eq!(samples.len(), member.check().degrees()[round] + 1);
    let lanes = point.len() - case.fixture.family.records;
    let bits = std::array::from_fn(|bit| at(&case.draws.points.r_bit, bit));
    let mut z = point.to_vec();
    for (s, &actual) in samples.iter().enumerate() {
        z[round] = F128::from_raw(s as u128);
        let mut expected = F128::zero();
        for suffix in 0..1_usize << (point.len() - round - 1) {
            for (i, coord) in z[round + 1..].iter_mut().enumerate() {
                *coord = F128::from_raw(((suffix >> i) & 1) as u128);
            }
            let (lane, record) = z.split_at(lanes);
            let weights = (0..1 << record.len()).map(|g| at(record, g)).collect();
            let sample = Sample {
                case,
                point: &z,
                lane,
                record,
                weights,
                bits: &bits,
            };
            expected += sample.relation(relation);
        }
        assert_eq!(actual, expected, "{relation:?} round {round} sample {s}");
    }
}
