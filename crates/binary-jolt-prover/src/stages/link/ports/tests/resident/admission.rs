use super::*;
use crate::continuation::port_events;
use crate::stages::link::ports::engine::PortFamilyEngine;
use binary_jolt_isa::PortWords;
use binary_jolt_kernels::memory::ports::RamPortAccess;
use binary_jolt_verifier::stages::reduce::cycles::{
    BitsReduction, BitsReductionChallenges, BitsReductionOutputClaims,
};
use common::jolt_device::{MemoryConfig, MemoryLayout};

// keep: (e) each crossing count and each live field is bound independently of the other family's claims
#[test]
fn changed_crossing_records_and_counts_fail() {
    type Change = fn(&mut PortRecord);

    for case in &cases(crossings(), true, HashSuite::Sha3_256) {
        let check = |records: &[PortRecord], targets: &[F128], changed: Option<RecordRelation>| {
            let bank = case.bank(records);
            let sums = sums(&bank.provers);
            let (_, verdict) = prove_and_verify(&case.draws, &case.members, bank.provers, targets);
            if let Some(relation) = changed {
                let index = case
                    .members
                    .iter()
                    .position(|m| m.check().relation() == relation)
                    .unwrap();
                assert_ne!(sums[index], targets[index], "{relation:?}");
                assert!(
                    matches!(&verdict, Err(VerifierError::StageClaimSumcheckFailed { stage, .. }) if stage == "reduce.ports"),
                    "{verdict:?}"
                );
            } else {
                assert_eq!(sums, targets);
                verdict.unwrap();
            }
        };
        let honest = &case.fixture.records;
        check(honest, &case.targets, None);
        let mut changed = case.targets.clone();
        changed[1] += F128::one();
        check(honest, &changed, Some(RecordRelation::LinkCount));
        let mut swapped = honest.clone();
        swapped.swap(0, 1);
        check(&swapped, &case.targets, Some(RecordRelation::LinkWeights));
        check(&honest[..2], &case.targets, Some(RecordRelation::LinkCount));
        let mut tail = honest.clone();
        tail.push(dead(1));
        tail[3].bases[0] = 1;
        check(&tail, &case.targets, Some(RecordRelation::PortOneHot));
        let mutations: [(RecordRelation, Change); 3] = [
            (RecordRelation::LinkCount, |r| r.cycle ^= 1),
            (RecordRelation::PortAccess, |r| r.bases[0] ^= 1),
            (RecordRelation::LinkTable, |r| r.bases[0] ^= 2),
        ];
        if case.fixture.family.lowering.writes() {
            for lane in 0..2 {
                let mut records = honest.clone();
                records[0].words[0].1[lane] ^= 1;
                check(&records, &case.targets, Some(RecordRelation::PortWrite));
            }
        }
        let mut relabelled = crossing(case.fixture.family.lowering.straddle_family().unwrap(), 3);
        let kind = relabelled.family.lowering.straddle_family().unwrap();
        let entries = RecordEntries::new([1, 2, 3].map(|h| {
            RecordEntry::new(
                RecordType::straddle(kind.pairs()[h]).unwrap(),
                if h == 1 { 2 } else { 1 },
                Some(1),
            )
            .unwrap()
        }))
        .unwrap();
        relabelled.family.selector = Selector::Tiles(TileTable::straddle(&entries, kind).unwrap());
        let draws = &case.draws;
        let family = &relabelled.family;
        let reads = draws.reads(family);
        let members = family_members(
            family,
            &reads,
            &case.parameters,
            draws.virtual_fold,
            draws.fields(family),
        )
        .unwrap();
        let bank = draws
            .witness(family, honest, &case.push())
            .family(&members.iter().collect::<Vec<_>>())
            .unwrap();
        assert_ne!(sums(&bank.provers)[2], case.targets[2]);
        let (_, verdict) = prove_and_verify(draws, &members, bank.provers, &case.targets);
        assert!(verdict.is_err());
        for (relation, change) in mutations {
            let mut records = honest.clone();
            change(&mut records[0]);
            check(&records, &case.targets, Some(relation));
        }
    }
}

fn memory() -> MemoryLayout {
    MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..MemoryConfig::default()
    })
    .unwrap()
}

// keep: (e) Sponge writers require exactly one delta per old word, even when every delta is zero
#[test]
fn sponge_writer_extent() {
    use crate::continuation::ChunkingError;
    let io = memory();
    let family = RamPortPlan::family(PortCall::Keccak(KeccakCall::KeccakF));
    for len in [24, 25, 26] {
        let ports = [PortWords {
            first_address: io.get_lowest_address(),
            pre_words: (0..25).map(before).collect(),
            xor_deltas: Some(vec![0; len]),
        }];
        let result = port_events(&io, 7, vec![(8, family, &ports)]);
        if len != 25 {
            assert!(matches!(result, Err(ChunkingError::Dimension)));
            continue;
        }
        let (_, events) = result.unwrap();
        let words: Vec<_> = events.collect();
        assert_eq!(words.len(), 25);
        for (lane, (cycle, word)) in words.into_iter().enumerate() {
            let id = word.id;
            assert_eq!(
                (cycle, id.family, id.record, id.port, id.lane),
                (1, family, 0, 0, lane)
            );
            let old = Some(before(lane));
            assert_eq!(word.access, RamPortAccess::Write { old, delta: 0 });
        }
    }
}

// keep: (e) interleaved families have independent ranks and both lanes retain their direction even for a zero delta
#[test]
fn crossing_identity_and_rank() {
    use binary_jolt_kernels::memory::ports::{RamPortError, RamPortEvents, RamPortWord};
    let io = memory();
    let ports = Family::ALL.map(|kind| {
        [PortWords {
            first_address: io.get_lowest_address() + 8 * 15,
            pre_words: vec![before(15); 2],
            xor_deltas: (kind == Family::StraddleStore).then(|| vec![0; 2]),
        }]
    });
    let calls = (0..4)
        .map(|cycle| {
            let slot = cycle % 2;
            (cycle, Family::ALL[slot].ram_port_id(), &ports[slot][..])
        })
        .collect();
    let (_, events) = port_events(&io, 0, calls).unwrap();
    let events = events.collect::<Vec<_>>();
    assert_eq!(events.len(), 8);
    let admitted = RamPortEvents::new_straddles(4, 32, events.clone()).unwrap();
    for (index, &(cycle, word)) in events.iter().enumerate() {
        assert_eq!(cycle, index / 2);
        assert_eq!(word.id.record, cycle / 2);
        assert_eq!(admitted.at(cycle)[index % 2], word);
        for change in [
            |w: &mut RamPortWord| w.id.family ^= 1,
            |w: &mut RamPortWord| w.id.port ^= 1,
            |w: &mut RamPortWord| w.id.lane ^= 1,
            |w: &mut RamPortWord| w.id.record ^= 1,
            |w: &mut RamPortWord| w.address ^= 1,
            |w: &mut RamPortWord| {
                w.access = match w.access {
                    RamPortAccess::Read { old } => RamPortAccess::Write { old, delta: 0 },
                    RamPortAccess::Write { old, .. } => RamPortAccess::Read { old },
                }
            },
        ] {
            let mut changed = events.clone();
            change(&mut changed[index].1);
            assert!(
                matches!(RamPortEvents::new_straddles(4, 32, changed), Err(RamPortError::Straddle { cycle: at }) if at == cycle)
            );
        }
    }
}

// keep: (c) zero counts preserve occupied links, only the first link sends the shared code and address
#[test]
fn straddle_link_sources() {
    use binary_jolt_verifier::stages::router::cycles::straddle::{
        StraddleFamilyValues, StraddleValues,
    };

    let [code, address] = [7, 11].map(F128::from_raw);
    for occupied in [[false, false], [true, false], [false, true], [true, true]] {
        let draws = StraddleDraws::draw(
            occupied.map(|yes| yes.then_some(2)),
            &mut recorded_fixture(b"rf-straddle-sources"),
        )
        .unwrap();
        let values = StraddleValues {
            cells: occupied.contains(&true).then_some([code, address]),
            families: std::array::from_fn(|i| {
                occupied[i].then_some(StraddleFamilyValues {
                    count: F128::zero(),
                    link: F128::from_raw(19 + i as u128),
                    weight: F128::from_raw(23 + i as u128),
                })
            }),
        };
        let point = vec![F128::zero(); CYCLE_BITS];
        let members = values.members(&draws, CYCLE_BITS).unwrap();
        let mut members = members.iter().enumerate();
        let mut shared = values.cells;
        for (slot, kind) in Family::ALL.into_iter().enumerate() {
            let Some(bound) = values.bound(kind) else {
                continue;
            };
            assert_eq!(bound.count, F128::zero());
            let (index, member) = members.next().unwrap();
            let [k, a] = draws.links[slot].as_ref().unwrap().alpha;
            let mut expected = shared.take().into_iter().flatten().collect::<Vec<_>>();
            expected.push(bound.weights);
            assert_eq!(member.output_claims(), expected);
            assert_eq!(member.input_claim(), bound.link);
            let terminal = member.expected_final_claim(&point).unwrap();
            assert_eq!(terminal, bound.weights * (k * code + a * address));
            let mut changed = draws.clone();
            changed.links[slot].as_mut().unwrap().alpha[1] += F128::one();
            let altered = values.members(&changed, CYCLE_BITS).unwrap();
            assert_eq!(
                altered[index].expected_final_claim(&point).unwrap() + terminal,
                bound.weights * address
            );
        }
        assert!(members.next().is_none());
    }
}

// keep: (e) an occupied load owns Inc even when the class link would otherwise send it
#[test]
fn competing_inc_owners_fail() {
    use binary_jolt_verifier::proof::LinkPresence;
    use binary_jolt_verifier::stages::router::cycles::ports::{
        ClassLink, ClassLinkValues, IncOwner, PortLinkValues, PortLinks,
    };

    let links = PortLinks {
        flags: Vec::new(),
        classes: vec![ClassLink::new(BigintFlavour::from_index(0).unwrap(), 2).unwrap()],
    };
    let owner = |load: bool| {
        let exponents: Vec<_> = CONFIG
            .family_slots()
            .map(|kind| {
                u8::from(
                    kind == Family::StraddleStore.kind()
                        || (load && kind == Family::StraddleLoad.kind()),
                )
            })
            .collect();
        links.inc_owner(LinkPresence::of_exponents(CONFIG, &exponents))
    };
    let mut values = PortLinkValues {
        flags: Vec::new(),
        classes: vec![ClassLinkValues {
            z_link: F128::one(),
            weight: F128::one(),
        }],
        inc_link: None,
    };
    let both = owner(true);
    assert_eq!(both, Some(IncOwner::Existing));
    assert!(values.matches(&links, both));
    values.inc_link = Some(F128::one());
    assert!(!values.matches(&links, both));
    let store = owner(false);
    assert_eq!(store, Some(IncOwner::Class));
    assert!(values.matches(&links, store));
}

struct AddressReduction {
    bits: BitsReduction<F128>,
    challenges: BitsReductionChallenges<F128>,
    columns: BitsReductionOutputClaims<F128>,
}

impl HostedMember for AddressReduction {
    fn degrees(&self) -> &[usize] {
        &[2, 2]
    }

    fn input_claim(&self) -> F128 {
        self.challenges.straddle.as_ref().unwrap().value
    }

    fn output_claims(&self) -> &[F128] {
        &self.columns.columns
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        use jolt_verifier::stages::relations::ConcreteSumcheck;

        let inputs = self.bits.input_points();
        let outputs = self.bits.derive_opening_points(point, &inputs)?;
        self.bits
            .expected_output(&inputs, &self.columns, &outputs, &self.challenges)
    }
}

// keep: (e) the shared Address reduction binds both the position and RAM digits to one coefficient
#[test]
fn wrong_shared_address_coefficient_fails() {
    use binary_jolt_kernels::link::ProductTerm;
    use binary_jolt_verifier::points::{ram_address, WordLift};
    use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
    use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::BitsColumnClaim;
    use jolt_protocol_traits::claims::SumcheckChallenges;

    let layout = ram(8);
    let mut fields = random_fields(0xface_1984);
    let x: Vec<_> = fields.by_ref().take(SHORT_VARIABLES).collect();
    let r_3: Vec<_> = fields.by_ref().take(2).collect();
    let gamma = fields.next().unwrap();
    let zero = F128::zero();
    let one = F128::one();
    let bits = BitsReduction::new(&layout, r_3.clone(), vec![zero; 2], x.clone()).unwrap();
    let address = |word| lift(word, &x[..6]).unwrap();
    let target = [0, 1, 8, 9]
        .into_iter()
        .enumerate()
        .map(|(row, word)| at(&r_3, row) * address(word))
        .sum::<F128>();
    let factor = |values| FamilyFactor {
        low: 0..2,
        high: 2..2,
        values,
        tail: Vec::new(),
    };
    let factors = vec![
        factor((0..4).map(|row| at(&r_3, row)).collect()),
        factor(vec![zero, one, zero, one]),
        factor(vec![zero, zero, one, one]),
    ];
    let view = FamilyMember {
        offset: 0,
        columns: vec![0, 1, 2],
        terms: [1, 8]
            .into_iter()
            .enumerate()
            .map(|(index, word)| ProductTerm {
                coefficient: gamma * address(word),
                factors: vec![0, index + 1],
            })
            .collect(),
    };
    let shape = FamilyShape {
        lanes: 2,
        records: 0,
        live: 1,
    };
    let kernel =
        PortFamilyEngine::build(shape, factors, vec![vec![0], vec![1], vec![2]], vec![view])
            .unwrap()
            .pop()
            .unwrap();
    assert_eq!(kernel.initial_sum().unwrap(), gamma * target);
    let prover = PortProver {
        relation: RecordRelation::PortAccess,
        kernel,
        degrees: vec![2, 2],
        opened: vec![1, 2],
    };
    let schedule = HostSchedule::standalone(&[prover.degrees()])
        .unwrap()
        .into_schedule();
    let transcript = || recorded_fixture(b"rf-address");
    let (proof, outcomes) =
        prove_standalone(vec![Box::new(prover)], schedule.clone(), &mut transcript()).unwrap();

    let pos = layout.pos_ra()[0];
    let word = WordLift::new(&x[..6]).unwrap();
    let mut columns = vec![zero; bits.columns()];
    let mut support = Vec::new();
    for (digit, &value) in [pos, layout.ram_ra()[0]]
        .into_iter()
        .zip(&outcomes[0].output_claims)
    {
        let index = usize::from(digit.start());
        let mut basis = vec![zero; bits.columns()];
        basis[index] = one;
        let weight = ram_address(pos, layout.ram_ra(), &word, &basis).unwrap();
        support.push((index, gamma * weight));
        columns[index] = value;
    }
    let mut challenges =
        BitsReductionChallenges::from_transcript_values([zero; 5].into_iter()).unwrap();
    challenges.straddle = Some(BitsColumnClaim {
        support,
        value: gamma * target,
    });
    let mut check = AddressReduction {
        bits,
        challenges,
        columns: BitsReductionOutputClaims { columns },
    };
    let verify = |check: &AddressReduction| {
        verify_standalone(
            "reduce.cycles",
            &[check],
            &schedule,
            &proof.proof,
            &mut transcript(),
        )
    };
    assert_eq!(verify(&check).unwrap().len(), 1);
    for (_, weight) in &mut check.challenges.straddle.as_mut().unwrap().support {
        *weight *= F128::from_raw(2);
    }
    assert_ne!(
        check.expected_final_claim(&outcomes[0].point).unwrap(),
        outcomes[0].final_claim
    );
    assert!(
        matches!(verify(&check), Err(VerifierError::StageClaimSumcheckFailed { stage, .. }) if stage == "reduce.cycles")
    );
}
