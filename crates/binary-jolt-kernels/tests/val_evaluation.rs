use crate::support::proof::Batch;
use crate::support::relation::Relation;
use crate::support::trace::{optional_group, present_group, TableTrace};
use crate::support::{equalities, equality, on_pool, point, rng, weighted_bits, ONE, POOLS, ZERO};
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_kernels::memory::MemoryTrace;
use binary_jolt_kernels::ram::RamPortWriteColumn;
use binary_jolt_kernels::round::RoundError;
use binary_jolt_kernels::{
    BinaryJoltKernelError, ValEvaluationCore, ValEvaluationError, ValEvaluationMember,
};
use jolt_field::F128;
use jolt_sumcheck::{
    FinishWork, GroupMemberInput, GroupedRounds, ProveRounds, RoundScheduler, RoundTarget,
    RoundWork, SequentialRounds, SumcheckError,
};
use std::sync::Arc;

mod storage;

const REGISTERS: usize = 0;
const RAM: usize = 1;
const BOTH: [usize; 2] = [REGISTERS, RAM];
const REGISTERS_OUTER: (usize, F128) = (REGISTERS, F128::from_raw(29));
const RAM_OUTER: (usize, F128) = (RAM, F128::from_raw(43));

#[derive(Clone, Copy)]
enum Stores {
    Absent,
    Mixed,
    All,
}

const STORES: [Stores; 3] = [Stores::Absent, Stores::Mixed, Stores::All];

/// The trace columns, tables and points of one value group.
struct Fixture {
    configuration: Configuration,
    destinations: Vec<usize>,
    stores: Vec<bool>,
    inc: Arc<Vec<F128>>,
    ra: Vec<F128>,
    a_reg: Vec<F128>,
    r_cycle: Vec<F128>,
    /// `[c_val, c_final]` by group slot.
    coefficients: [[F128; 2]; 2],
    /// RAM's port write columns, `(family, increments)`.
    writes: Vec<(usize, Vec<(usize, F128)>)>,
    protection: Option<F128>,
}

impl Fixture {
    fn new(log_t: usize, stores: Stores) -> Self {
        Self::with_configuration(Configuration::RV64I, log_t, stores)
    }

    fn with_configuration(configuration: Configuration, log_t: usize, stores: Stores) -> Self {
        let cycles = 1 << log_t;
        let mut random = rng(1101);
        Self {
            configuration,
            destinations: (0..cycles)
                .map(|j| {
                    ([3, 0, 11, 3, 9, 0, 17, 3][j % 8] + j / 4096) % 32
                        + configuration.register_count()
                        - 32
                })
                .collect(),
            stores: (0..cycles)
                .map(|j| match stores {
                    Stores::Absent => false,
                    Stores::Mixed => matches!(j % 8, 1 | 2 | 4) ^ (j / 8192 % 2 == 1),
                    Stores::All => true,
                })
                .collect(),
            inc: Arc::new(point(cycles, &mut random)),
            ra: point(cycles, &mut random),
            a_reg: point(configuration.log_register_count(), &mut random),
            r_cycle: point(log_t, &mut random),
            coefficients: [[ONE, ZERO], [F128::from_raw(71), F128::from_raw(89)]],
            writes: Vec::new(),
            protection: None,
        }
    }

    fn memory(&self) -> Arc<MemoryTrace> {
        let registers = self.configuration.register_count();
        let bits = self.configuration.log_register_count();
        let trace = Arc::new(
            TableTrace::new(self.stores.len())
                .with_column(2, |j| Some([0, 1, 2, 1, 3, 0, 2, 3][j % 8]))
                .with_column(5, |j| Some((j + 1) % 32))
                .with_column(bits, |j| Some((j + 7) % registers))
                .with_column(bits, |j| Some(self.destinations[j]))
                .with_column(0, |j| self.stores[j].then_some(0)),
        );
        Arc::new(
            MemoryTrace::new(
                self.configuration,
                present_group(&trace, vec![0]),
                present_group(&trace, vec![1, 2, 3]),
                optional_group(&trace, vec![4]),
            )
            .unwrap(),
        )
    }

    fn core(&self) -> ValEvaluationCore {
        ValEvaluationCore::new(self.memory(), Arc::clone(&self.inc), &self.r_cycle).unwrap()
    }

    fn register(
        &self,
        core: &mut ValEvaluationCore,
        slot: usize,
    ) -> Result<ValEvaluationMember, ValEvaluationError> {
        if slot == REGISTERS {
            return core.registers(&self.a_reg, self.coefficients[slot]);
        }
        let writes: Vec<_> = self
            .writes
            .iter()
            .map(|(family, values)| RamPortWriteColumn {
                family: *family,
                values: values.clone(),
            })
            .collect();
        core.ram(
            self.ra.clone(),
            writes,
            self.coefficients[slot],
            self.protection,
        )
    }

    /// A core with `slots` registered in order, and their members.
    fn group(&self, slots: &[usize]) -> (ValEvaluationCore, Vec<ValEvaluationMember>) {
        let mut core = self.core();
        let members = slots
            .iter()
            .map(|&slot| self.register(&mut core, slot).unwrap())
            .collect();
        (core, members)
    }

    /// The `outer`-weighted sum of both relations over the leaves
    /// `[lt, Rd, Ra, S, U, W, eq]`.
    fn relation(&self, outer: [F128; 2]) -> Relation {
        let cycles = self.stores.len();
        let eq = equalities(&self.r_cycle);
        let mut lt = vec![ZERO; cycles];
        for j in (1..cycles).rev() {
            lt[j - 1] = lt[j] + eq[j];
        }
        let destinations = self.destinations.iter();
        let rd = destinations.map(|&rd| equality(&self.a_reg, rd)).collect();
        let stores = self.stores.iter();
        let store = stores.map(|&s| if s { ONE } else { ZERO }).collect();
        let mut writes = vec![ZERO; cycles];
        for &(cycle, value) in self.writes.iter().flat_map(|(_, values)| values) {
            writes[cycle] += value;
        }
        let [registers, ram] = self.coefficients;
        let protection = ram[0] * self.protection.unwrap_or(ZERO);
        let inc = self.inc.to_vec();
        Relation::new(
            vec![lt, rd, self.ra.clone(), store, inc, writes, eq],
            4,
            move |leaves| {
                let &[lt, rd, ra, store, inc, writes, eq] = leaves else {
                    panic!("seven leaves")
                };
                let native = (registers[0] * lt + registers[1]) * rd * (ONE + store) * inc;
                let history = (ram[0] * lt + ram[1]) * (ra * store * inc + writes)
                    + protection * eq * store * inc;
                outer[0] * native + outer[1] * history
            },
        )
    }

    fn slot_relation(&self, slot: usize) -> Relation {
        self.relation([[ONE, ZERO], [ZERO, ONE]][slot])
    }
}

/// `[Rd or Ra, S, U]` at `challenges`.
fn final_values(relation: &Relation, slot: usize, challenges: &[F128]) -> [F128; 3] {
    let leaves = relation.leaf_values(challenges);
    [leaves[1 + slot], leaves[3], leaves[4]]
}

/// Asserts that a value batch schedules exactly its group: no member runs individually.
#[derive(Default)]
struct GroupOnly {
    rounds: usize,
    finishes: usize,
}

impl RoundScheduler<F128> for GroupOnly {
    fn batch_prove_round(
        &mut self,
        work: &mut [RoundWork<'_, F128>],
    ) -> Result<(), SumcheckError<F128>> {
        let [item] = work else {
            panic!("one group work item per round, got {}", work.len())
        };
        assert!(matches!(item.target(), RoundTarget::Group(0)));
        self.rounds += 1;
        item.run()
    }

    fn batch_finish_rounds(
        &mut self,
        work: &mut [FinishWork<'_, F128>],
    ) -> Result<(), SumcheckError<F128>> {
        let [item] = work else {
            panic!("one group finish item, got {}", work.len())
        };
        assert!(matches!(item.target(), RoundTarget::Group(0)));
        self.finishes += 1;
        item.run()
    }
}

/// Proves the `(slot, outer coefficient)` batch through the engine and checks
/// each member's terminal values and native claim.
fn prove(
    fixture: &Fixture,
    core: &mut ValEvaluationCore,
    members: &mut [ValEvaluationMember],
    declared: &[(usize, F128)],
) {
    let relations: Vec<_> = declared
        .iter()
        .map(|&(slot, outer)| (fixture.slot_relation(slot), outer))
        .collect();
    let batch = Batch::new(
        relations
            .iter()
            .map(|(relation, outer)| (relation, *outer))
            .collect(),
    );
    let mut scheduler = GroupOnly::default();
    let mut cores: Vec<_> = members
        .iter_mut()
        .map(|member| member as &mut dyn ProveRounds<F128>)
        .collect();
    let proved = batch.check_with(&mut cores, &mut [&mut *core], &mut scheduler);
    let rounds = fixture.r_cycle.len();
    assert_eq!((scheduler.rounds, scheduler.finishes), (rounds, 1));
    for ((member, &(slot, _)), (relation, _)) in members.iter().zip(declared).zip(&relations) {
        assert_eq!(
            core.final_native_claim(slot).unwrap(),
            relation.value(&proved.challenges)
        );
        assert_eq!(
            member.final_values(),
            Ok(final_values(relation, slot, &proved.challenges))
        );
    }
}

/// Registers slots in one order, proves the declared ones, and checks that a
/// registered sibling left out of the batch stays unfinished.
fn check(fixture: &Fixture, registered: &[usize], declared: &[(usize, F128)], drop_siblings: bool) {
    let (mut core, members) = fixture.group(registered);
    let mut handles = [None, None];
    for (&slot, member) in registered.iter().zip(members) {
        handles[slot] = Some(member);
    }
    let mut members: Vec<_> = declared
        .iter()
        .map(|&(slot, _)| handles[slot].take().unwrap())
        .collect();
    if drop_siblings {
        handles = [None, None];
    }
    prove(fixture, &mut core, &mut members, declared);
    for (slot, sibling) in handles.iter().enumerate() {
        if let Some(sibling) = sibling {
            assert_eq!(
                sibling.final_values(),
                Err(ValEvaluationError::MemberUnfinished)
            );
            assert_value_error(
                core.final_native_claim(slot),
                ValEvaluationError::UnregisteredGroupSlot { slot },
            );
        }
    }
}

fn assert_value_error<T>(result: Result<T, SumcheckError<F128>>, expected: ValEvaluationError) {
    let Err(SumcheckError::Backend { source }) = result else {
        panic!("a backend error is required")
    };
    match source.downcast_ref::<BinaryJoltKernelError>() {
        Some(BinaryJoltKernelError::ValEvaluation(error)) => assert_eq!(*error, expected),
        _ => panic!("a value evaluation error is required, got {source}"),
    }
}

fn assert_wrong_rounds<T>(result: Result<T, SumcheckError<F128>>, round: (usize, usize)) {
    let Err(SumcheckError::WrongNumberOfRounds { expected, got }) = result else {
        panic!("a round-order error is required")
    };
    assert_eq!((expected, got), round);
}

// keep: (c) every registration order and sibling state proves the dense relations
#[test]
fn every_registration_proves_the_dense_relations() {
    let solo = F128::from_raw(57);
    for log_t in 1..=8 {
        for stores in STORES {
            let fixture = Fixture::new(log_t, stores);
            for registered in [[REGISTERS, RAM], [RAM, REGISTERS]] {
                for declared in [[REGISTERS_OUTER, RAM_OUTER], [RAM_OUTER, REGISTERS_OUTER]] {
                    check(&fixture, &registered, &declared, false);
                }
            }
            for slot in BOTH {
                let sibling = 1 - slot;
                check(&fixture, &[slot], &[(slot, solo)], false);
                check(&fixture, &[sibling, slot], &[(slot, solo)], false);
                check(&fixture, &[slot, sibling], &[(slot, solo)], true);
            }
        }
    }
}

// keep: (c) zero, unit and general weights, protection and hidden registers match the dense relations
#[test]
fn every_weight_proves_the_dense_relations() {
    let (a, b) = (F128::from_raw(131), F128::from_raw(149));
    for stores in STORES {
        for log_t in [1, 5, 6] {
            let mut fixture = Fixture::new(log_t, stores);
            for registers in [[ZERO, ZERO], [ZERO, ONE], [ONE, ZERO], [a, b]] {
                fixture.coefficients[REGISTERS] = registers;
                check(&fixture, &BOTH, &[REGISTERS_OUTER], false);
                check(&fixture, &BOTH, &[RAM_OUTER, REGISTERS_OUTER], false);
            }
        }
        for log_t in [1, 2, 5, 6] {
            let mut fixture = Fixture::new(log_t, stores);
            for protection in [ZERO, F128::from_raw(41)] {
                fixture.protection = Some(protection);
                check(&fixture, &BOTH, &[REGISTERS_OUTER, RAM_OUTER], false);
            }
        }
        let fixture = Fixture::new(4, stores);
        for (registers, ram) in [(a, b), (ZERO, b), (a, ZERO), (ZERO, ZERO)] {
            check(
                &fixture,
                &BOTH,
                &[(REGISTERS, registers), (RAM, ram)],
                false,
            );
        }
    }
    let mut fixture = Fixture::new(5, Stores::Mixed);
    for ram in [[ZERO, ONE], [ONE, ZERO], [ZERO, ZERO]] {
        fixture.coefficients[RAM] = ram;
        check(&fixture, &BOTH, &[RAM_OUTER, REGISTERS_OUTER], false);
    }
    for addon in [Addon::Zicclsm, Addon::Xkeccak] {
        for log_t in [1, 5, 6] {
            let configuration = Configuration::RV64I.with(addon);
            let fixture = Fixture::with_configuration(configuration, log_t, Stores::Mixed);
            check(&fixture, &BOTH, &[(REGISTERS, ONE), (RAM, b)], false);
        }
    }
}

// keep: (c) several cycle chunks match the dense relations on every pool
#[test]
fn cycle_chunks_prove_the_dense_relations() {
    for log_t in [13, 14] {
        let fixture = Fixture::new(log_t, Stores::Mixed);
        for threads in POOLS {
            on_pool(threads, || {
                check(&fixture, &BOTH, &[REGISTERS_OUTER, RAM_OUTER], false);
                let reversed = [RAM, REGISTERS];
                check(&fixture, &reversed, &[RAM_OUTER, REGISTERS_OUTER], false);
            });
        }
    }
}

// keep: (c) sparse write legs match the dense cube and a literal RAM interpreter
#[test]
fn port_writes_match_a_literal_interpreter() {
    let mut fixture = Fixture::new(3, Stores::Mixed);
    let mut random = rng(1211);
    let a_ram = point(3, &mut random);
    let r_bit = point(6, &mut random);
    let bits = equalities(&r_bit);
    let lift = |word| weighted_bits(&bits, word);
    let at_a =
        |words: &[u64; 8]| -> F128 { (0..8).map(|k| equality(&a_ram, k) * lift(words[k])).sum() };
    // `(cycle, family, word, delta)`. Cycles 0, 3, 5 and 7 have no native
    // store; cycle 0 aliases two families, word 5 is overwritten, words 3 and
    // 7 keep their nonzero incoming values.
    let effects = [
        (0, 3, 2, 0x5),
        (0, 4, 2, 0x30),
        (2, 3, 0, 0x40),
        (3, 3, 5, 0xff00),
        (3, 4, 1, 7),
        (5, 3, 5, 0x1234),
        (5, 3, 6, 0x77),
        (7, 4, 6, 1 << 63 | 1),
    ];
    let incoming: [u64; 8] = [0, 11, 0, 4, 0, 9, 0, 0xdead_beef];
    let (mut ram, mut history) = (incoming, ZERO);
    for cycle in 0..8 {
        history += equality(&fixture.r_cycle, cycle) * (at_a(&ram) + at_a(&incoming));
        for &(_, _, word, delta) in effects.iter().filter(|effect| effect.0 == cycle) {
            ram[word] ^= delta;
        }
    }
    fixture.writes = [3, 4]
        .map(|family| {
            let mut values: Vec<(usize, F128)> = Vec::new();
            for &(cycle, _, word, delta) in effects.iter().filter(|effect| effect.1 == family) {
                let value = equality(&a_ram, word) * lift(delta);
                match values.last_mut() {
                    Some(last) if last.0 == cycle => last.1 += value,
                    _ => values.push((cycle, value)),
                }
            }
            (family, values)
        })
        .into();
    let relation = fixture.slot_relation(RAM);
    let (lt, writes) = (&relation.leaves[0], &relation.leaves[5]);
    assert_eq!((0..8).map(|j| lt[j] * writes[j]).sum::<F128>(), history);
    assert_eq!(
        writes.iter().copied().sum::<F128>(),
        at_a(&ram) + at_a(&incoming)
    );
    check(
        &fixture,
        &[RAM, REGISTERS],
        &[RAM_OUTER, REGISTERS_OUTER],
        false,
    );
    for coefficients in [[ONE, ZERO], [ZERO, ONE]] {
        fixture.coefficients[RAM] = coefficients;
        check(&fixture, &[RAM], &[RAM_OUTER], false);
    }
}

fn inputs(declared: &[(usize, F128)]) -> Vec<GroupMemberInput<F128>> {
    declared
        .iter()
        .map(|&(slot, coefficient)| GroupMemberInput {
            slot,
            coefficient,
            input_claim: ZERO,
        })
        .collect()
}

// keep: (c) hand-computed first messages, with all five coefficients sent
#[test]
fn smallest_case_has_literal_quartic_and_zero_ram_message() {
    let two = F128::from_raw(2);
    let fixture = Fixture {
        destinations: vec![3, 3],
        inc: Arc::new(vec![two, ZERO]),
        ra: vec![F128::from_raw(7), F128::from_raw(11)],
        a_reg: vec![ONE, ONE, ZERO, ZERO, ZERO],
        r_cycle: vec![ONE],
        ..Fixture::new(1, Stores::Absent)
    };
    for (outer, claim, expected) in [
        ([ONE, ZERO], two, [two, ZERO, two, ZERO, ZERO]),
        ([ZERO, ONE], ZERO, [ZERO; 5]),
        ([ONE, ONE], two, [two, ZERO, two, ZERO, ZERO]),
    ] {
        let (mut core, _members) = fixture.group(&BOTH);
        core.configure(&inputs(&[(REGISTERS, outer[0]), (RAM, outer[1])]))
            .unwrap();
        assert_eq!(
            core.prove_round(None, 0, claim).unwrap().coefficients(),
            &expected
        );
    }
}

// keep: (e) malformed tables, points and write columns are rejected, and may be retried
#[test]
fn construction_and_registration_reject_malformed_input() {
    let fixture = Fixture::new(3, Stores::Mixed);
    for (cycles, log_t, expected) in [
        (
            4,
            3,
            ValEvaluationError::IncLength {
                expected: 8,
                actual: 4,
            },
        ),
        (
            8,
            2,
            ValEvaluationError::PointLength {
                expected: 3,
                actual: 2,
            },
        ),
    ] {
        let inc = Arc::new(vec![ZERO; cycles]);
        let core = ValEvaluationCore::new(fixture.memory(), inc, &fixture.r_cycle[..log_t]);
        assert_eq!(core.err(), Some(expected));
    }
    let one = Fixture::new(0, Stores::Absent);
    assert_eq!(
        ValEvaluationCore::new(one.memory(), Arc::clone(&one.inc), &[]).err(),
        Some(ValEvaluationError::Round(RoundError::EmptyPoint))
    );

    let mut core = fixture.core();
    assert_eq!(
        core.ram(vec![ZERO; 4], Vec::new(), [ONE; 2], None).err(),
        Some(ValEvaluationError::RaLength {
            expected: 8,
            actual: 4
        })
    );
    for values in [vec![(8, ONE)], vec![(2, ONE), (2, ONE)]] {
        let writes = vec![RamPortWriteColumn { family: 3, values }];
        assert_eq!(
            core.ram(vec![ZERO; 8], writes, [ONE; 2], None).err(),
            Some(ValEvaluationError::WriteColumns)
        );
    }
    assert_eq!(
        core.registers(&[ZERO; 6], [ONE, ZERO]).err(),
        Some(ValEvaluationError::PointLength {
            expected: 5,
            actual: 6
        })
    );
    for slot in BOTH {
        drop(fixture.register(&mut core, slot).unwrap());
        assert_eq!(
            fixture.register(&mut core, slot).err(),
            Some(ValEvaluationError::Registration)
        );
    }
}

// keep: (a) registration closes at configuration and stays closed
#[test]
fn late_registration_is_rejected() {
    let fixture = Fixture::new(1, Stores::Mixed);
    let check_closed = |core: &mut ValEvaluationCore| {
        for slot in BOTH {
            assert_eq!(
                fixture.register(core, slot).err(),
                Some(ValEvaluationError::Registration)
            );
        }
    };
    for slot in BOTH {
        let (mut core, _members) = fixture.group(&[slot]);
        core.configure(&inputs(&[(slot, ONE)])).unwrap();
        check_closed(&mut core);
        let _ = core.prove_round(None, 0, ZERO).unwrap();
        check_closed(&mut core);
        core.finish_rounds(F128::from_raw(23)).unwrap();
        check_closed(&mut core);
    }
}

// keep: (e) a rejected selection leaves the registrations provable
#[test]
fn configuration_rejects_invalid_selections_before_mutation() {
    let invalid = || ValEvaluationError::InvalidGroupSlot { slot: 2 };
    let unregistered = |slot| ValEvaluationError::UnregisteredGroupSlot { slot };
    let duplicate = |slot| ValEvaluationError::DuplicateGroupSlot { slot };
    let fixture = Fixture::new(3, Stores::Mixed);
    let cases: [(&[usize], &[usize], ValEvaluationError); 8] = [
        (&[REGISTERS], &[], ValEvaluationError::EmptyGroup),
        (&[REGISTERS], &[2], invalid()),
        (&[REGISTERS], &[REGISTERS, 2], invalid()),
        (&[REGISTERS], &[REGISTERS, RAM], unregistered(RAM)),
        (&[REGISTERS], &[REGISTERS, REGISTERS], duplicate(REGISTERS)),
        (&[RAM], &[RAM, REGISTERS], unregistered(REGISTERS)),
        (&[RAM], &[REGISTERS], unregistered(REGISTERS)),
        (&[RAM, REGISTERS], &[RAM, REGISTERS, RAM], duplicate(RAM)),
    ];
    let weighted = |slots: &[usize]| -> Vec<_> {
        let slots = slots.iter();
        slots.map(|&slot| (slot, F128::from_raw(167))).collect()
    };
    for (registered, selected, expected) in cases {
        let (mut core, mut members) = fixture.group(registered);
        assert_value_error(core.configure(&inputs(&weighted(selected))), expected);
        let declared = weighted(registered);
        prove(&fixture, &mut core, &mut members, &declared);
        assert_value_error(
            core.configure(&inputs(&declared)),
            ValEvaluationError::AlreadyConfigured,
        );
    }
    // The slot a selection lacked can still be registered on the same core.
    for (present, missing) in [(REGISTERS, RAM), (RAM, REGISTERS)] {
        let (mut core, mut members) = fixture.group(&[present]);
        let declared = weighted(&[present, missing]);
        assert_value_error(core.configure(&inputs(&declared)), unregistered(missing));
        members.push(fixture.register(&mut core, missing).unwrap());
        prove(&fixture, &mut core, &mut members, &declared);
    }
}

// keep: (a) the group and its members accept one round order and publish only after the finish
#[test]
fn rounds_and_acknowledgements_follow_one_order() {
    let fixture = Fixture::new(3, Stores::Mixed);
    let (mut core, mut members) = fixture.group(&BOTH);
    let check_individual = |members: &mut [ValEvaluationMember]| {
        for member in members {
            for result in [
                member.prove_round(None, 0, ZERO).map(drop),
                member.finish_rounds(ONE),
            ] {
                assert_value_error(result, ValEvaluationError::GroupExecutionRequired);
            }
        }
    };
    check_individual(&mut members);
    let relations = BOTH.map(|slot| fixture.slot_relation(slot));
    assert!(matches!(
        Batch::new(vec![(&relations[REGISTERS], ONE)]).prove(
            &mut [&mut members[REGISTERS]],
            &mut [],
            &mut SequentialRounds
        ),
        Err(SumcheckError::MissingRoundGroupOwner { member: 0 })
    ));
    for result in [
        core.prove_round(None, 0, ZERO).map(drop),
        core.finish_rounds(ONE),
    ] {
        assert_value_error(result, ValEvaluationError::NotConfigured);
    }
    assert_value_error(
        core.final_native_claim(REGISTERS),
        ValEvaluationError::Unfinished,
    );
    let selected = inputs(&[REGISTERS_OUTER, RAM_OUTER]);
    core.configure(&selected).unwrap();
    assert_value_error(
        core.configure(&selected),
        ValEvaluationError::AlreadyConfigured,
    );

    let run = fixture
        .relation([REGISTERS_OUTER.1, RAM_OUTER.1])
        .run(&point(3, &mut rng(1261)));
    let challenges = &run.challenges;
    let last = challenges[2];
    let [registers, ram] = members.as_mut_slice() else {
        panic!("two members")
    };
    assert_wrong_rounds(core.prove_round(None, 1, run.claim), (0, 1));
    assert_wrong_rounds(registers.accept_group_round(None, 1), (0, 1));
    for result in [
        core.prove_round(Some(last), 0, run.claim).map(drop),
        registers.accept_group_round(Some(last), 0),
    ] {
        assert_value_error(
            result,
            ValEvaluationError::UnexpectedPreviousChallenge { round: 0 },
        );
    }
    assert_wrong_rounds(core.finish_rounds(last), (3, 0));
    assert_wrong_rounds(registers.accept_group_finish(last), (3, 0));
    let mut claim = run.claim;
    for round in 0_usize..3 {
        let bind = round.checked_sub(1).map(|previous| challenges[previous]);
        if bind.is_some() {
            for result in [
                core.prove_round(None, round, claim).map(drop),
                ram.accept_group_round(None, round),
            ] {
                assert_value_error(
                    result,
                    ValEvaluationError::MissingPreviousChallenge { round },
                );
            }
            for wrong in [round - 1, round + 1] {
                assert_wrong_rounds(core.prove_round(bind, wrong, claim), (round, wrong));
            }
        }
        let message = core.prove_round(bind, round, claim).unwrap();
        assert_eq!(message, run.messages[round]);
        claim = message.evaluate(challenges[round]);
        registers.accept_group_round(bind, round).unwrap();
        ram.accept_group_round(bind, round).unwrap();
    }
    assert_eq!(claim, run.value);
    assert_wrong_rounds(core.prove_round(Some(last), 3, claim), (3, 3));
    assert_value_error(
        registers.accept_group_finish(last),
        ValEvaluationError::Unfinished,
    );
    assert_value_error(
        core.final_native_claim(REGISTERS),
        ValEvaluationError::Unfinished,
    );

    core.finish_rounds(last).unwrap();
    assert_wrong_rounds(core.finish_rounds(last), (3, 4));
    assert_wrong_rounds(core.prove_round(Some(last), 3, claim), (3, 3));
    for slot in BOTH {
        assert_eq!(
            core.final_native_claim(slot).unwrap(),
            relations[slot].value(challenges)
        );
    }
    assert_value_error(
        core.final_native_claim(2),
        ValEvaluationError::InvalidGroupSlot { slot: 2 },
    );
    let unfinished = Err(ValEvaluationError::MemberUnfinished);
    assert_eq!(registers.final_values(), unfinished);
    assert_value_error(
        registers.accept_group_finish(last + ONE),
        ValEvaluationError::FinalChallengeMismatch,
    );
    assert_eq!(registers.final_values(), unfinished);
    registers.accept_group_finish(last).unwrap();
    assert_eq!(ram.final_values(), unfinished);
    assert_wrong_rounds(registers.accept_group_finish(last), (3, 4));
    assert_wrong_rounds(registers.accept_group_round(Some(last), 3), (3, 3));
    ram.accept_group_finish(last).unwrap();
    for (slot, member) in members.iter().enumerate() {
        assert_eq!(
            member.final_values(),
            Ok(final_values(&relations[slot], slot, challenges))
        );
    }
    check_individual(&mut members);
}

// keep: (a) a member outside the configured selection cannot acknowledge its finish
#[test]
fn unselected_member_cannot_finish() {
    let fixture = Fixture::new(3, Stores::Mixed);
    let (mut core, mut members) = fixture.group(&BOTH);
    core.configure(&inputs(&[RAM_OUTER])).unwrap();
    for round in 0..3 {
        let bind = (round > 0).then_some(ONE);
        let _ = core.prove_round(bind, round, ZERO).unwrap();
        members[REGISTERS].accept_group_round(bind, round).unwrap();
    }
    core.finish_rounds(ONE).unwrap();
    assert_value_error(
        members[REGISTERS].accept_group_finish(ONE),
        ValEvaluationError::UnregisteredGroupSlot { slot: REGISTERS },
    );
    assert_eq!(
        members[REGISTERS].final_values(),
        Err(ValEvaluationError::MemberUnfinished)
    );
}

// keep: (a) claims are never cached: a wrong one changes only that round's message
#[test]
fn a_wrong_round_claim_changes_only_that_round_message() {
    let fixture = Fixture::new(3, Stores::Mixed);
    let run = fixture
        .relation([REGISTERS_OUTER.1, RAM_OUTER.1])
        .run(&point(3, &mut rng(1281)));
    for bad in 0..3 {
        let (mut core, _members) = fixture.group(&BOTH);
        core.configure(&inputs(&[REGISTERS_OUTER, RAM_OUTER]))
            .unwrap();
        let mut claim = run.claim;
        for round in 0_usize..3 {
            let bind = round
                .checked_sub(1)
                .map(|previous| run.challenges[previous]);
            let expected = &run.messages[round];
            if round == bad {
                let altered = core.prove_round(bind, round, claim + ONE).unwrap();
                assert_eq!(altered.evaluate(ZERO) + altered.evaluate(ONE), claim + ONE);
                for degree in [0, 4] {
                    assert_eq!(
                        altered.coefficients()[degree],
                        expected.coefficients()[degree]
                    );
                }
                assert_ne!(altered, *expected);
            } else {
                assert_eq!(core.prove_round(bind, round, claim).unwrap(), *expected);
            }
            claim = expected.evaluate(run.challenges[round]);
        }
        core.finish_rounds(run.challenges[2]).unwrap();
        for slot in BOTH {
            assert_eq!(
                core.final_native_claim(slot).unwrap(),
                fixture.slot_relation(slot).value(&run.challenges)
            );
        }
    }
}
