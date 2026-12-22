//! Keep the grouping, not the old frames, when a parent consumes its children.

use binary_jolt_verifier::join::union::MAX_NODE_CHILDREN;

use super::{budget_midpoint, over_budget, NodeProof, PipelineResult, PlanError, Range, WidePlan};

pub(super) struct Output {
    pub(super) proof: NodeProof,
    shape: Shape,
}

enum Shape {
    Base(Range<usize>),
    Join(Vec<Shape>),
}

impl Shape {
    fn group(mut shapes: Vec<Self>) -> PipelineResult<Self> {
        match shapes.len() {
            0 => Err(PlanError::Shape.into()),
            1 => Ok(shapes.pop().ok_or(PlanError::Shape)?),
            _ => Ok(Self::Join(shapes)),
        }
    }

    // Each refinement strictly increases the number of nodes. The largest
    // shape has one base node per chunk and only binary recursive nodes.
    fn refine(&mut self) -> PipelineResult<bool> {
        match self {
            Self::Base(range) if range.len() > 1 => {
                let mid = range.start + range.len() / 2;
                *self = Self::Join(vec![
                    Self::Base(range.start..mid),
                    Self::Base(mid..range.end),
                ]);
            }
            Self::Base(_) => return Ok(false),
            Self::Join(children) if children.len() > 2 => {
                let right = children.split_off(children.len() / 2);
                let left = std::mem::take(children);
                *children = vec![Self::group(left)?, Self::group(right)?];
            }
            Self::Join(children) => {
                let mut changed = false;
                for child in children {
                    changed |= child.refine()?;
                }
                return Ok(changed);
            }
        }
        Ok(true)
    }

    fn prove(self, driver: &mut impl Retry) -> PipelineResult<Output> {
        match self {
            Self::Base(range) => driver.base(range, true),
            Self::Join(children) => {
                let outputs = children
                    .into_iter()
                    .map(|child| child.prove(driver))
                    .collect::<PipelineResult<_>>()?;
                driver.join(outputs, true)
            }
        }
    }
}

pub(super) trait Retry: Sized {
    fn attempt(
        &mut self,
        interval: Range<usize>,
        children: &[Output],
        retry: bool,
    ) -> PipelineResult<NodeProof>;

    fn wide_root(&mut self, plan: WidePlan) -> PipelineResult<Output> {
        let intervals = plan.intervals();
        let planned = intervals.len();
        let mut leaves = Vec::with_capacity(planned);
        for interval in intervals {
            self.collect_leaves(interval, false, &mut leaves)?;
        }
        let retry = leaves.len() > planned;
        self.join(leaves, retry)
    }

    // Defer the join so a pair that splits does not need its own intermediate seal.
    fn collect_leaves(
        &mut self,
        interval: Range<usize>,
        retry: bool,
        leaves: &mut Vec<Output>,
    ) -> PipelineResult<()> {
        match self.try_base(interval.clone(), retry) {
            Ok(leaf) => leaves.push(leaf),
            Err(error) => {
                let mid = budget_midpoint(&interval, error.as_ref()).ok_or(error)?;
                self.collect_leaves(interval.start..mid, true, leaves)?;
                self.collect_leaves(mid..interval.end, true, leaves)?;
            }
        }
        Ok(())
    }

    fn try_base(&mut self, interval: Range<usize>, retry: bool) -> PipelineResult<Output> {
        Ok(Output {
            proof: self.attempt(interval.clone(), &[], retry)?,
            shape: Shape::Base(interval),
        })
    }

    fn base(&mut self, interval: Range<usize>, retry: bool) -> PipelineResult<Output> {
        match self.try_base(interval.clone(), retry) {
            Ok(leaf) => Ok(leaf),
            Err(error) => {
                let mid = budget_midpoint(&interval, error.as_ref()).ok_or(error)?;
                // All split leaves can share one parent if even singletons fit its arity.
                if interval.len() <= MAX_NODE_CHILDREN {
                    let mut leaves = Vec::with_capacity(interval.len());
                    self.collect_leaves(interval.start..mid, true, &mut leaves)?;
                    self.collect_leaves(mid..interval.end, true, &mut leaves)?;
                    return self.join(leaves, true);
                }
                let left = self.base(interval.start..mid, true)?;
                let right = self.base(mid..interval.end, true)?;
                self.join(vec![left, right], true)
            }
        }
    }

    fn join(&mut self, mut children: Vec<Output>, mut retry: bool) -> PipelineResult<Output> {
        if children.len() == 1 {
            return Ok(children.pop().ok_or(PlanError::Shape)?);
        }
        let start = children
            .first()
            .ok_or(PlanError::Shape)?
            .proof
            .interval
            .start;
        let end = children.last().ok_or(PlanError::Shape)?.proof.interval.end;
        if children
            .windows(2)
            .any(|pair| pair[0].proof.interval.end != pair[1].proof.interval.start)
        {
            return Err(PlanError::Shape.into());
        }
        loop {
            match self.attempt(start..end, &children, retry) {
                Ok(proof) => {
                    return Ok(Output {
                        proof,
                        shape: Shape::Join(children.into_iter().map(|child| child.shape).collect()),
                    })
                }
                Err(error) if !over_budget(error.as_ref()) => return Err(error),
                Err(_) if children.len() > 2 => {
                    let right = children.split_off(children.len() / 2);
                    let left = self.join(children, true)?;
                    let right = self.join(right, true)?;
                    children = vec![left, right];
                }
                Err(error) => {
                    let mut changed = false;
                    let mut plan = Vec::with_capacity(children.len());
                    for mut child in children {
                        if child.shape.refine()? {
                            changed = true;
                            drop(child.proof);
                            plan.push(Err(child.shape));
                        } else {
                            plan.push(Ok(child));
                        }
                    }
                    children = plan
                        .into_iter()
                        .map(|entry| match entry {
                            Ok(child) => Ok(child),
                            Err(shape) => shape.prove(self),
                        })
                        .collect::<PipelineResult<_>>()?;
                    if !changed {
                        return Err(format!(
                            "irreducible node overflow joining {:?} and {:?}: {error}",
                            children[0].proof.interval, children[1].proof.interval
                        )
                        .into());
                    }
                }
            }
            retry = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::{
        super::{Driver, Nodes, ProofEvent},
        *,
    };
    use crate::{
        aggregator::{NodeScopes, PackError},
        guest::GuestImage,
        node::{NodeImage, NodeProver, NodeResult},
        node_rows::{host_row_cap, node_exponent, ram_exponent, NodeRowsError},
        recursion_union::{encode_child, Child},
    };
    use binary_jolt_arith::{Layout, TraceExponent};
    use binary_jolt_arith_test_support::{asm, harness, replay::State};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_prover::{
        backend::BinaryJoltBackend,
        plane::BinaryJoltWitness,
        prover::{prove_with_untrusted_advice, ProverPreprocessing},
    };
    use binary_jolt_verifier::{
        admission::{
            descriptor::{rows, RegistrationDescriptor},
            Admission, DescriptorPolicy,
        },
        advice::AdviceRegion,
        join::{
            group::{IntervalReceipt, NodeKind, Port},
            union::{encode_output, ChildKind, NodeChildren},
        },
        statement::{CheckedInputs, Statement},
        whir::WhirBits,
    };
    use common::{
        constants::RAM_START_ADDRESS,
        jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
    };
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    #[derive(Default)]
    struct Budget {
        attempts: Vec<(Range<usize>, usize, bool)>,
        refuse: usize,
        max_base: Option<usize>,
        rows_per_chunk: Option<usize>,
        rows: bool,
        malformed: bool,
    }

    impl Retry for Budget {
        fn attempt(
            &mut self,
            interval: Range<usize>,
            children: &[Output],
            retry: bool,
        ) -> PipelineResult<NodeProof> {
            assert_ne!(children.len(), 1);
            self.attempts
                .push((interval.clone(), children.len(), retry));
            if self.malformed {
                return Err(PackError::Invalid(1).into());
            }
            if let Some(rows) = self.rows_per_chunk.filter(|_| children.is_empty()) {
                let _ = node_exponent(interval.len() * rows, host_row_cap())?;
            }
            let wide = children.is_empty() && self.max_base.is_some_and(|n| interval.len() > n);
            if wide || self.attempts.len() <= self.refuse {
                if self.rows {
                    return Err(NodeRowsError::AboveCap { rows: 11, cap: 10 }.into());
                }
                return Err(PackError::AboveCap { bytes: 1 << 23 }.into());
            }
            Ok(NodeProof {
                interval,
                frame: Vec::new(),
                context: Vec::new(),
                expanded_rows: 1,
            })
        }
    }

    // keep: (a) a wide leaf can be the root, and split leaves share one ordered merge
    #[test]
    fn wide_root_routes_four_chunks() -> PipelineResult<()> {
        for flag in [None, Some("0"), Some("1"), Some("bad"), Some("13")] {
            assert!(WidePlan::new(4, flag).is_none());
        }
        assert!(WidePlan::new(5, Some("4")).is_none());
        let plan = |width| WidePlan::new(4, Some(width)).ok_or(PlanError::Shape);
        let mut direct = Budget::default();
        assert_eq!(direct.wide_root(plan("4")?)?.proof.interval, 0..4);
        assert_eq!(direct.attempts, [(0..4, 0, false)]);

        let mut pairs = Budget::default();
        assert_eq!(pairs.wide_root(plan("2")?)?.proof.interval, 0..4);
        assert_eq!(
            pairs.attempts,
            [(0..2, 0, false), (2..4, 0, false), (0..4, 2, false)]
        );

        for (limit, arity, attempts) in [(2, 2, 4), (1, 4, 8)] {
            let mut driver = Budget {
                max_base: Some(limit),
                rows: limit == 2,
                ..Budget::default()
            };
            assert_eq!(driver.wide_root(plan("4")?)?.proof.interval, 0..4);
            assert_eq!(driver.attempts.len(), attempts);
            assert_eq!(driver.attempts.last(), Some(&(0..4, arity, true)));
        }
        let mut mixed = Budget {
            refuse: 2,
            ..Budget::default()
        };
        assert_eq!(mixed.wide_root(plan("4")?)?.proof.interval, 0..4);
        assert_eq!(mixed.attempts.last(), Some(&(0..4, 3, true)));

        let mut invalid = Budget {
            malformed: true,
            ..Budget::default()
        };
        assert!(invalid.wide_root(plan("4")?).is_err());
        assert_eq!(invalid.attempts, [(0..4, 0, false)]);
        Ok(())
    }

    // keep: (b) overflow splits contiguous base intervals, while malformed advice is final
    #[test]
    fn base_budget() -> PipelineResult<()> {
        for rows in [false, true] {
            let mut driver = Budget {
                refuse: 1,
                rows,
                ..Budget::default()
            };
            assert_eq!(driver.base(3..8, false)?.proof.interval, 3..8);
            assert_eq!(
                driver.attempts,
                [
                    (3..8, 0, false),
                    (3..5, 0, true),
                    (5..8, 0, true),
                    (3..8, 2, true)
                ]
            );
        }
        let mut driver = Budget {
            malformed: true,
            ..Budget::default()
        };
        assert!(driver.base(0..4, false).is_err());
        assert_eq!(driver.attempts.len(), 1);
        let mut driver = Budget {
            rows_per_chunk: Some(host_row_cap() / 2 + 1),
            ..Budget::default()
        };
        assert_eq!(driver.base(0..4, false)?.proof.interval, 0..4);
        assert_eq!(driver.attempts.len(), 8);
        assert_eq!(driver.attempts.last(), Some(&(0..4, 4, true)));
        driver.rows_per_chunk = Some(host_row_cap() + 1);
        assert!(driver.base(0..1, false).is_err());
        Ok(())
    }

    // keep: (a) recursive retry respects child boundaries and carries singletons
    #[test]
    fn recursive_splits() -> PipelineResult<()> {
        for (intervals, middle) in [
            (vec![0..12, 12..24, 24..36, 36..44], 24),
            (vec![0..12, 12..24, 24..36], 12),
        ] {
            let children = intervals
                .into_iter()
                .map(|r| Budget::default().base(r, false))
                .collect::<PipelineResult<_>>()?;
            let mut driver = Budget {
                refuse: 1,
                rows: middle == 12,
                ..Budget::default()
            };
            let root = driver.join(children, false)?;
            assert_eq!(
                driver.attempts[1].0,
                if middle == 12 { 12..36 } else { 0..24 }
            );
            assert_eq!(
                driver.attempts.last(),
                Some(&(root.proof.interval, 2, true))
            );
        }
        Ok(())
    }

    // keep: (a) an overflowing pair is regrouped until neither child can shrink
    #[test]
    fn replan_pair() -> PipelineResult<()> {
        let children = vec![
            Budget::default().base(0..2, false)?,
            Budget::default().base(2..3, false)?,
        ];
        let mut driver = Budget {
            refuse: 1,
            ..Budget::default()
        };
        assert_eq!(driver.join(children, false)?.proof.interval, 0..3);
        assert_eq!(driver.attempts[1], (0..1, 0, true));
        let pair = vec![driver.base(0..1, true)?, driver.base(1..2, true)?];
        driver.refuse = usize::MAX;
        let error = driver
            .join(pair, false)
            .err()
            .ok_or("unexpected success")?
            .to_string();
        assert!(error.contains("0..1 and 1..2"));
        Ok(())
    }

    fn valid_node_child_frame(
        row: &RegistrationDescriptor,
        admission: &Admission,
    ) -> PipelineResult<Vec<u8>> {
        const LOG_T: u8 = 6;
        const ADVICE: &[u8] = &[0; 8];
        let receipt = IntervalReceipt {
            context: vec![1; 5],
            start: 0,
            end: 1,
            kind: NodeKind::Upper,
            left: Port::Genesis {
                entry_pc: RAM_START_ADDRESS,
            },
            right: Port::Completion {
                final_pc: RAM_START_ADDRESS + 4,
            },
        };
        let outputs = encode_output(&receipt)?;
        let memory_config = MemoryConfig {
            max_input_size: outputs.len() as u64,
            max_output_size: outputs.len() as u64,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 256,
            stack_size: 0,
            heap_size: 8192,
            program_size: Some(0),
        };
        let pre_layout = MemoryLayout::try_new(&memory_config)?;
        let mut words = Vec::new();
        let mut push_addr = |reg: u8, address: u64| {
            let pc = RAM_START_ADDRESS + 4 * words.len() as u64;
            let offset = i32::try_from(address as i64 - pc as i64).unwrap_or(0);
            let pages = (offset + 0x800) >> 12;
            words.extend([
                asm::auipc(reg, pages),
                asm::addi(reg, reg, offset - (pages << 12)),
            ]);
        };
        push_addr(19, pre_layout.input_start);
        push_addr(20, pre_layout.output_start);
        for offset in (0..outputs.len()).step_by(8) {
            let off = i32::try_from(offset)?;
            words.extend([asm::ld(7, 19, off), asm::sd(20, 7, off)]);
        }
        let cycles = 1_usize << LOG_T;
        words.resize(cycles, asm::addi(0, 0, 0));
        words.push(asm::jolt_success());

        let configuration = row.fields().configuration;
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory_config,
            DecodeMode::Strict,
            (),
            false,
            configuration,
            admission,
        )?;
        let memory_layout = MemoryLayout::try_new(&admitted.memory_config())?;
        let key = preprocessing.key().ok_or("missing node key")?;
        let log_ram = ram_exponent(
            &memory_layout,
            key.metadata(),
            AdviceRegion::new(&memory_layout, ADVICE.len() as u64)?,
            None,
        )?;
        let bytecode = preprocessing.shared_bytecode().bytecode();
        let layout = Layout::new_with_configuration(
            bytecode.log_K(),
            usize::from(log_ram),
            memory_layout.get_lowest_address(),
            configuration,
        )?;
        let program: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(i, &word)| (RAM_START_ADDRESS + 4 * i as u64, word))
            .collect();
        let halt_pc = program.last().ok_or("empty program")?.0;
        let statement = Statement {
            device: JoltDevice {
                memory_layout,
                inputs: outputs.clone(),
                outputs,
                trusted_advice: Vec::new(),
                untrusted_advice: Vec::new(),
                panic: false,
            },
            continuation: None,
        };
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::literal::<LOG_T>(),
            log_ram,
            halt_pc,
        )?;
        let initial_ram = preprocessing.initial_ram(&checked);
        let mut initial = State::new(checked.entry_pc());
        for &(word, value) in &initial_ram {
            initial.set_ram_word(word, value);
        }
        let mut machine = harness::machine(&program, &layout, &initial);
        let facts: Vec<_> = (0..cycles)
            .map(|_| {
                let record = machine.step().map_err(|err| format!("{err:?}"))?;
                let index = bytecode
                    .index_of_pc(record.pc)
                    .ok_or("pc missing from bytecode")?;
                Ok(harness::facts(&record, index))
            })
            .collect::<PipelineResult<_>>()?;
        let witness = BinaryJoltWitness::from_facts_with_port_records(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &facts,
            initial_ram,
            &statement.device.memory_layout,
            &[],
            &[],
            None,
        )?;
        let wire = prove_with_untrusted_advice(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            ADVICE,
        )?;
        let key = key.to_bytes();
        let frame = encode_child(&key, &statement, &wire)
            .map_err(|code| format!("encode_child failed ({code})"))?;
        let _ = Child::parse(&frame).map_err(|code| format!("Child::parse failed ({code})"))?;
        Ok(frame)
    }

    // keep: (b) post-prepare dispatch/verify budget refusals keep child frames intact for retry
    #[test]
    fn post_prepare_refusal_keeps_child_frames_for_retry() -> PipelineResult<()> {
        #[derive(Clone, Copy)]
        enum RefuseAt {
            Dispatch,
            Verify,
        }

        struct PostPrepareRefusal {
            refuse_at: RefuseAt,
            intervals: VecDeque<Range<usize>>,
        }

        impl NodeProver for PostPrepareRefusal {
            type Image = Vec<u8>;
            type Request = u64;
            type Proof = (Range<usize>, u64);

            fn load(
                &mut self,
                _image: GuestImage,
                _kind: NodeKind,
                _descriptor: RegistrationDescriptor,
                _key: Option<&[u8]>,
            ) -> PipelineResult<NodeImage<Self::Image>> {
                Err("unused in retry test".into())
            }

            fn prepare(
                _image: &Self::Image,
                _public: &[u8],
                advice: &[u8],
            ) -> NodeResult<Self::Request> {
                let header: [u8; 8] = advice
                    .get(..8)
                    .ok_or("truncated advice")?
                    .try_into()
                    .map_err(|_| "advice header")?;
                Ok(u64::from_le_bytes(header))
            }

            fn dispatch(
                &mut self,
                _image: &Self::Image,
                count: Self::Request,
            ) -> NodeResult<Self::Proof> {
                let interval = self.intervals.pop_front().ok_or("missing interval")?;
                if matches!(self.refuse_at, RefuseAt::Dispatch) && count == 3 {
                    return Err(NodeRowsError::AboveCap { rows: 11, cap: 10 }.into());
                }
                Ok((interval, count))
            }

            fn verify(
                image: &Self::Image,
                (interval, count): Self::Proof,
            ) -> NodeResult<NodeProof> {
                if count == 3 {
                    return Err(NodeRowsError::AboveShape {
                        log_T: 27,
                        largest: 26,
                    }
                    .into());
                }
                Ok(NodeProof {
                    interval,
                    frame: image.clone(),
                    context: Vec::new(),
                    expanded_rows: 1,
                })
            }
        }

        let node_row = rows::node()?;
        let admission = Admission::admit(DescriptorPolicy::release(), &node_row.encode())?;
        let frame = valid_node_child_frame(&node_row, &admission)?;
        let context = b"retry-context";

        for (refuse_at, expected_phase) in
            [(RefuseAt::Dispatch, "prove"), (RefuseAt::Verify, "verify")]
        {
            let scopes = NodeScopes::new(&admission, &node_row)
                .map_err(|code| format!("NodeScopes::new failed ({code})"))?;
            let mut log = Vec::new();
            let mut driver = Driver {
                prover: PostPrepareRefusal {
                    refuse_at,
                    intervals: VecDeque::from([0..3, 1..3, 0..3]),
                },
                observe: |event: ProofEvent<'_>| {
                    if let ProofEvent::NodeAttempt(attempt) = event {
                        log.push((
                            attempt.interval.clone(),
                            attempt.group,
                            attempt.retry,
                            attempt.failed_phase,
                        ));
                    }
                    Ok(())
                },
                chunks: Vec::new(),
                scopes,
            };
            let mut nodes = Nodes {
                driver: &mut driver,
                image: &frame,
                context,
                next_leaf: None,
                prefetched: None,
            };
            let children = [0..1, 1..2, 2..3]
                .into_iter()
                .map(|interval| Output {
                    proof: NodeProof {
                        interval: interval.clone(),
                        frame: frame.clone(),
                        context: context.to_vec(),
                        expanded_rows: 1,
                    },
                    shape: Shape::Base(interval),
                })
                .collect();
            let root = nodes.join(children, false)?;
            assert_eq!(root.proof.interval, 0..3);
            assert_eq!(root.proof.frame, frame);
            assert_eq!(
                log,
                [
                    (
                        0..3,
                        Some(NodeChildren::new(ChildKind::Recursive, 3)?),
                        false,
                        Some(expected_phase),
                    ),
                    (
                        1..3,
                        Some(NodeChildren::new(ChildKind::Recursive, 2)?),
                        true,
                        None,
                    ),
                    (
                        0..3,
                        Some(NodeChildren::new(ChildKind::Recursive, 2)?),
                        true,
                        None,
                    ),
                ]
            );
        }
        Ok(())
    }
}
