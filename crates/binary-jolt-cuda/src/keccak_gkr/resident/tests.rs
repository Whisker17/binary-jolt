#![expect(clippy::unwrap_used, reason = "test fixtures")]

#[cfg(feature = "cuda")]
pub(in crate::keccak_gkr) mod device;
mod shared;
use binary_jolt_keccak::{
    prove, verify, Claims, Opening, OutputClaim, PermutationStatement, Proof, Witness,
    WRAPPER_LABEL,
};
use binary_jolt_transcript::{schedule::EndState, LaneKeccak};
use jolt_field::F128;
use jolt_transcript::{prover_transcript, FieldTranscript, ProverState, Transcript};
use std::path::{Path, PathBuf};

use super::{
    lease::Ticket, AllocationSet, Binding, KeccakGkrBackend, ResidentPlan, Shape, CURSOR, STATE,
    WIRE,
};
use crate::keccak_gkr::{
    bytes_field, field_bytes, Driver, HostDriver, KeccakGkrInputs, Lanes, Launch, WitnessLaunch,
};

// SAFETY: the host reference accepts an immutable repr(C) binding and uses its ranges synchronously.
unsafe extern "C" {
    fn bjk_host_resident(binding: *const Binding);
}

pub(in crate::keccak_gkr) fn native() -> ProverState<LaneKeccak> {
    prover_transcript::<LaneKeccak>(&[0x36; 32], &[0x42u64; 4])
}

pub(in crate::keccak_gkr) fn sponge(end: &EndState) -> Vec<u8> {
    end.lanes
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .chain((end.absorb_pos as u32).to_le_bytes())
        .chain((end.squeeze_pos as u32).to_le_bytes())
        .collect()
}

struct Oracle {
    proof: Proof,
    claims: Claims,
    duplex: Vec<u8>,
}

struct Fixture {
    allocation: AllocationSet,
    driver: Box<dyn Driver>,
    plan: ResidentPlan,
    binding: Binding,
    statement: PermutationStatement,
    witness: Witness,
    output: OutputClaim,
}

impl Fixture {
    fn new(
        mut driver: Box<dyn Driver>,
        n: usize,
        counts: [Option<usize>; 2],
        zero: bool,
        ticked: u32,
    ) -> Self {
        let shape = Shape::new(n, 12).unwrap();
        let [s, p] = counts;
        let plan = KeccakGkrBackend::resident_plan(shape, s, p, ticked)
            .unwrap()
            .unwrap();
        let d = &mut driver;
        let sizes = plan.region_bytes();
        let mut base = (d.alloc(sizes.iter().sum::<usize>() + 255).unwrap() + 255) & !255;
        let regions = sizes.map(|size| {
            let ptr = base;
            base += size as u64;
            ptr
        });
        let duplex = d.alloc(208).unwrap();
        let instance = d.alloc(16 * n).unwrap();
        let lanes = d.alloc(400).unwrap();
        let common = if ticked == 0 {
            0
        } else {
            d.alloc(16 * shape.layer_rounds() * ticked.count_ones() as usize)
                .unwrap()
        };
        // SAFETY: the driver just acquired fresh, exclusive allocations. All
        // variants and replays of this fixture use this single owner.
        let allocation = unsafe { AllocationSet::claim(1, regions, [duplex, instance, lanes]) };
        Self::initialize(driver, allocation, plan, common, zero)
    }

    fn initialize(
        mut driver: Box<dyn Driver>,
        allocation: AllocationSet,
        plan: ResidentPlan,
        common: u64,
        zero: bool,
    ) -> Self {
        let shape = plan.geometry.shape;
        let n = shape.n_log();
        let [s, p] = plan.corners;
        let regions = allocation.regions;
        let [duplex, instance, lanes] = allocation.inputs;
        let start = if s.is_some() && p.unwrap_or(0) > 0 {
            shape.n() / 2
        } else {
            0
        };
        let mut inputs = vec![[0u64; 25]; s.unwrap_or(0).max(start + p.unwrap_or(0))];
        if !zero {
            for (i, v) in inputs.iter_mut().enumerate() {
                if i < s.unwrap_or(0)
                    || (i >= shape.n() / 2 && i - shape.n() / 2 < p.unwrap_or(0) && s.is_some())
                    || (s.is_none() && i < p.unwrap_or(0))
                {
                    *v = std::array::from_fn(|lane| {
                        ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (lane as u64 + 1))
                            .rotate_left(lane as u32)
                    });
                }
            }
        }

        let source = Lanes::new(KeccakGkrInputs::Partitions {
            shape,
            short: s.map(|l| &inputs[..l]),
            sponge: p.map(|l| &inputs[start..start + l]),
        })
        .unwrap();
        let point = (0..n)
            .map(|i| match i % 4 {
                1 => F128::from_raw(1),
                3 => F128::from_raw(0),
                _ => F128::from_raw((0x9876 << 64) | (0x1234 + i as u128)),
            })
            .collect();
        let output = OutputClaim::of_inputs(shape, &inputs, point).unwrap();
        let witness = Witness::generate(shape, &inputs).unwrap();
        let d = &mut driver;
        d.upload(regions[4], plan.constants()).unwrap();
        source.upload(&mut **d, regions[0]).unwrap();
        d.upload(duplex, &sponge(&EndState::capture(&native()).unwrap()))
            .unwrap();
        d.upload(instance, &field_bytes(&output.instance)).unwrap();
        d.upload(lanes, &field_bytes(&output.lanes)).unwrap();
        let binding = plan
            .binding(regions, [duplex, instance, lanes], common, true, [])
            .unwrap();
        d.launch(&Launch::Witness(WitnessLaunch::new(
            binding.extent,
            source.counts,
        )))
        .unwrap();
        d.synchronize().unwrap();
        Self {
            allocation,
            driver,
            plan,
            binding,
            statement: PermutationStatement::new(shape, output.clone()).unwrap(),
            witness,
            output,
        }
    }

    fn replace_placement(self, counts: [Option<usize>; 2]) -> Self {
        let [s, p] = counts;
        let plan = KeccakGkrBackend::resident_plan(self.plan.geometry.shape, s, p, 0)
            .unwrap()
            .unwrap();
        assert_eq!(self.plan.region_bytes(), plan.region_bytes());
        self.allocation.check(self.allocation.generation()).unwrap();
        Self::initialize(self.driver, self.allocation, plan, 0, false)
    }

    fn read(&mut self, address: u64, n: usize) -> Vec<u8> {
        let mut bytes = vec![0; n];
        self.driver.download(address, &mut bytes).unwrap();
        bytes
    }

    fn status(&mut self) -> u32 {
        u32::from_le_bytes(
            self.read(self.binding.control + CURSOR, 4)
                .try_into()
                .unwrap(),
        )
    }

    fn assert_wire_overflow(&mut self, limit: u32) {
        let fields = self.read(self.binding.control + CURSOR + 4, 4);
        assert_eq!(u32::from_le_bytes(fields.try_into().unwrap()), limit);
        assert_eq!(self.status(), 1);
    }

    fn claims(&mut self) -> Claims {
        let n = self.plan.geometry.shape.n_log();
        let fields = bytes_field(&self.read(self.binding.control + STATE, 134 * 16));
        let opening = |start: usize, len: usize, i: usize| Opening {
            point: fields[start..start + len].to_vec(),
            value: fields[131 + i],
        };
        Claims {
            middle: Some(opening(0, n + 12, 0)),
            inputs: opening(44, n + 12, 1),
            output: opening(88, n + 11, 2),
        }
    }

    fn receipt(&mut self) -> Vec<u8> {
        let mut receipt = self.status().to_le_bytes().to_vec();
        receipt.extend(self.read(self.binding.control + WIRE, self.plan.proof_bytes()));
        receipt
    }

    fn decode(&self, receipt: &[u8]) -> (Proof, u128) {
        let (status, wire) = receipt.split_at(4);
        let proof = self
            .plan
            .proof(u32::from_le_bytes(status.try_into().unwrap()), wire)
            .unwrap();
        (proof, self.plan.nonce_encode_ns.get())
    }

    // A completed search charges the entire batch containing the minimum nonce.
    fn expected_trials(&self, receipt: &[u8], scalar_batch: u64, large_batch: u64) -> u64 {
        let sites = &self.plan.program.sites;
        let nonces = &receipt[4 + self.plan.program.fields as usize * 16..];
        assert_eq!(nonces.len(), 2 * sites.len());
        sites
            .iter()
            .zip(nonces.as_chunks::<2>().0)
            .map(|(bits, &pair)| {
                let batch = if bits.get() <= 2 {
                    scalar_batch
                } else {
                    large_batch
                };
                let minimum = u64::from(u16::from_le_bytes(pair));
                ((minimum / batch + 1) * batch).min(bits.nonce_bound())
            })
            .sum()
    }

    fn oracle(&self) -> Oracle {
        let mut cpu = native();
        let (proof, claims) = prove(&mut cpu, &self.statement, &self.witness).unwrap();
        Oracle {
            proof,
            claims,
            duplex: sponge(&EndState::capture(&cpu).unwrap()),
        }
    }

    fn compare(&self, receipt: &[u8], expected: &Oracle) -> u128 {
        let (proof, encode_ns) = self.decode(receipt);
        assert_eq!(proof.nonces, expected.proof.nonces);
        assert_eq!(proof.messages, expected.proof.messages);
        assert_eq!(
            verify(&mut native(), &self.statement, &proof).unwrap(),
            expected.claims
        );
        encode_ns
    }

    fn check_state(&mut self, expected: &Oracle) {
        assert_eq!(self.claims(), expected.claims);
        assert_eq!(self.read(self.binding.duplex, 208), expected.duplex);
    }
}

fn host(n: usize, counts: [Option<usize>; 2], tick: u32) -> Fixture {
    Fixture::new(Box::<HostDriver>::default(), n, counts, false, tick)
}

// keep: (d) Every compressed coefficient, nonce, opening and duplex cursor matches the wrapper.
#[test]
fn resident_wrapper() {
    for (n, counts) in [
        (9, [None, Some(0)]),
        (10, [Some(511), Some(1)]),
        (11, [Some(513), Some(1)]),
    ] {
        let mut f = host(n, counts, 0);
        // SAFETY: the host driver owns all ranges of this exact plan through the call.
        unsafe { bjk_host_resident(&raw const f.binding) };
        let expected = f.oracle();
        let receipt = f.receipt();
        let _encode_ns = f.compare(&receipt, &expected);
        f.check_state(&expected);
        let trials = f.read(f.binding.control + CURSOR + 32, 8);
        assert_eq!(
            u64::from_le_bytes(trials.try_into().unwrap()),
            f.expected_trials(&receipt, 1, 1)
        );
        let mut t = native();
        t.append(&1u64);
        t.append_bytes(WRAPPER_LABEL);
        for x in &f.output.instance {
            t.append(x);
        }
        let schedule = binary_jolt_keccak::gkr_schedule(f.plan.geometry.shape).unwrap();
        let (_, _, records) = schedule.prove(&mut t, &f.witness, &f.output).unwrap();
        let draws = f.read(f.binding.control + 540_672, 16 * records.squeezed.len());
        assert_eq!(bytes_field(&draws), records.squeezed);
        let end = f.read(f.binding.duplex, 208);
        let next: F128 = t.challenge().unwrap();
        assert_eq!(next, bytes_field(&end[104..120])[0]);
    }
}

// keep: (a) The planner separates long-lived S12 from the scratch recycled after split.
#[test]
fn leases_and_ticks() {
    use super::Phase;
    assert!(KeccakGkrBackend::resident_plan(Shape::new(9, 24).unwrap(), Some(1), None, 0).is_err());
    let shape = Shape::new(18, 12).unwrap();
    assert!(KeccakGkrBackend::resident_plan(shape, None, None, 0)
        .unwrap()
        .is_none());
    assert!(KeccakGkrBackend::resident_plan(shape, Some(1), None, 1).is_err());
    for (n, bytes) in [(18, 184_547_136usize), (24, 11_753_355_264)] {
        let shape = Shape::new(n, 12).unwrap();
        let count = Some(shape.n() / 2);
        let plan = KeccakGkrBackend::resident_plan(shape, count, count, 3 << 10)
            .unwrap()
            .unwrap();
        let sizes = plan.region_bytes();
        assert_eq!(
            sizes[..4].iter().sum::<usize>(),
            bytes.next_multiple_of(256)
        );
        assert_eq!(sizes[4], 8 << 20);
        assert!(sizes[0] >= 304 * (shape.n() / 2 + shape.n() / 4));
        plan.check_early_reuse();
        let mut base = 256;
        let regions = sizes.map(|size| {
            let old = base;
            base += size as u64;
            old
        });
        let inputs = [base, base + 256, base + 1024];
        // SAFETY: this synthetic reservation is used only for layout checks and never dispatched.
        let owner = unsafe { AllocationSet::claim(4, regions, inputs) };
        let bound = plan.bind(&owner, 4, Some(base + 2048)).unwrap();
        assert_eq!(bound.generation(), 4);
        let phases = bound.phases();
        assert_eq!(phases.len(), 40);
        assert_eq!(
            &phases[phases.len() - 3..],
            &[Phase::Terminals(11), Phase::Beta(11), Phase::Tail]
        );
        assert!(plan.bind(&owner, 4, None).is_err());
        assert!(plan.bind(&owner, 4, Some(base)).is_err());
    }
}

// keep: (b) An ambiguous dispatch must poison the generation even after a successful forward walk.
#[test]
fn lease_reuse_and_poison() {
    use super::KeccakGkrError;
    let f = host(9, [Some(1), None], 0);
    let owner = &f.allocation;
    let normal = owner.captured(1, f.plan.key(), 7).unwrap();
    let diagnostic = owner.captured(1, f.plan.key(), 7).unwrap();
    let run = |ticket: &Ticket, g| ticket.submit(g, &f.plan, || Ok(()), || Ok(()));
    assert!(run(&normal, 2).is_err());
    run(&normal, 1).unwrap();
    assert!(run(&diagnostic, 1).is_err());
    assert!(diagnostic.finish(1, Ok(0)).is_err());
    assert!(normal.owns_flight(1));
    normal.finish(1, Ok(0)).unwrap();
    run(&diagnostic, 1).unwrap();
    assert!(diagnostic.finish(1, Err(KeccakGkrError::Poisoned)).is_err());
    assert!(run(&normal, 1).is_err());
    assert!(owner.recover_after(1, |_| Ok(()), |_| Ok(())).is_err());
    let failed = |_| Err(KeccakGkrError::Poisoned);
    let mut initialized = false;
    assert!(owner
        .recover_after(2, failed, |_| {
            initialized = true;
            Ok(())
        })
        .is_err());
    assert!(!initialized);
    assert!(owner.recover_after(2, |_| Ok(()), failed).is_err());
    assert!(run(&normal, 1).is_err());
    let mut fences = 0;
    owner
        .recover_after(
            2,
            |stream| {
                assert_eq!(stream, 7);
                fences += 1;
                Ok(())
            },
            |_| {
                initialized = true;
                Ok(())
            },
        )
        .unwrap();
    assert!(initialized);
    assert_eq!(fences, 2);
    assert!(run(&normal, 1).is_err());
    assert!(run(&diagnostic, 2).is_err());
    let new = owner.captured(2, f.plan.key(), 7).unwrap();
    run(&new, 2).unwrap();
    assert!(new.finish(1, Ok(0)).is_err());
    assert!(run(&new, 2).is_err());
}

// keep: (b) Equal byte counts cannot substitute for the captured logical block placement.
#[test]
fn placement_identity() {
    let f = host(11, [Some(513), Some(1)], 0);
    let original = f.allocation.captured(1, f.plan.key(), 7).unwrap();
    original.submit(1, &f.plan, || Ok(()), || Ok(())).unwrap();
    original.finish(1, Ok(0)).unwrap();
    let mut f = f.replace_placement([Some(1), Some(513)]);
    let mut dispatched = false;
    assert!(original
        .submit(
            1,
            &f.plan,
            || Ok(()),
            || {
                dispatched = true;
                Ok(())
            }
        )
        .is_err());
    assert!(!dispatched);
    assert_eq!(f.allocation.geometry_mismatches(), 1);
    let replacement = f.allocation.captured(1, f.plan.key(), 7).unwrap();
    replacement
        .submit(
            1,
            &f.plan,
            || Ok(()),
            || {
                // SAFETY: the fixture owns the reinitialized ranges for this placement.
                unsafe { bjk_host_resident(&raw const f.binding) };
                Ok(())
            },
        )
        .unwrap();
    replacement.finish(1, Ok(f.status())).unwrap();
    let receipt = f.receipt();
    let _encode_ns = f.compare(&receipt, &f.oracle());
    assert_eq!(f.allocation.capture_misses(), 2);
}

// Stop just before the last terminal triple, middle value or 64 input slices.
fn wire_suffixes() -> [u32; 3] {
    let input = 2 * (4 + 6) + 64;
    let middle = 2 * 6 + 1;
    [3 + middle + input, 1 + input, 64]
}

// keep: (e) Each truncated wire fails at the first send past the limit.
#[test]
fn short_wire_boundaries() {
    for suffix in wire_suffixes() {
        let mut f = host(9, [Some(1), None], 0);
        f.binding.fields -= suffix;
        // SAFETY: shortening the wire moves nonces earlier within the same
        // control region. The fixture retains every range through completion.
        unsafe { bjk_host_resident(&raw const f.binding) };
        f.assert_wire_overflow(f.binding.fields);
    }
}

// keep: (e) A fourth rejected product point must fail without a second nonce or proof publication.
#[test]
fn filtered_draw_limit() {
    for attempts in [3, 4] {
        let mut f = host(9, [Some(1), None], 0);
        f.binding.fault = attempts;
        // SAFETY: the host driver owns every binding through completion.
        unsafe { bjk_host_resident(&raw const f.binding) };
        let status = f.status();
        let counter = |bytes: Vec<u8>| u32::from_le_bytes(bytes.try_into().unwrap());
        let nonces = counter(f.read(f.binding.control + CURSOR + 16, 4));
        let samples = counter(f.read(f.binding.control + CURSOR + 24, 4));
        if attempts == 4 {
            assert_eq!((status, nonces, samples), (5, 2, 10));
        } else {
            assert_eq!(status, 0);
            assert_eq!(nonces as usize, f.plan.program.sites.len());
            assert_eq!(samples, nonces + 10 + 12 * 3);
        }
    }
}

// keep: (b) A pending error leaves W untouched. Either in-place walk can fail after dispatch.
#[test]
fn dispatch_failure_ownership() {
    use super::KeccakGkrError;
    let f = host(9, [Some(1), None], 0);
    let lease = f.allocation.captured(1, f.plan.key(), 7).unwrap();
    let mut dispatched = false;
    let failure = || {
        Err(KeccakGkrError::Driver {
            operation: "injected",
            status: 71,
        })
    };
    assert!(lease
        .submit(1, &f.plan, failure, || {
            dispatched = true;
            Ok(())
        })
        .is_err());
    assert!(!dispatched);
    f.allocation.check(1).unwrap();
    assert!(lease.submit(1, &f.plan, || Ok(()), failure).is_err());
    assert!(matches!(
        f.allocation.check(1),
        Err(KeccakGkrError::Poisoned)
    ));
    for fault in [10, 11] {
        let mut f = host(9, [Some(1), None], 0);
        f.binding.fault = fault;
        let lease = f.allocation.captured(1, f.plan.key(), 7).unwrap();
        lease
            .submit(
                1,
                &f.plan,
                || Ok(()),
                || {
                    // SAFETY: the fixture owns all host ranges through completion.
                    unsafe { bjk_host_resident(&raw const f.binding) };
                    Ok(())
                },
            )
            .unwrap();
        let status = f.status();
        assert_eq!(status, fault);
        assert!(lease.finish(1, Ok(status)).is_err());
        assert!(matches!(
            f.allocation.check(1),
            Err(KeccakGkrError::Poisoned)
        ));
        assert!(f.plan.proof(status, &[]).is_err());
    }
}

// The native runner writes this section with json.dumps next to the extracted
// archive. Its absolute JUnit path identifies this run even with concurrent jobs.
fn results_directory(config: &str) -> Option<PathBuf> {
    let (_, junit) = config.rsplit_once("[profile.default.junit]")?;
    let path = junit.trim_start().lines().next()?.strip_prefix("path = ")?;
    let report: PathBuf = serde_json::from_str(path).ok()?;
    if !report.is_absolute() || report.file_name()? != "native-cuda.xml" {
        return None;
    }
    report.parent().map(Path::to_owned)
}

// keep: (a) Captured timing receipts belong to the run that produced the native test report.
#[test]
fn native_results_directory() {
    let config = r#"[profile.default.junit]
path = "/build/out dir/results-123/native-cuda.xml"
"#;
    assert_eq!(
        results_directory(config).unwrap(),
        Path::new("/build/out dir/results-123")
    );
    assert!(results_directory(&config.replace("/build", "build")).is_none());
    assert!(results_directory(&config.replace("native-cuda", "other")).is_none());
}

// keep: (e) A corrupted captured copy must fail even when the original device wire is correct.
#[test]
fn corrupted_drain() {
    let mut f = host(9, [Some(1), None], 0);
    // SAFETY: all host ranges belong to the fixture through completion.
    unsafe { bjk_host_resident(&raw const f.binding) };
    let mut receipt = f.receipt();
    assert!(f.plan.proof(1, &receipt[4..]).is_err());
    assert!(f.plan.proof(0, &receipt[5..]).is_err());
    receipt[4] ^= 1;
    let (changed, _) = f.decode(&receipt);
    assert_ne!(changed.messages, f.oracle().proof.messages);
    assert!(verify(&mut native(), &f.statement, &changed).is_err());
    receipt[4] ^= 1;
    receipt[4 + f.plan.program.fields as usize * 16] ^= 1;
    if let Ok(altered) = f.plan.proof(0, &receipt[4..]) {
        assert_ne!(altered.nonces, f.oracle().proof.nonces);
    }
}

impl AllocationSet {
    pub(in crate::keccak_gkr) fn failed_replay(&self, plan: &ResidentPlan, check: impl FnOnce()) {
        let g = self.generation();
        let t = self.captured(g, plan.key(), 1).unwrap();
        t.submit(g, plan, || Ok(()), || Ok(())).unwrap();
        assert!(t.finish(g, Ok(1)).is_err());
        check();
        self.recover_after(g + 1, |_| Ok(()), |_| Ok(())).unwrap();
    }
}

#[cfg(feature = "test-utils")]
pub(in crate::keccak_gkr) fn split_fixture(
    driver: Box<dyn Driver>,
    n: usize,
    counts: [Option<usize>; 2],
) -> (Box<dyn Driver>, Binding, Claims, Witness) {
    let f = Fixture::new(driver, n, counts, false, 0);
    let claims = f.oracle().claims;
    (f.driver, f.binding, claims, f.witness)
}
