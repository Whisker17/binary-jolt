//! A packed RAM snapshot retained until both adjacent chunks have been sealed.

use crate::par_collect_arc;
use crate::{
    backend::{
        BackendCommitCommands, CommitBackend, CommitPlan, LevelZeroOracle, OwnedCommitInput,
        PcsExecutionError,
    },
    commit::{commit_backend_oracle_with_input, commit_snapshot, BackendProverState, ProverState},
    open::{open_snapshot_pair, open_snapshot_pair_backend_oracle},
};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::{
    commitment::BitsGeometry,
    snapshot::{
        SnapshotCertificate, SnapshotContext, SnapshotError, SnapshotIdentity, SnapshotRequest,
    },
    transcript::BinaryJoltTranscript,
};
use jolt_field::F128;
use rayon::prelude::*;
use std::sync::Arc;
use thiserror::Error;

/// The snapshot's packed words and rate-1/2 oracle share one row allocation.
pub struct Snapshot {
    identity: SnapshotIdentity,
    state: ProverState,
}

impl Snapshot {
    /// The exponent of the smallest admitted zero-extended table containing all nonzero words.
    pub fn word_exponent(words: &[u64]) -> Result<u8, SnapshotError> {
        Self::word_exponent_for_extent(nonzero_extent(words))
    }

    /// Snapshot exponent for the number of words through the last nonzero word.
    pub fn word_exponent_for_extent(end: usize) -> Result<u8, SnapshotError> {
        let size = end
            .max(32)
            .checked_next_power_of_two()
            .ok_or(SnapshotError::Words)?;
        u8::try_from(size.ilog2()).map_err(|_| SnapshotError::Words)
    }

    /// Commits the shortest admitted zero-extended table containing all nonzero
    /// words. Trailing zero words do not prevent a later snapshot from shrinking.
    /// The commit runs on the canonical session of
    /// [`SnapshotIdentity::commit_session`], which no proof identity enters.
    pub fn commit(words: &[u64]) -> Result<Self, SnapshotError> {
        Self::commit_extent(words, nonzero_extent(words))
    }

    /// [`Self::commit`] for a caller that knows `end`, one past the last
    /// nonzero word of `words`.
    pub fn commit_extent(words: &[u64], end: usize) -> Result<Self, SnapshotError> {
        Self::commit_word_source(end, |start| words.get(start..).unwrap_or_default())
    }

    /// Commits words from a source called at each four-word row's start.
    /// The packer reads up to four consecutive words and zero-pads short rows.
    /// `end` is one past the last nonzero word.
    pub fn commit_word_source<'a>(
        end: usize,
        words_from: impl Fn(usize) -> &'a [u64] + Send + Sync,
    ) -> Result<Self, SnapshotError> {
        let n = Self::word_exponent_for_extent(end)?;
        // The session checks `n` before the table is allocated.
        let mut transcript: BinaryJoltTranscript = tracing::info_span!("whir.transcript")
            .in_scope(|| SnapshotIdentity::commit_session(n))?;
        let size = 1_usize << n;
        let image_span = tracing::info_span!("continuation.snapshot.image").entered();
        let rows = par_collect_arc(size / 4, |row| {
            let mut packed = [0; 4];
            let words = words_from(4 * row);
            let source = &words[..words.len().min(4)];
            packed[..source.len()].copy_from_slice(source);
            packed
        });
        drop(image_span);
        let geometry = BitsGeometry {
            log_rows: usize::from(n) - 2,
        };
        let (commitment, state) = tracing::info_span!("continuation.snapshot.commit")
            .in_scope(|| commit_snapshot(geometry, &rows, &mut transcript))?;
        Ok(Self {
            identity: SnapshotIdentity::from_commitment(n, &commitment)?,
            state,
        })
    }

    pub fn identity(&self) -> SnapshotIdentity {
        self.identity
    }

    /// Payload bytes of the retained codeword and Merkle digests, excluding
    /// packed source rows, vector metadata and unused allocation capacity.
    pub fn retained_encoding_bytes(&self) -> usize {
        self.state.codeword.as_ref().map_or(0, Vec::len) * std::mem::size_of::<F128>()
            + std::mem::size_of_val(self.state.tree.stored_nodes())
    }

    /// Releases symbols until the CPU certificate needs to query this snapshot.
    pub fn defer_codeword(&mut self) {
        self.state.defer_codeword();
    }

    /// Packed rows for the prover's existing bit-column evaluation kernel.
    pub fn rows(&self) -> &Arc<[[u64; 4]]> {
        &self.state.core.rows
    }

    /// Consumes the retained oracle after both requests and seals are final.
    pub fn prove_certificate(
        self,
        context: &SnapshotContext,
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, SnapshotError> {
        let mut transcript = certificate_transcript(self.identity, context, out, input, seals)?;
        let mut stream = Output::default();
        open_snapshot_pair(
            self.state,
            [&out.opening()?, &input.opening()?],
            &mut transcript,
            &mut stream,
        )?;
        Ok(SnapshotCertificate {
            opening: stream.into_bytes(),
        })
    }
}

const EXTENT_BLOCK: usize = 1 << 12;

/// One past the last nonzero word. The blocks are searched from the end, so
/// the search reads only the words after the last nonzero block.
fn nonzero_extent(words: &[u64]) -> usize {
    words
        .par_rchunks(EXTENT_BLOCK)
        .enumerate()
        .find_map_first(|(block, chunk)| {
            let start = words.len() - block * EXTENT_BLOCK - chunk.len();
            let last = chunk.iter().rposition(|word| *word != 0)?;
            Some(start + last + 1)
        })
        .unwrap_or(0)
}

/// A snapshot whose level-zero oracle stays with its commit backend.
pub struct BackendSnapshot<O> {
    identity: SnapshotIdentity,
    state: BackendProverState<O>,
}

#[derive(Debug, Error)]
pub enum SnapshotExecutionError<E> {
    #[error(transparent)]
    Snapshot(#[from] SnapshotError),
    #[error(transparent)]
    Execution(#[from] PcsExecutionError<E>),
}

impl<O: LevelZeroOracle> BackendSnapshot<O> {
    /// Commits a canonical checked snapshot input on its size-only commit session.
    pub fn commit<B: CommitBackend<Error = O::Error>>(
        backend: &mut B,
        input: OwnedCommitInput,
    ) -> Result<Self, SnapshotExecutionError<O::Error>>
    where
        B::Commands: BackendCommitCommands<Oracle = O>,
    {
        let geometry = input.plan().geometry();
        let n = geometry
            .log_rows
            .checked_add(2)
            .and_then(|n| u8::try_from(n).ok())
            .ok_or(SnapshotError::Words)?;
        let plan = CommitPlan::snapshot(geometry).map_err(SnapshotError::from)?;
        if plan.context() != input.plan().context() {
            return Err(SnapshotError::Request.into());
        }
        let mut transcript: BinaryJoltTranscript = tracing::info_span!("whir.transcript")
            .in_scope(|| SnapshotIdentity::commit_session(n))?;
        let (commitment, state) = tracing::info_span!("continuation.snapshot.commit")
            .in_scope(|| commit_backend_oracle_with_input(backend, input, &mut transcript))?;
        Ok(Self {
            identity: SnapshotIdentity::from_commitment(n, &commitment)?,
            state,
        })
    }

    pub fn identity(&self) -> SnapshotIdentity {
        self.identity
    }

    /// Consumes the retained oracle after both requests and seals are final.
    pub fn prove_certificate(
        self,
        context: &SnapshotContext,
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, SnapshotExecutionError<O::Error>> {
        let mut transcript = certificate_transcript(self.identity, context, out, input, seals)?;
        let mut stream = Output::default();
        open_snapshot_pair_backend_oracle(
            self.state,
            [&out.opening()?, &input.opening()?],
            &mut transcript,
            &mut stream,
        )?;
        Ok(SnapshotCertificate {
            opening: stream.into_bytes(),
        })
    }
}

fn certificate_transcript(
    identity: SnapshotIdentity,
    context: &SnapshotContext,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
) -> Result<BinaryJoltTranscript, SnapshotError> {
    if out.snapshot != identity || input.snapshot != identity {
        return Err(SnapshotError::Request);
    }
    tracing::info_span!("whir.transcript").in_scope(|| context.transcript(out, input, seals))
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests assert successful snapshot construction"
)]
mod tests {
    use super::{commit_snapshot, nonzero_extent, Snapshot, EXTENT_BLOCK};
    use crate::open::test_support::packed;
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_kernels::column_pass::column_pass;
    use binary_jolt_transcript::{inspect_prover_lane, schedule::Output, StockKeccakInspection};
    use binary_jolt_verifier::{
        commitment::BitsGeometry,
        points::{eq_index, lift},
        snapshot::{
            verify_certificate, SnapshotCertificate, SnapshotContext, SnapshotError,
            SnapshotIdentity, SnapshotRequest,
        },
        transcript::{BinaryJoltTranscript, Identity, ProgramMode},
    };
    use jolt_field::{One, Zero, F128};
    use std::sync::Arc;

    fn identity() -> Identity {
        Identity::new(Configuration::RV64I.with(Addon::M), ProgramMode::Public, 1)
    }

    type EditRequest = fn(&mut SnapshotRequest);

    const SEALS: [[u8; 32]; 2] = [[11; 32], [13; 32]];

    fn context() -> SnapshotContext {
        SnapshotContext {
            identity: identity(),
            key_digest: [7; 32],
            cut: 1,
        }
    }

    fn words(n: u8, multiplier: u64) -> Vec<u64> {
        (0..1_u64 << n)
            .map(|word| word.wrapping_mul(multiplier))
            .collect()
    }

    /// The outgoing request of chunk 0 and the incoming one of chunk 1.
    fn requests(snapshot: &Snapshot) -> (SnapshotRequest, SnapshotRequest) {
        (request(snapshot, 0, 101), request(snapshot, 1, 303))
    }

    fn request(snapshot: &Snapshot, chunk: u32, salt: u128) -> SnapshotRequest {
        let row_point: Vec<_> = (0..usize::from(snapshot.identity().n()) - 2)
            .map(|index| F128::from_raw(salt + index as u128 + 2))
            .collect();
        let columns = Box::new(column_pass(snapshot.rows(), &row_point).unwrap());
        SnapshotRequest {
            chunk,
            snapshot: snapshot.identity(),
            row_point,
            column_point: std::array::from_fn(|index| F128::from_raw(salt + index as u128 + 17)),
            columns,
        }
    }

    fn with_another_root(snapshot: SnapshotIdentity) -> SnapshotIdentity {
        let mut root = snapshot.root();
        root[0] ^= 1;
        SnapshotIdentity::new(snapshot.n(), root, None).unwrap()
    }

    /// The canonical commit session of an exact level 0 against literal
    /// bytes: the fixed session identifier, which the verifier's
    /// `snapshot_identity_literal_preimage_vectors` pins, the instance
    /// `Word n`, then the root and no samples.
    // keep: (d) snapshot transcript absorbs the instance and root in order
    #[test]
    fn exact_snapshot_commit_absorbs_its_instance_and_root() {
        let rows: Arc<[[u64; 4]]> = vec![[17, 29, 43, 71]; 8].into();
        let mut actual: BinaryJoltTranscript = SnapshotIdentity::commit_session(5).unwrap();
        let (commitment, _) =
            commit_snapshot(BitsGeometry { log_rows: 3 }, &rows, &mut actual).unwrap();
        let mut bytes = Vec::new();
        bytes.extend(5_u64.to_le_bytes());
        bytes.extend(commitment.root);
        let mut expected = StockKeccakInspection::new(&Identity::snapshot_commit_session_id());
        expected.absorb(&bytes);
        assert_eq!(inspect_prover_lane(&actual), expected.inspect());
        assert_eq!(commitment.samples, [] as [F128; 0]);
    }

    /// A snapshot identity carries samples exactly when its schedule draws
    /// them, from `n = 14` (`s = 12`) on, and two commits of the same words
    /// agree on root and samples.
    // keep: (d) Johnson commit samples remain part of the snapshot identity
    #[test]
    fn snapshot_identity_carries_samples_from_a_johnson_level_zero() {
        let words = words(14, 0x9e37_79b9_7f4a_7c15);
        let snapshot = Snapshot::commit(&words).unwrap().identity();
        assert_eq!(snapshot.n(), 14);
        let samples = snapshot.samples().unwrap();
        assert_eq!(Snapshot::commit(&words).unwrap().identity(), snapshot);
        let exact = Snapshot::commit(&words[..1 << 13]).unwrap().identity();
        assert_eq!((exact.n(), exact.samples()), (13, None));
        for (n, samples, expected, actual) in [(13, Some(samples), 0, 2), (14, None, 2, 0)] {
            assert!(matches!(
                SnapshotIdentity::new(n, snapshot.root(), samples),
                Err(SnapshotError::Samples { expected: e, actual: a }) if (e, a) == (expected, actual)
            ));
        }
    }

    // keep: (e) certificate verifier rejects mismatched requests, context and seals
    #[test]
    fn snapshot_certificate_binds_requests_context_and_both_seals() {
        let words = words(7, 0x9e37_79b9_7f4a_7c15);
        let snapshot = Snapshot::commit(&words).unwrap();
        let (out, input) = requests(&snapshot);
        let context = context();
        let certificate = snapshot
            .prove_certificate(&context, &out, &input, &SEALS)
            .unwrap();
        verify_certificate(&context, &out, &input, &SEALS, &certificate).unwrap();
        let bytes = certificate.to_bytes(out.snapshot.n()).unwrap();
        let decoded = SnapshotCertificate::from_bytes(out.snapshot.n(), &bytes).unwrap();
        assert_eq!(decoded, certificate);
        verify_certificate(&context, &out, &input, &SEALS, &decoded).unwrap();

        for side in 0..2 {
            let mut changed = SEALS;
            changed[side][0] ^= 1;
            assert!(verify_certificate(&context, &out, &input, &changed, &certificate).is_err());
        }
        let input_changes: [(&str, EditRequest); 6] = [
            ("column value", |input| input.columns[129] += F128::one()),
            ("row point", |input| input.row_point[0] += F128::one()),
            ("column point", |input| input.column_point[7] += F128::one()),
            ("root", |input| {
                input.snapshot = with_another_root(input.snapshot);
            }),
            ("exponent", |input| {
                let (n, root) = (input.snapshot.n(), input.snapshot.root());
                input.snapshot = SnapshotIdentity::new(n - 1, root, None).unwrap();
            }),
            ("row dimension", |input| {
                let _ = input.row_point.pop();
            }),
        ];
        for (case, change) in input_changes {
            let mut changed = input.clone();
            change(&mut changed);
            let result = verify_certificate(&context, &out, &changed, &SEALS, &certificate);
            assert!(result.is_err(), "{case}");
        }
        let (mut other_out, mut other_input) = (out.clone(), input.clone());
        other_out.snapshot = with_another_root(out.snapshot);
        other_input.snapshot = other_out.snapshot;
        for (out, input) in [(&other_out, &other_input), (&input, &out)] {
            assert!(verify_certificate(&context, out, input, &SEALS, &certificate).is_err());
        }
        let rv64im = Configuration::RV64I.with(Addon::M);
        let mut changed_key = context;
        changed_key.key_digest[0] ^= 1;
        let with_identity = |configuration, mode, version| SnapshotContext {
            identity: Identity::new(configuration, mode, version),
            ..context
        };
        for (case, changed) in [
            ("key digest", changed_key),
            ("cut", SnapshotContext { cut: 2, ..context }),
            (
                "configuration",
                with_identity(Configuration::RV64I, ProgramMode::Public, 1),
            ),
            (
                "program mode",
                with_identity(rv64im, ProgramMode::Committed, 1),
            ),
            (
                "parameter set",
                with_identity(rv64im, ProgramMode::Public, 2),
            ),
        ] {
            let result = verify_certificate(&changed, &out, &input, &SEALS, &certificate);
            assert!(result.is_err(), "{case}");
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(SnapshotCertificate::from_bytes(out.snapshot.n(), &trailing).is_err());
        assert!(
            SnapshotCertificate::from_bytes(out.snapshot.n(), &bytes[..bytes.len() - 1]).is_err()
        );
    }

    // keep: (a) snapshot openings accept equal points and zero extension
    #[test]
    fn snapshot_zero_extension_shrinks_and_equal_points_are_admitted() {
        for (len, expected) in [
            (1, [17, 0, 0, 0]),
            (2, [17, 29, 0, 0]),
            (3, [17, 29, 43, 0]),
        ] {
            let snapshot = Snapshot::commit(&[17, 29, 43][..len]).unwrap();
            assert_eq!(snapshot.rows()[0], expected);
            assert!(snapshot.rows()[1..].iter().flatten().all(|word| *word == 0));
        }
        let mut words = vec![0; 128];
        words[127] = 1;
        let predecessor = Snapshot::commit(&words).unwrap();
        assert_eq!(predecessor.identity().n(), 7);
        words[127] = 0;
        words[3] = 42;
        let snapshot = Snapshot::commit(&words).unwrap();
        assert_eq!(snapshot.identity().n(), 5);
        let short = Snapshot::commit(&words[..4]).unwrap();
        assert_eq!(snapshot.identity(), short.identity());
        let out = request(&snapshot, 0, 19);
        let mut input = out.clone();
        input.chunk = 1;
        let context = SnapshotContext {
            identity: identity(),
            key_digest: [0; 32],
            cut: 1,
        };
        let seals = [[0; 32], [0; 32]];
        let certificate = snapshot
            .prove_certificate(&context, &out, &input, &seals)
            .unwrap();
        verify_certificate(&context, &out, &input, &seals, &certificate).unwrap();
        let zero = Snapshot::commit(&[]).unwrap();
        assert_eq!(zero.identity().n(), 5);
        assert!(zero.rows().iter().flatten().all(|word| *word == 0));
    }

    // keep: (c) the snapshot extent is one past the last nonzero word, wherever it falls among the search blocks
    #[test]
    fn snapshot_extent_ends_at_the_last_nonzero_word() {
        let len = 3 * EXTENT_BLOCK + 5;
        assert_eq!(nonzero_extent(&vec![0; len]), 0);
        for last in [
            0,
            4,
            5,
            EXTENT_BLOCK + 4,
            EXTENT_BLOCK + 5,
            2 * EXTENT_BLOCK + 5,
            len - 1,
        ] {
            let mut words = vec![0; len];
            words[0] = 1;
            words[last] = 2;
            assert_eq!(nonzero_extent(&words), last + 1);
        }
    }

    // keep: (e) a word-source snapshot refuses oversized extents
    #[test]
    fn snapshot_word_source_checks_the_extent() {
        let oversized = (32..usize::BITS).map(|shift| (1_usize << shift) - 1);
        for end in oversized.chain([usize::MAX]) {
            assert!(matches!(
                Snapshot::commit_word_source(end, |_| &[]),
                Err(SnapshotError::Words | SnapshotError::Exponent(_))
            ));
        }
    }

    // keep: (c) snapshot RAM projection against direct word evaluation
    #[test]
    fn snapshot_ram_value_matches_words_across_zero_extension() {
        let words = words(5, 0xd6e8_feb8_6659_fd93);
        let snapshot = Snapshot::commit(&words).unwrap();
        let request = request(&snapshot, 0, 71);
        let bit: Vec<_> = (0..6).map(|i| F128::from_raw(i + 11)).collect();
        let mut address = vec![F128::from_raw(21), F128::from_raw(37)];
        address.extend_from_slice(&request.row_point);
        for high in [
            vec![],
            vec![F128::zero()],
            vec![F128::from_raw(91), F128::from_raw(77)],
            vec![F128::one()],
        ] {
            let mut expanded = address.clone();
            expanded.extend(high);
            let direct: F128 = words
                .iter()
                .enumerate()
                .map(|(index, &word)| {
                    eq_index(&expanded, index).unwrap() * lift(word, &bit).unwrap()
                })
                .sum();
            assert_eq!(request.ram_value(&expanded, &bit).unwrap(), direct);
        }
        address[2] += F128::one();
        assert!(request.ram_value(&address, &bit).is_err());
        assert!(request.ram_value(&address[..4], &bit).is_err());
        assert!(request.ram_value(&address, &bit[..5]).is_err());
    }
    // keep: (e) certificate verifier rejects mutations in sampled and multilevel openings
    #[test]
    fn sampled_and_multilevel_certificates_reject_mutations() {
        use crate::open::open_snapshot_pair;
        use binary_jolt_verifier::{
            error::ProofDecodeError,
            grinding::GrindBits,
            snapshot::SnapshotError,
            transcript::{PreparedTranscript, RecordedTranscript},
            whir::error::{WhirError, WhirPhase},
        };
        for n in [14_u8, 18] {
            let words = words(n, 0x9e37_79b9_7f4a_7c15);
            let snapshot = Snapshot::commit(&words).unwrap();
            assert_eq!(snapshot.identity().n(), n);
            let [y_1, y_2] = snapshot.identity().samples().unwrap();
            let (out, input) = requests(&snapshot);
            let context = context();
            let mut transcript: RecordedTranscript =
                context.transcript(&out, &input, &SEALS).unwrap();
            let mut stream = Output::logged();
            open_snapshot_pair(
                snapshot.state,
                [&out.opening().unwrap(), &input.opening().unwrap()],
                &mut transcript,
                &mut stream,
            )
            .unwrap();
            let items = stream.items().to_vec();
            let certificate = SnapshotCertificate {
                opening: stream.into_bytes(),
            };
            verify_certificate(&context, &out, &input, &SEALS, &certificate).unwrap();
            let altered =
                SnapshotIdentity::new(n, out.snapshot.root(), Some([y_1 + F128::one(), y_2]))
                    .unwrap();
            let (mut changed_out, mut changed_in) = (out.clone(), input.clone());
            changed_out.snapshot = altered;
            changed_in.snapshot = altered;
            assert!(
                verify_certificate(&context, &changed_out, &changed_in, &SEALS, &certificate)
                    .is_err()
            );
            let bytes = certificate.to_bytes(n).unwrap();
            assert_eq!(
                SnapshotCertificate::from_bytes(n, &bytes).unwrap(),
                certificate
            );
            let mut start = 0;
            let mut levels = 0;
            for (i, leaves) in items
                .iter()
                .enumerate()
                .filter(|(_, item)| item.label == "whir.leaves")
            {
                levels += 1;
                let position = &items[i - 1];
                assert_eq!(position.kind, "nonce");
                let level = &items[start..i - 1];
                let message = level
                    .iter()
                    .find(|item| item.kind == "digest")
                    .unwrap_or_else(|| {
                        level
                            .iter()
                            .filter(|item| item.kind == "fields")
                            .max_by_key(|item| item.range.len())
                            .unwrap()
                    });
                for part in [leaves, position, message] {
                    let mut changed = certificate.clone();
                    changed.opening[part.range.start] ^= 1;
                    assert!(verify_certificate(&context, &out, &input, &SEALS, &changed).is_err());
                }
                start = i + 1;
            }
            assert_eq!(levels, if n == 14 { 1 } else { 2 });
            for delta in [1, 8] {
                for (len, expected, reason) in [
                    (
                        bytes.len() - delta,
                        bytes.len() - 8,
                        ProofDecodeError::Truncated,
                    ),
                    (
                        bytes.len() + delta,
                        bytes.len(),
                        ProofDecodeError::TrailingBytes,
                    ),
                ] {
                    let mut changed = certificate.clone();
                    changed.opening.resize(len, 0);
                    assert!(matches!(
                        verify_certificate(&context, &out, &input, &SEALS, &changed),
                        Err(SnapshotError::Whir(WhirError::Wire { at, error })) if at == expected && *error == reason
                    ));
                }
            }
            let terminal = transcript.grinds().last().unwrap();
            let bits = GrindBits::new(terminal.bits).unwrap();
            let prefix = transcript.inner_at(terminal.event).prepare_pow().unwrap();
            let invalid = (0..bits.nonce_bound())
                .find(|nonce| prefix.check_word(*nonce).trailing_zeros() < terminal.bits)
                .unwrap() as u32;
            let mut changed = certificate.clone();
            let last = items.last().unwrap();
            assert_eq!(last.kind, "nonce");
            changed.opening[last.range.clone()].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(verify_certificate(&context, &out, &input, &SEALS, &changed).is_err());
            changed.opening[last.range.clone()].copy_from_slice(&u64::from(invalid).to_le_bytes());
            assert!(matches!(
                verify_certificate(&context, &out, &input, &SEALS, &changed),
                Err(SnapshotError::Whir(WhirError::PhaseProofOfWork {
                    phase: WhirPhase::Closing,
                    ..
                }))
            ));
        }
    }

    // keep: (e) certificate rejects an authenticated non-codeword
    #[test]
    fn snapshot_non_codeword_oracle_uses_fresh_authenticated_openings() {
        use crate::merkle::MerkleTree;
        use binary_jolt_verifier::hash_suite::SUB_PROTOCOL_SUITE;
        use binary_jolt_verifier::{
            snapshot::SnapshotError,
            whir::{error::WhirError, params::Schedule},
        };
        // Exact levels 0 only: a Johnson commit draws its samples after the
        // root, so replacing the root here would also replace its points.
        for n in [7_u8, 13] {
            let words = words(n, 0xd6e8_feb8_6659_fd93);
            let mut snapshot = Snapshot::commit(&words).unwrap();
            let schedule = Schedule::snapshot(usize::from(n) - 2).unwrap();
            let level = &schedule.levels()[0];
            let lanes = level.lanes().unwrap();
            let domain = 1usize << level.d;
            let dimension = 1usize << level.c;
            assert!(domain > dimension);
            // Add x^K to one honest degree-<K lane. Its difference from any
            // degree-<K candidate has degree K, hence at least domain-K > 0
            // disagreements, and an exact level 0 opens every position.
            // DomainTable uses x = raw(position). Fresh paths below
            // authenticate this oracle before requests are bound.
            for position in 0..domain {
                let mut monomial = F128::from_raw(position as u128);
                for _ in 0..level.c {
                    monomial *= monomial;
                }
                snapshot.state.codeword.as_mut().unwrap()[position * lanes] += monomial;
            }
            snapshot.state.tree = MerkleTree::build_canonical(
                SUB_PROTOCOL_SUITE,
                snapshot.state.codeword.as_deref().unwrap(),
                lanes,
            )
            .unwrap();
            snapshot.identity =
                SnapshotIdentity::new(n, *snapshot.state.tree.root(), None).unwrap();
            let (out, input) = requests(&snapshot);
            let context = context();
            let certificate = snapshot
                .prove_certificate(&context, &out, &input, &SEALS)
                .unwrap();
            assert!(matches!(
                verify_certificate(&context, &out, &input, &SEALS, &certificate),
                Err(SnapshotError::Whir(
                    WhirError::FinalCodeMismatch { .. } | WhirError::ClosingIdentityMismatch
                ))
            ));
        }
    }

    /// The snapshot certificate grammar against literal bytes and
    /// events: the certificate binds the identity with its samples, both
    /// requests and both seals before any challenge. Phase 0 then draws
    /// `α_out, α_in`, the tagged `λ` at an exact level 0 (`n = 11`), and
    /// `λ, γ_0` untagged at a Johnson one (`n = 14`).
    // keep: (d) snapshot transcript binds requests and seals before challenges
    #[test]
    fn certificate_inventory_binds_both_requests_and_seals_before_challenges() {
        use crate::open::open_snapshot_pair;
        use binary_jolt_verifier::transcript::RecordedTranscript;
        use jolt_transcript::TranscriptEvent;
        type Event = TranscriptEvent<F128>;
        for n in [11_u8, 14] {
            let words = words(n, 0x9e37_79b9_7f4a_7c15);
            let snapshot = Snapshot::commit(&words).unwrap();
            let (out, input) = requests(&snapshot);
            let context = context();
            let mut recorded: RecordedTranscript =
                context.transcript(&out, &input, &SEALS).unwrap();
            let mut bytes = Vec::new();
            bytes.extend(context.key_digest);
            bytes.extend(1_u64.to_le_bytes());
            bytes.extend(u64::from(n).to_le_bytes());
            bytes.extend(out.snapshot.root());
            for y in out.snapshot.samples().into_iter().flatten() {
                bytes.extend(y.to_raw().to_le_bytes());
            }
            for request in [&out, &input] {
                for value in request
                    .row_point
                    .iter()
                    .chain(std::iter::once(&request.column_point[7]))
                    .chain(request.columns.iter())
                {
                    bytes.extend(value.to_raw().to_le_bytes());
                }
            }
            for seal in SEALS {
                bytes.extend(seal);
            }
            let mut expected =
                StockKeccakInspection::new(&identity().snapshot_certificate_session_id());
            expected.absorb(&bytes);
            assert_eq!(
                expected.inspect(),
                inspect_prover_lane(&recorded.inner_at(0))
            );
            assert_eq!(recorded.events(), [] as [Event; 0]);
            let mut stream = Output::logged();
            open_snapshot_pair(
                snapshot.state,
                [&out.opening().unwrap(), &input.opening().unwrap()],
                &mut recorded,
                &mut stream,
            )
            .unwrap();
            let certificate = SnapshotCertificate {
                opening: stream.into_bytes(),
            };
            verify_certificate(&context, &out, &input, &SEALS, &certificate).unwrap();
            let events = recorded.events();
            assert!(matches!(events[0], Event::Absorb(ref b) if b.len() == 8));
            assert_eq!(events[1], Event::Squeeze(8));
            let scalar = |event: &Event| matches!(event, Event::Challenges(v) if v.len() == 1);
            let end = if n == 11 { 5 } else { 6 };
            assert!(events[2..end].iter().all(scalar), "n={n}");
            assert!(!scalar(&events[end]), "n={n}");
        }
    }

    // keep: (c) The s=12 snapshot root matches the literal lane evaluations and leaf bytes
    #[test]
    fn u4_snapshot_commitment_matches_sparse_lane_polynomials() {
        use binary_jolt_verifier::{hash_suite::HashSuite, whir::sample::sample_coordinates};

        let mut words = vec![0; 1 << 14];
        let coefficients = [
            (0, 0, [0x81_04, 0x83_02]),
            (0, 1, [0x16_08, 0x19_01]),
            (33, 0, [0x36_04, 0x0b_82]),
            (255, 31, [0x06_81, 0x05_10]),
        ];
        for (t, lane, pair) in coefficients {
            let start = 64 * t + 2 * lane;
            words[start..start + 2].copy_from_slice(&pair);
        }
        let snapshot = Snapshot::commit_extent(&words, words.len()).unwrap();
        assert_eq!(snapshot.identity().n(), 14);

        let hash = |bytes: &[u8]| HashSuite::Sha3_256.digest(bytes);
        let mut hashes: Vec<_> = (0..512)
            .map(|x| {
                let mut w = [F128::zero(); 8];
                sample_coordinates(F128::from_raw(x), &mut w);
                let mut lanes = [F128::zero(); 32];
                for (t, lane, [lo, hi]) in coefficients {
                    let basis: F128 = w
                        .iter()
                        .enumerate()
                        .filter(|(bit, _)| (t >> bit) & 1 != 0)
                        .map(|(_, &coordinate)| coordinate)
                        .product();
                    lanes[lane] += packed([lo, hi]) * basis;
                }
                let bytes: Vec<_> = lanes
                    .iter()
                    .flat_map(|v| v.to_raw().to_le_bytes())
                    .collect();
                hash(&bytes)
            })
            .collect();
        while hashes.len() > 1 {
            hashes = hashes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| hash(pair.as_flattened()))
                .collect();
        }
        assert_eq!(snapshot.identity().root(), hashes[0]);
    }

    // keep: (e) Sampled authentication rejects a freshly committed word beyond the entry degree
    #[test]
    fn u4_snapshot_rejects_an_authenticated_johnson_word_outside_the_list() {
        use crate::merkle::MerkleTree;
        use binary_jolt_verifier::{
            hash_suite::SUB_PROTOCOL_SUITE,
            transcript::{absorb, Digest256},
            whir::{error::WhirError, params::Schedule},
        };
        use jolt_transcript::FieldTranscript;

        let n = 14;
        let words = vec![0; 1 << n];
        let mut snapshot = Snapshot::commit_extent(&words, words.len()).unwrap();
        let schedule = Schedule::snapshot(12).unwrap();
        let level = &schedule.levels()[0];
        let lanes = level.lanes().unwrap();
        let degree = (1 << level.c) + level.k;
        assert_eq!(degree, 261);
        // The lane x^261 can agree with any degree-at-most-260 lane at no
        // more than 261 points, below the entry agreement of 376.
        let codeword = snapshot.state.codeword.as_mut().unwrap();
        for (position, leaf) in codeword.chunks_exact_mut(lanes).enumerate() {
            let x = F128::from_raw(position as u128);
            leaf[0] = (0..degree).fold(F128::one(), |power, _| power * x);
        }
        snapshot.state.tree =
            MerkleTree::build_canonical(SUB_PROTOCOL_SUITE, codeword, lanes).unwrap();
        let root = *snapshot.state.tree.root();
        snapshot.identity = SnapshotIdentity::new(n, root, Some([F128::zero(); 2])).unwrap();
        let mut replay: BinaryJoltTranscript = SnapshotIdentity::commit_session(n).unwrap();
        absorb(&mut replay, &Digest256(root));
        snapshot.state.core.sample_points = (0..2).map(|_| replay.challenge().unwrap()).collect();

        let (out, input) = requests(&snapshot);
        let context = context();
        let certificate = snapshot
            .prove_certificate(&context, &out, &input, &SEALS)
            .unwrap();
        assert!(matches!(
            verify_certificate(&context, &out, &input, &SEALS, &certificate),
            Err(SnapshotError::Whir(WhirError::FinalCodeMismatch { .. }))
        ));
    }
}
