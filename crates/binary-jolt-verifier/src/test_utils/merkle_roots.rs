//! Merkle roots per rate block of the overwrite duplex, measured on recorded sessions.
//!
//! The duplex writes a phase's bytes from rate offset 0: the session id and the
//! instance open the first phase, and each nonempty squeeze or draw ends one.
//! The unrecorded integer query is merged into the phase around it, which can
//! only bring roots closer together.

use crate::{
    admission::Admission,
    advice::{AdviceError, AdviceIdentity},
    commitment::BitsCommitmentScheme,
    key::{static_transcript_descriptor, ProgramKey},
    snapshot::{
        snapshot_opening, SnapshotCertificate, SnapshotCertificateBytes, SnapshotContext,
        SnapshotError, SnapshotIdentity, SnapshotRequest,
    },
    transcript::RecordedTranscript,
    whir::{merkle::MerkleScratch, WhirBits},
};
use binary_jolt_transcript::LANE_RATE_BYTES;
use jolt_transcript::TranscriptEvent;
use std::{cell::RefCell, collections::BTreeSet, error::Error};

std::thread_local! {
    static ROOTS: RefCell<Option<BTreeSet<[u8; 32]>>> = const { RefCell::new(None) };
}

pub(crate) fn absorbed(root: &[u8; 32]) {
    ROOTS.with_borrow_mut(|roots| {
        if let Some(roots) = roots {
            let _ = roots.insert(*root);
        }
    });
}

/// One phase: the Merkle roots it absorbs, and the most of them whose last
/// byte lies in one rate block, at the phase's alignment and at the worst one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseRoots {
    pub roots: usize,
    pub per_block: usize,
    pub per_window: usize,
}

impl PhaseRoots {
    pub fn of(phase: &[u8], roots: &BTreeSet<[u8; 32]>) -> Self {
        let ends: Vec<usize> = phase
            .windows(32)
            .enumerate()
            .filter(|(_, bytes)| <&[u8; 32]>::try_from(*bytes).is_ok_and(|b| roots.contains(b)))
            .map(|(start, _)| start + 31)
            .collect();
        let per_block = ends
            .chunk_by(|a, b| a / LANE_RATE_BYTES == b / LANE_RATE_BYTES)
            .map(<[usize]>::len)
            .max()
            .unwrap_or(0);
        let per_window = ends
            .iter()
            .enumerate()
            .map(|(i, &first)| {
                ends.iter()
                    .skip(i)
                    .take_while(|&&end| end < first + LANE_RATE_BYTES)
                    .count()
            })
            .max()
            .unwrap_or(0);
        Self {
            roots: ends.len(),
            per_block,
            per_window,
        }
    }
}

/// A recorded session and the Merkle roots that its verifier absorbed.
pub struct Recorded {
    pub transcript: RecordedTranscript,
    pub roots: BTreeSet<[u8; 32]>,
}

impl Recorded {
    /// Runs a session, collecting the roots it absorbs.
    pub fn record<E>(run: impl FnOnce() -> Result<RecordedTranscript, E>) -> Result<Self, E> {
        struct Restore(Option<BTreeSet<[u8; 32]>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ROOTS.set(self.0.take());
            }
        }
        let _restore = Restore(ROOTS.replace(Some(BTreeSet::new())));
        let transcript = run()?;
        let roots = ROOTS.take().unwrap_or_default();
        Ok(Self { transcript, roots })
    }

    /// The bytes that each phase absorbs, in order.
    pub fn phases(&self) -> Vec<Vec<u8>> {
        let script = self.transcript.script();
        let mut phases = vec![[script.session_id.as_slice(), &script.instance].concat()];
        let mut squeezed = false;
        for event in self.transcript.events() {
            let (absorbed, squeeze) = match event {
                TranscriptEvent::Absorb(bytes) => (bytes.as_slice(), 0),
                TranscriptEvent::Squeeze(bytes) => (&[][..], *bytes),
                TranscriptEvent::Challenges(values) => (&[][..], values.len()),
            };
            if !absorbed.is_empty() {
                if squeezed {
                    phases.push(Vec::new());
                    squeezed = false;
                }
                if let Some(phase) = phases.last_mut() {
                    phase.extend_from_slice(absorbed);
                }
            }
            squeezed |= squeeze > 0;
        }
        phases
    }

    /// Each phase's roots among `roots`, or `None` when a root that this
    /// session absorbed is missing from its recorded bytes.
    pub fn phase_roots(&self, roots: &BTreeSet<[u8; 32]>) -> Option<Vec<PhaseRoots>> {
        let phases = self.phases();
        let complete = self.roots.iter().all(|root| {
            phases
                .iter()
                .any(|phase| phase.windows(32).any(|bytes| bytes == root))
        });
        complete.then(|| {
            phases
                .iter()
                .map(|phase| PhaseRoots::of(phase, roots))
                .collect()
        })
    }
}

/// Each session's largest counts over its phases, against the roots that any
/// of the sessions absorbed, or `None` when a session lost one of its roots.
pub fn worst(sessions: &[(String, Recorded)]) -> Option<Vec<(&str, PhaseRoots)>> {
    let roots: BTreeSet<[u8; 32]> = sessions
        .iter()
        .flat_map(|(_, session)| session.roots.iter().copied())
        .collect();
    sessions
        .iter()
        .map(|(label, session)| {
            let worst = session.phase_roots(&roots)?.into_iter().fold(
                PhaseRoots::default(),
                |worst, phase| PhaseRoots {
                    roots: worst.roots.max(phase.roots),
                    per_block: worst.per_block.max(phase.per_block),
                    per_window: worst.per_window.max(phase.per_window),
                },
            );
            Some((label.as_str(), worst))
        })
        .collect()
}

/// The commit session of a snapshot.
pub fn snapshot_commit(snapshot: SnapshotIdentity) -> Result<Recorded, SnapshotError> {
    Recorded::record(|| snapshot.commit().map(|(transcript, _)| transcript))
}

/// The certificate session of the cut between two verified chunks.
pub fn snapshot_certificate(
    context: &SnapshotContext,
    out: &SnapshotRequest,
    input: &SnapshotRequest,
    seals: &[[u8; 32]; 2],
    certificate: &SnapshotCertificate,
) -> Result<Recorded, SnapshotError> {
    Recorded::record(|| {
        snapshot_opening(
            context,
            out,
            input,
            seals,
            SnapshotCertificateBytes::new(&certificate.opening),
            &mut MerkleScratch::default(),
        )
    })
}

/// The commitment session of an advice region.
pub fn advice_commit(identity: &AdviceIdentity) -> Result<Recorded, AdviceError> {
    Recorded::record(|| identity.commit().map(|(transcript, _)| transcript))
}

/// The static commitment session that admits a committed program's key.
pub fn static_commit(
    key: &ProgramKey<WhirBits>,
    admission: &Admission,
) -> Result<Recorded, Box<dyn Error>> {
    Recorded::record(|| {
        let mut transcript: RecordedTranscript = static_transcript_descriptor(
            key.descriptor_digest(),
            key.program_digest(),
            key.metadata(),
            admission,
        )?;
        let _ = WhirBits::verify_static_commit(
            &(),
            key.hash_suite(),
            key.metadata().geometry,
            key.static_key(),
            &mut transcript,
        )?;
        Ok(transcript)
    })
}
