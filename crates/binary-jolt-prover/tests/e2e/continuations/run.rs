//! A proved, joined execution and the edits that its seams must refuse.
use binary_jolt_verifier::{
    continuation::requests, proof::stream::Stream, transcript::preamble, verifier::Bytes,
};

use super::*;

pub(super) fn builder<'a>(
    p: &'a Preprocessing,
    statement: &'a Statement,
    log_t: TraceExponent,
    sizes: Option<&'a [u8]>,
) -> Result<ChunkBuilder<'a, WhirBits>, ChunkingError> {
    ChunkBuilder::new(p, statement, log_t, sizes, &PARAMETERS)
}

pub(super) fn cut(
    p: &Preprocessing,
    statement: &Statement,
    log_t: TraceExponent,
    facts: &[CycleFacts],
    sizes: Option<&[u8]>,
) -> Result<ChunkWitnesses, ChunkingError> {
    chunk_execution(p, statement, log_t, facts, sizes, &PARAMETERS)
}

pub(super) fn verify_chunk(
    p: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
) -> Result<VerifiedChunk, BinaryJoltVerifierError> {
    verify(VerifyRequest::chunk_bytes(
        p,
        statement,
        proof,
        Chunk::default(),
    ))
}

fn single<'a>(
    p: &'a VerifierPreprocessing<WhirBits>,
    statement: &'a Statement,
    proof: &'a [u8],
) -> VerifyRequest<WhirBits, Bytes<'a, WhirBits>, Single> {
    VerifyRequest::bytes(
        p,
        statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    )
}

pub(super) fn verify_single(
    p: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
) -> Result<(), BinaryJoltVerifierError> {
    verify(single(p, statement, proof)).map(drop)
}

pub(super) fn join(
    p: &VerifierPreprocessing<WhirBits>,
    execution: &ExecutionStatement,
    chunks: &[ChunkProof],
    certificates: &[SnapshotCertificate],
) -> Result<(), JoinError> {
    compose(
        FlatDecoded::new(p, execution, chunks, certificates),
        NoObserver,
    )
}

/// Joins an execution that fits one chunk.
pub(super) fn join_single(
    p: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: Vec<u8>,
) -> Result<(), JoinError> {
    let execution = ExecutionStatement {
        statement: statement.clone(),
        n_max: 1,
    };
    let statement = statement.clone();
    join(p, &execution, &[ChunkProof { statement, proof }], &[])
}

/// The proof of a backend that forges one batch, which the prover's own checks reject.
pub(super) fn forge(
    p: &Preprocessing,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    forged: ForgedBackend,
) -> Vec<u8> {
    let _ = prove_admitted_in(
        p,
        statement,
        witness,
        None,
        backend(),
        &forged,
        &p.registered_parameters().unwrap(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap_err();
    forged.take_proof()
}

macro_rules! endpoints {
    ($($name:ident: $type:ty = $($role:ident)|+;)+) => {$(
        pub(super) fn $name(statement: &mut Statement) -> &mut $type {
            match statement.continuation.as_mut().unwrap() {
                $(Continuation::$role { $name, .. })|+ => $name,
                _ => panic!("the role has no such endpoint"),
            }
        }
    )+};
}

endpoints! {
    c: u32 = Middle | Last;
    t_c: u64 = First | Middle;
    pc_out: u64 = First | Middle;
    r_in: Vec<u64> = Middle | Last;
    r_out: Vec<u64> = First | Middle;
    snapshot_in: SnapshotIdentity = Middle | Last;
    snapshot_out: SnapshotIdentity = First | Middle;
}

pub(super) fn pc_in(statement: &mut Statement) -> &mut u64 {
    match statement.continuation.as_mut().unwrap() {
        Continuation::First { pc_in, .. }
        | Continuation::Middle { pc_in, .. }
        | Continuation::Last { pc_in, .. } => pc_in,
    }
}

pub(super) fn site(log: &[Item], label: &str) -> usize {
    log.iter()
        .find(|item| item.label == label)
        .unwrap()
        .range
        .start
}

pub(super) fn outputs<'a>(
    log: &'a [Item],
    label: &'a str,
) -> impl DoubleEndedIterator<Item = usize> + 'a {
    log.iter()
        .filter(move |item| item.label == label && item.kind == "output")
        .map(|item| item.range.start)
}

/// Where the Last role sends its final RAM value, or where another role would.
pub(super) fn ram_final(log: &[Item], present: bool) -> usize {
    outputs(log, "memory.read").next_back().unwrap() + if present { 0 } else { 16 }
}

pub(super) fn snapshots(proof: &[u8], log: &[Item]) -> SnapshotValues {
    let columns = |label| {
        log.iter().find(|item| item.label == label).map(|item| {
            let mut stream = Stream::new(&proof[item.range.clone()], item.range.start);
            let columns = stream.values().unwrap();
            stream.finish().unwrap();
            Box::new(columns)
        })
    };
    SnapshotValues {
        c_in: columns("snapshot.in"),
        c_out: columns("snapshot.out"),
    }
}

/// A proved execution with its receipts and wire logs, which a sealer leaves empty.
pub(super) struct Run<'a> {
    pub(super) p: &'a Preprocessing,
    pub(super) execution: ExecutionStatement,
    pub(super) chunks: Vec<ChunkProof>,
    pub(super) receipts: Vec<VerifiedChunk>,
    pub(super) certificates: Vec<SnapshotCertificate>,
    pub(super) logs: Vec<Vec<Item>>,
}

impl<'a> Run<'a> {
    pub(super) fn new(p: &'a Preprocessing, statement: &Statement, n_max: usize) -> Self {
        Self {
            p,
            execution: ExecutionStatement {
                statement: statement.clone(),
                n_max: n_max as u32,
            },
            chunks: Vec::new(),
            receipts: Vec::new(),
            certificates: Vec::new(),
            logs: Vec::new(),
        }
    }

    /// Proves, verifies, certifies and joins `prepared`.
    pub(super) fn prove(
        p: &'a Preprocessing,
        statement: &Statement,
        prepared: ChunkWitnesses,
    ) -> Self {
        let mut run = Self::new(p, statement, prepared.chunks.len());
        for chunk in prepared.chunks {
            let (proof, mut logs) = wire_log::capture(|| {
                prove(p, &chunk.statement, &chunk.witness, backend()).unwrap()
            });
            run.push(chunk.statement, proof, logs.pop().unwrap());
        }
        run.certify(prepared.snapshots);
        run
    }

    /// Seals the chunks of `builder` as it emits them, then joins them.
    pub(super) fn stream(
        p: &'a Preprocessing,
        statement: &Statement,
        builder: ChunkBuilder<'_, WhirBits>,
        facts: &[CycleFacts],
    ) -> Self {
        let mut run = Self::new(p, statement, 0);
        let (mut builder, mut sealer) = builder
            .with_validated_trace(facts)
            .unwrap()
            .into_prover(backend())
            .into_parts();
        let mut seal = |chunk: ChunkWitness| {
            assert!(chunk.admission.is_some());
            let output = sealer.prove(chunk).unwrap();
            run.chunks.push(output.chunk);
            run.certificates.extend(output.certificate);
        };
        for &fact in facts {
            builder.push(fact).unwrap().into_iter().for_each(&mut seal);
        }
        seal(builder.finish().unwrap());
        run.joined()
    }

    /// Joins chunks that a sealer proved without receipts.
    pub(super) fn joined(mut self) -> Self {
        self.execution.n_max = self.chunks.len() as u32;
        assert_eq!(self.certificates.len() + 1, self.chunks.len());
        self.verify().unwrap();
        self
    }

    pub(super) fn push(&mut self, statement: Statement, proof: Vec<u8>, log: Vec<Item>) {
        if statement.continuation.is_some() {
            assert_role_shape(self.p, &statement, &proof, &log);
        }
        self.receipts
            .push(verify_chunk(self.p, &statement, &proof).unwrap());
        self.chunks.push(ChunkProof { statement, proof });
        self.logs.push(log);
    }

    pub(super) fn certify(&mut self, snapshots: Vec<Snapshot>) {
        let digest = self.p.verifier().snapshot_key_digest();
        self.certificates = certify(snapshots, &self.receipts, self.identity(), digest);
        self.verify().unwrap();
    }

    pub(super) fn identity(&self) -> Identity {
        let parameters = self.p.registered_parameters().unwrap();
        Identity::from_preprocessing(self.p.verifier(), parameters.id())
    }

    pub(super) fn verify(&self) -> Result<(), JoinError> {
        self.verify_with(self.p.verifier())
    }

    pub(super) fn verify_with(
        &self,
        verifier: &VerifierPreprocessing<WhirBits>,
    ) -> Result<(), JoinError> {
        join(verifier, &self.execution, &self.chunks, &self.certificates)
    }

    pub(super) fn header(&self, index: usize) -> Header<'_> {
        let chunk = &self.chunks[index];
        inspect(&chunk.proof, self.p, &chunk.statement).unwrap()
    }

    pub(super) fn log_ram(&self, index: usize) -> u8 {
        self.header(index).log_K_ram()
    }

    /// Statements in their Debug encoding, and proofs and certificates in wire bytes.
    pub(super) fn emitted(&self) -> Vec<Vec<u8>> {
        assert_eq!(self.certificates.len() + 1, self.chunks.len());
        let mut emitted = Vec::new();
        for (index, chunk) in self.chunks.iter().enumerate() {
            assert_eq!(self.header(index).body_offset() % 8, 0);
            emitted.push(format!("{:?}", chunk.statement).into_bytes());
            emitted.push(chunk.proof.clone());
            if index > 0 {
                let block = chunk.statement.continuation.as_ref().unwrap();
                let n = block.snapshot_in().unwrap().n();
                emitted.push(self.certificates[index - 1].to_bytes(n).unwrap());
            }
        }
        emitted
    }
}

/// A chunk needs its join, refuses the Single role, and sends exactly its role's endpoints.
fn assert_role_shape(p: &Preprocessing, statement: &Statement, proof: &[u8], log: &[Item]) {
    for result in [
        verify_single(p, statement, proof),
        replay_bytes::<BinaryJoltTranscript, _>(single(p, statement, proof)).map(drop),
        replay_bytes::<RegrindingTranscript, _>(single(p, statement, proof)).map(drop),
    ] {
        assert!(matches!(
            result,
            Err(BinaryJoltVerifierError::ContinuationRequiresJoin)
        ));
    }
    let unchained = Statement {
        continuation: None,
        ..statement.clone()
    };
    assert!(verify_single(p, &unchained, proof).is_err());

    let rejects = |bytes: &[u8]| assert!(verify_chunk(p, statement, bytes).is_err());
    let one = F128::one().to_raw().to_le_bytes();
    let checked = inspect_checked(proof, p.verifier(), statement).unwrap();
    let sent = snapshots(proof, log);
    assert_eq!(sent.c_in.is_some(), checked.role().has_input());
    assert_eq!(sent.c_out.is_some(), checked.role().has_output());
    for label in ["snapshot.in", "snapshot.out"] {
        let mut malformed = sent.clone();
        let target = if label == "snapshot.in" {
            &mut malformed.c_in
        } else {
            &mut malformed.c_out
        };
        *target = target.is_none().then(|| Box::new([F128::one(); 256]));
        let mut transcript =
            preamble::<_, BinaryJoltTranscript>(&checked, p.registered_parameters().unwrap().id())
                .unwrap();
        assert!(matches!(
            requests(&checked, &malformed, &[], &[], &mut transcript),
            Err(BinaryJoltVerifierError::ProofShape(_))
        ));
        let mut bytes = proof.to_vec();
        if let Some(item) = log.iter().find(|item| item.label == label) {
            drop(bytes.drain(item.range.clone()));
        } else {
            let at = site(
                log,
                if label == "snapshot.in" {
                    "snapshot.out"
                } else {
                    "memory.value"
                },
            );
            drop(bytes.splice(at..at, one.repeat(256)));
        }
        rejects(&bytes);
    }
    let mut bytes = proof.to_vec();
    let has_output = checked.role().has_output();
    let at = ram_final(log, !has_output);
    if has_output {
        drop(bytes.splice(at..at, one));
        let mut extra = proof.to_vec();
        let nonce = log.iter().find(|item| item.kind == "nonce").unwrap();
        let at = nonce.range.start;
        drop(extra.splice(at..at, [0; 8]));
        rejects(&extra);
    } else {
        drop(bytes.drain(at..at + 16));
    }
    rejects(&bytes);
}
