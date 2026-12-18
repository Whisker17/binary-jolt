//! A chunk shorter than its table must fill with PAD rows from its own endpoint.
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;

use super::*;

/// Chunk 1 of a five-chunk execution, which fills its table, and shortened variants of it.
struct Middle<'a> {
    fixture: &'a Fixture,
    chunk: ChunkWitness,
    facts: &'a [CycleFacts],
    pad: CycleFacts,
}

impl<'a> Middle<'a> {
    fn new(fixture: &'a Fixture) -> Self {
        let cycles = fixture.log_t.cycles();
        let bytecode = fixture.preprocessing.bytecode();
        let mut chunks = fixture.cut().chunks;
        let chunk = chunks.swap_remove(1);
        for chunk in [&chunks[0], &chunk] {
            let block = chunk.statement.continuation.as_ref().unwrap();
            assert_eq!(block.t_c(), Some(cycles as u64));
        }
        Self {
            fixture,
            chunk,
            facts: &fixture.facts[cycles..2 * cycles],
            pad: CycleFacts {
                bytecode_index: bytecode.pad_index().unwrap() as u32,
                next_pc: bytecode.pad_pc().unwrap(),
                ..CycleFacts::default()
            },
        }
    }

    /// The witness of `rows`, and the chunk statement claiming `live` rows and its endpoints.
    fn claim(&self, rows: &[CycleFacts], live: usize) -> (Statement, BinaryJoltWitness) {
        let honest = &self.chunk.witness;
        let witness = BinaryJoltWitness::from_facts_with_registers(
            honest.layout().clone(),
            self.fixture.preprocessing.shared_bytecode().clone(),
            rows,
            honest.initial_ram().to_vec(),
            honest.initial_registers().to_vec(),
        )
        .unwrap();
        let mut statement = self.chunk.statement.clone();
        *t_c(&mut statement) = live as u64;
        *r_out(&mut statement) = witness.final_registers().to_vec();
        *snapshot_out(&mut statement) = Snapshot::commit(witness.final_ram()).unwrap().identity();
        (statement, witness)
    }

    /// The input check that an edited statement and final PC fail.
    fn refused(&self, final_pc: u64, edit: impl FnOnce(&mut Statement)) -> BinaryJoltVerifierError {
        let mut statement = self.chunk.statement.clone();
        edit(&mut statement);
        let p = self.fixture.preprocessing.verifier();
        let log_ram = self.chunk.witness.layout().log_K_ram() as u8;
        CheckedInputs::of_statement(p, &statement, self.fixture.log_t, log_ram, final_pc)
            .err()
            .unwrap()
    }
}

/// Batch `memory.bytecode` rejects a row count one or two short of the genuine rows.
pub(super) fn reject_short_chunks(fixture: &Fixture, proof: &[u8]) {
    let p = &fixture.preprocessing;
    let middle = Middle::new(fixture);
    let cycles = fixture.log_t.cycles();
    let odd = middle.facts[cycles - 1].next_pc | 1;
    assert!(matches!(
        middle.refused(odd, |s| *pc_out(s) = odd),
        BinaryJoltVerifierError::ContinuationStatement { check: 4 }
    ));
    let mut shifted = middle.chunk.statement.clone();
    *t_c(&mut shifted) -= 1;
    assert!(verify_chunk(p, &shifted, proof).is_err());

    let reject = |statement: &Statement, witness: &BinaryJoltWitness| {
        let forged = forge(p, statement, witness, ForgedBackend::memory_bytecode());
        let _ = inspect_checked(&forged, p.verifier(), statement).unwrap();
        verify_chunk(p, statement, &forged).err().unwrap()
    };
    let error = reject(&middle.chunk.statement, &middle.chunk.witness);
    assert_honest_prefix_passes_batch(&error, "memory.bytecode", "honest middle cut");
    for (genuine, live) in [(cycles - 1, cycles - 2), (cycles - 2, cycles - 2)] {
        let mut rows = middle.facts[..genuine].to_vec();
        rows.resize(cycles, middle.pad);
        let (statement, witness) = middle.claim(&rows, live);
        let case = format!("{genuine} genuine rows, {live} claimed");
        assert_semantic_batch_rejection(&reject(&statement, &witness), "memory.bytecode", &case);
    }
}

// keep: (e) reject odd continuation endpoints and enforce the PAD fill
#[test]
fn staged_chunks_reject_odd_endpoints_and_non_pad_fill() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xgf128);
    let fixture = Fixture::new(configuration, ProgramMode::Public, 10, 5);
    let p = &fixture.preprocessing;
    let middle = Middle::new(&fixture);
    let cycles = fixture.log_t.cycles();
    let odd = middle.facts[cycles - 1].next_pc | 1;
    let pad = middle.pad.next_pc;
    for (check, final_pc, edit) in [
        (
            4,
            odd,
            &(|s: &mut Statement| *pc_out(s) = odd) as &dyn Fn(&mut Statement),
        ),
        (4, pad, &|s| *pc_in(s) = odd),
        (2, pad, &|s| *t_c(s) = 0),
    ] {
        assert!(matches!(
            middle.refused(final_pc, edit),
            BinaryJoltVerifierError::ContinuationStatement { check: actual } if actual == check
        ));
    }
    // The non-PAD fill row advertises a PAD successor to reach the bytecode sumcheck.
    let mut rows = middle.facts.to_vec();
    rows[cycles - 1] = CycleFacts {
        next_pc: pad,
        ..*fixture.facts.last().unwrap()
    };
    let (_, witness) = middle.claim(&rows, cycles);
    let mut partial = middle.chunk.statement.clone();
    *t_c(&mut partial) -= 1;
    let error = prove(p, &partial, &witness, backend()).err().unwrap();
    assert!(
        matches!(
            &error,
            BinaryJoltProverError::Batch {
                batch: "spartan.outer",
                ..
            }
        ),
        "{error:?}"
    );
    // Genuine rows through `cycles - 2` pass batches 1 to 6, and the honest prover stops at the
    // non-PAD row inside the authenticated fill.
    rows[cycles - 1] = middle.pad;
    let (statement, witness) = middle.claim(&rows, cycles - 2);
    let error = prove(p, &statement, &witness, backend()).err().unwrap();
    assert!(
        matches!(
            &error,
            BinaryJoltProverError::Batch { batch: "memory.bytecode", source }
                if matches!(
                    source.as_ref(),
                    BinaryJoltProverError::Prover(ProverError::Sumcheck(
                        SumcheckError::RoundCheckFailed { round: 0, .. }
                    ))
                )
        ),
        "{error:?}"
    );
    let honest = &middle.chunk;
    let proof = prove(p, &honest.statement, &honest.witness, backend()).unwrap();
    let _ = verify_chunk(p, &honest.statement, &proof).unwrap();
    assert!(matches!(
        verify_chunk(p, &partial, &proof),
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 })
    ));
}
