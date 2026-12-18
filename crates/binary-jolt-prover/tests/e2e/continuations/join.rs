//! The edits that a join of at least four chunks must refuse, for every configuration.
use binary_jolt_verifier::snapshot::SnapshotError;

use super::*;

/// Applies one edit to the chunks of a valid run and checks the typed join error.
macro_rules! rejects {
    ($run:ident, $case:expr, $edit:expr, $($expected:tt)+) => {{
        let error = $run.rejected($edit);
        assert!(matches!(&error, $($expected)+), "{}: {error:?}", $case);
    }};
}

fn flip_root(snapshot: &mut SnapshotIdentity) {
    let mut root = snapshot.root();
    root[0] ^= 1;
    *snapshot = SnapshotIdentity::new(snapshot.n(), root, snapshot.samples()).unwrap();
}

fn resize(snapshot: &mut SnapshotIdentity, n: u8) {
    *snapshot = SnapshotIdentity::new(n, snapshot.root(), snapshot.samples()).unwrap();
}

/// Copies `chunk` with another role at index `c`.
pub(super) fn retype(chunk: &ChunkProof, role: Role, c: u32) -> Option<Continuation> {
    let block = chunk.statement.continuation.as_ref().unwrap();
    let pc_in = block.pc_in();
    let r_in = block
        .r_in()
        .map_or_else(|| vec![0; block.r_out().unwrap().len()], <[u64]>::to_vec);
    let snapshot_in = *block.snapshot_in().or(block.snapshot_out()).unwrap();
    Some(match role {
        Role::Middle => Continuation::Middle {
            pc_in,
            c,
            t_c: block.t_c().unwrap(),
            pc_out: block.pc_out().unwrap(),
            r_in,
            r_out: block.r_out().unwrap().to_vec(),
            snapshot_in,
            snapshot_out: *block.snapshot_out().unwrap(),
        },
        Role::Last => Continuation::Last {
            pc_in,
            c,
            r_in,
            snapshot_in,
        },
        Role::Single | Role::First => unreachable!("only successor roles carry an index"),
    })
}

impl Run<'_> {
    /// The join error after `edit`, which is then undone.
    pub(super) fn rejected(&mut self, edit: impl FnOnce(&mut Vec<ChunkProof>)) -> JoinError {
        let saved = self
            .chunks
            .iter()
            .map(|chunk| ChunkProof {
                statement: chunk.statement.clone(),
                proof: chunk.proof.clone(),
            })
            .collect();
        edit(&mut self.chunks);
        let error = self.verify().unwrap_err();
        self.chunks = saved;
        error
    }

    /// The chunk verifier's error for an edited copy of the genesis chunk's statement.
    fn genesis_rejected(&self, edit: impl FnOnce(&mut Statement)) -> BinaryJoltVerifierError {
        let chunk = &self.chunks[0];
        let mut statement = chunk.statement.clone();
        edit(&mut statement);
        verify_chunk(self.p, &statement, &chunk.proof)
            .err()
            .unwrap()
    }

    pub(super) fn reject_edits(&mut self) {
        self.reject_seams();
        self.reject_order();
        self.reject_streams();
        for index in 0..self.certificates.len() {
            self.reject_certificate_edits(index);
        }
        self.reject_shapes();
        self.verify().unwrap();
    }

    fn reject_seams(&mut self) {
        let run = self;
        let configuration = run.p.bytecode().configuration();
        // Arithmetic headers validate each endpoint before the join compares adjacent chunks.
        let m = configuration.m();
        for lane in [0, 1, 32, 33, 34, 36, 63]
            .into_iter()
            .filter(|&lane| lane < configuration.register_count())
        {
            let edit = |c: &mut Vec<ChunkProof>| r_in(&mut c[1].statement)[lane] ^= 1;
            if m && !(1..32).contains(&lane) {
                rejects!(run, format!("register {lane}"), edit, JoinError::Chunk { chunk: 1, source }
                    if matches!(source.as_ref(), BinaryJoltVerifierError::ContinuationStatement { check: 5 }));
            } else {
                rejects!(
                    run,
                    format!("register {lane}"),
                    edit,
                    JoinError::Seam { cut: 1 }
                );
            }
        }
        rejects!(
            run,
            "entry PC",
            |c| *pc_in(&mut c[1].statement) += 4,
            JoinError::Seam { cut: 1 }
        );
        rejects!(
            run,
            "snapshot root",
            |c| flip_root(snapshot_out(&mut c[0].statement)),
            JoinError::Seam { cut: 1 }
        );

        let oversized = |source: &BinaryJoltVerifierError| {
            matches!(source, BinaryJoltVerifierError::ContinuationSnapshotSize)
        };
        let [left, right] = [run.log_ram(0), run.log_ram(1)];
        let resized = snapshot_out(&mut run.chunks[0].statement).n() + 1;
        let edit = |c: &mut Vec<ChunkProof>| resize(snapshot_out(&mut c[0].statement), resized);
        if m && resized > left {
            rejects!(run, "resized snapshot", edit, JoinError::Chunk { chunk: 0, source } if oversized(source));
        } else {
            rejects!(run, "resized snapshot", edit, JoinError::Seam { cut: 1 });
        }
        let edit = |c: &mut Vec<ChunkProof>| {
            let n = left.min(right) + 1;
            resize(snapshot_out(&mut c[0].statement), n);
            resize(snapshot_in(&mut c[1].statement), n);
        };
        if m {
            let first = usize::from(left > right);
            rejects!(run, "oversized snapshot", edit, JoinError::Chunk { chunk, source }
                if *chunk == first && oversized(source));
        } else {
            rejects!(
                run,
                "oversized snapshot",
                edit,
                JoinError::SnapshotSize { cut: 1 }
            );
        }

        // A matching edit on both sides of a seam reaches the chunk verifier.
        rejects!(
            run,
            "both registers",
            |c| {
                r_out(&mut c[0].statement)[1] ^= 1;
                r_in(&mut c[1].statement)[1] ^= 1;
            },
            JoinError::Chunk { .. }
        );
        rejects!(
            run,
            "both roots",
            |c| {
                flip_root(snapshot_out(&mut c[0].statement));
                flip_root(snapshot_in(&mut c[1].statement));
            },
            JoinError::Chunk { .. }
        );
        rejects!(
            run,
            "both PCs",
            |c| {
                *pc_out(&mut c[0].statement) = RAM_START_ADDRESS;
                *pc_in(&mut c[1].statement) = RAM_START_ADDRESS;
            },
            JoinError::Chunk { .. }
        );
        for edit in [
            (|s| r_out(s)[1] ^= 1) as fn(&mut Statement),
            |s| flip_root(snapshot_out(s)),
            |s| *pc_out(s) = *pc_in(s),
        ] {
            let _ = run.genesis_rejected(edit);
        }
        if let Some(pad) = run.p.bytecode().pad_pc() {
            let mut statement = run.chunks[0].statement.clone();
            *pc_out(&mut statement) = pad;
            assert!(matches!(
                inspect_checked(&run.chunks[0].proof, run.p.verifier(), &statement),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
            ));
        }
    }

    fn reject_order(&mut self) {
        let run = self;
        let m = run.p.bytecode().configuration().m();
        let last = run.chunks.len() - 1;
        let edit = |c: &mut Vec<ChunkProof>| *pc_in(&mut c[0].statement) += 4;
        if m {
            rejects!(run, "genesis PC", edit, JoinError::Chunk { chunk: 0, source }
                if matches!(source.as_ref(), BinaryJoltVerifierError::ContinuationStatement { check: 4 }));
        } else {
            rejects!(run, "genesis PC", edit, JoinError::Genesis);
        }
        let edit = |c: &mut Vec<ChunkProof>| {
            c[0].statement.continuation = retype(&c[0], Role::Middle, 0);
            r_in(&mut c[0].statement)[1] = 1;
        };
        if m {
            rejects!(run, "Middle at zero", edit, JoinError::Chunk { chunk: 0, source }
                if matches!(source.as_ref(), BinaryJoltVerifierError::ContinuationShape));
        } else {
            rejects!(run, "Middle at zero", edit, JoinError::Index { chunk: 0 });
        }
        rejects!(
            run,
            "index",
            |x| *c(&mut x[1].statement) = 2,
            JoinError::Index { chunk: 1 }
        );
        rejects!(
            run,
            "reordered chunks",
            |c| c.swap(1, 2),
            JoinError::Index { chunk: 1 }
        );
        rejects!(
            run,
            "Last before the end",
            |c| c[1].statement.continuation = retype(&c[1], Role::Last, 1),
            JoinError::Index { chunk: 1 }
        );
        let edit = |c: &mut Vec<ChunkProof>| {
            c[last].statement.continuation = retype(&c[last - 1], Role::Middle, last as u32);
        };
        if m {
            rejects!(run, "Middle at the end", edit, JoinError::Chunk { chunk, source }
                if *chunk == last
                    && matches!(source.as_ref(), BinaryJoltVerifierError::ContinuationStatement { check: 6 }));
        } else {
            rejects!(run, "Middle at the end", edit, JoinError::Index { chunk } if *chunk == last);
        }
        rejects!(
            run,
            "shared device",
            |c| c[1].statement.device.inputs.push(1),
            JoinError::SharedStatement { chunk: 1 }
        );
        let edit = |c: &mut Vec<ChunkProof>| c[1].proof[REGISTERED_PREFIX_BYTES] += 1;
        if m {
            rejects!(run, "trace exponent", edit, JoinError::Chunk { chunk: 1, source }
                if matches!(source.as_ref(), BinaryJoltVerifierError::ContinuationStatement { check: 2 }));
        } else {
            rejects!(
                run,
                "trace exponent",
                edit,
                JoinError::SharedStatement { chunk: 1 }
            );
        }
    }

    fn reject_streams(&mut self) {
        let run = self;
        let last = run.chunks.len() - 1;
        let one = F128::one().to_raw().to_le_bytes();
        for index in [1, last] {
            let at = site(&run.logs[index], "snapshot.in");
            rejects!(run, "snapshot columns", |c| c[index].proof[at] ^= 1,
                JoinError::Chunk { chunk, source } if *chunk == index
                    && matches!(source.as_ref(), BinaryJoltVerifierError::Batch { batch: "memory.value", .. }));
        }
        let at = ram_final(&run.logs[0], false);
        rejects!(
            run,
            "extra final RAM value",
            |c| drop(c[0].proof.splice(at..at, one)),
            JoinError::Chunk { chunk: 0, .. }
        );
        let at = ram_final(&run.logs[last], true);
        rejects!(run, "missing final RAM value", |c| drop(c[last].proof.drain(at..at + 16)),
            JoinError::Chunk { chunk, .. } if *chunk == last);
        let chunk = &run.chunks[0];
        let mut proof = chunk.proof.clone();
        proof[site(&run.logs[0], "snapshot.out")] ^= 1;
        assert!(matches!(
            verify_chunk(run.p, &chunk.statement, &proof),
            Err(BinaryJoltVerifierError::Batch {
                batch: "memory.value",
                ..
            })
        ));
    }

    fn reject_certificate_edits(&self, index: usize) {
        let certificate = &self.certificates[index];
        let context = SnapshotContext {
            identity: self.identity(),
            key_digest: self.p.verifier().snapshot_key_digest(),
            cut: index as u32 + 1,
        };
        let [left, right] = [index, index + 1].map(|i| &self.receipts[i]);
        let output = left.request_out().unwrap();
        let input = right.request_in().unwrap();
        let seals = [left.seal().unwrap(), right.seal().unwrap()];
        verify_certificate(&context, output, input, &seals, certificate).unwrap();
        for side in [0, 1] {
            let mut wrong = seals;
            wrong[side][0] ^= 1;
            assert!(matches!(
                verify_certificate(&context, output, input, &wrong, certificate),
                Err(SnapshotError::Whir(_))
            ));
        }
        if index != 0 {
            return;
        }
        let wrong_cut = SnapshotContext { cut: 2, ..context };
        let mut wrong_output = output.clone();
        wrong_output.chunk = input.chunk;
        let mut wrong_input = input.clone();
        wrong_input.chunk = output.chunk;
        for (context, output, input) in [
            (&wrong_cut, output, input),
            (&context, input, output),
            (&context, &wrong_output, input),
            (&context, output, &wrong_input),
        ] {
            assert!(matches!(
                verify_certificate(context, output, input, &seals, certificate),
                Err(SnapshotError::Request)
            ));
        }
        let mut short = input.clone();
        let _ = short.row_point.pop();
        assert!(matches!(
            verify_certificate(&context, output, &short, &seals, certificate),
            Err(SnapshotError::RowPoint { .. })
        ));
        let mut columns = output.clone();
        columns.columns[0] += F128::one();
        let mut point = input.clone();
        point.row_point[0] += F128::one();
        let [mut output_root, mut input_root] = [output.clone(), input.clone()];
        flip_root(&mut output_root.snapshot);
        flip_root(&mut input_root.snapshot);
        let mut prefixed = certificate.clone();
        prefixed
            .opening
            .insert(0, ParameterSet::trace(2).unwrap().id());
        assert!(matches!(
            SnapshotCertificate::from_bytes(output.snapshot.n(), &prefixed.opening),
            Err(SnapshotError::Encoding)
        ));
        for (output, input, certificate) in [
            (&columns, input, certificate),
            (output, &point, certificate),
            (&output_root, &input_root, certificate),
            (output, input, &self.certificates[1]),
            (output, input, &prefixed),
        ] {
            assert!(verify_certificate(&context, output, input, &seals, certificate).is_err());
        }
    }

    fn reject_shapes(&mut self) {
        let p = self.p.verifier();
        let count = self.chunks.len();
        for (chunks, certificates) in [(count - 1, count - 1), (count, count - 2)] {
            assert!(matches!(
                join(
                    p,
                    &self.execution,
                    &self.chunks[..chunks],
                    &self.certificates[..certificates]
                ),
                Err(JoinError::Shape)
            ));
        }
        self.certificates.swap(0, 1);
        assert!(self.verify().is_err());
        self.certificates.swap(0, 1);

        // Keep the full descriptor horizon so the verifier policy decides the boundary.
        let policy = DescriptorPolicy {
            continuation: ContinuationPolicy::Experimental { chunk_cap: 8 },
            ..*p.admission().policy()
        };
        let row = p.admission().selected_row();
        let admission = Admission::admit(policy, &row.encode()).unwrap();
        let capped = match p.program() {
            Program::Public(program) => {
                VerifierPreprocessing::public(Arc::clone(program), (), &admission)
                    .with_descriptor(row.digest())
                    .unwrap()
            }
            Program::Committed(key) => {
                VerifierPreprocessing::committed(Arc::clone(key), (), &admission)
            }
        };
        self.execution.n_max = 8;
        self.verify_with(&capped).unwrap();
        self.execution.n_max = 9;
        assert!(matches!(
            self.verify_with(&capped),
            Err(JoinError::UncertifiedProfile)
        ));
        self.execution.n_max = count as u32 - 1;
        assert!(matches!(self.verify(), Err(JoinError::Shape)));
        self.execution.n_max = count as u32;
    }
}
