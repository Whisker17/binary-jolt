use super::*;
use binary_jolt_tracer::segment::watch_allocations;

fn point(row: u64) -> ReplayCursor {
    let ports = (row + 1) / 4;
    ReplayCursor {
        checkpoint: Checkpoint {
            row,
            tape_cursor: 11 + (row / 4) * 14 + [0, 1, 2, 14][(row % 4) as usize],
            ..Checkpoint::default()
        },
        output_len: 0,
        panicked: false,
        port_cursor: ports,
        post_cursor: ports * 4,
    }
}

fn emitted(n: usize) -> Checked<(Directory, SegmentData)> {
    sparse(n, 2)
}

fn sparse(n: usize, width: usize) -> Checked<(Directory, SegmentData)> {
    let mut directory = Directory::new(31, width, &point(0))?;
    directory.reserve(n)?;
    let mut data = SegmentData {
        tape_origin: 11,
        ..SegmentData::default()
    };
    for i in 0..n as u64 {
        let entry = point(4 * i);
        let exit = point(4 * i + 4);
        data.checkpoints.clear();
        data.checkpoints.extend([entry.checkpoint, exit.checkpoint]);
        data.ports.push(PortRecord {
            cycle: 4 * i + 2,
            post_start: 4 * i,
            post_count: 4,
        });
        data.tape.extend([i; 14]);
        data.post_words.extend([i; 4]);
        let offset = data.record_counts.len();
        data.record_counts.resize(offset + width, 0);
        data.record_counts[offset] = 1;
        data.record_counts[offset + width - 1] = i % 2;
        let ids = [0, (width - 1) as u8];
        let dirty = &ids[..=(i % 2) as usize];
        let mut census = Census {
            record_start: offset as u64,
            rows: 4,
            ports: 1,
            tape_words: 14,
            highest_word: if i == 0 { 9999 } else { i },
            ..Census::default()
        };
        census.nonzero_delta[4] = if i.is_multiple_of(2) { 1 } else { -1 };
        let segment = Segment {
            entry: 0,
            exit: 1,
            port_start: i,
            port_end: i + 1,
            census,
        };
        let mut effects = Effects {
            touched: 0x10,
            single_words: 2,
            flavours: [0, 0, 1, 0],
            ..Effects::empty()
        };
        effects.minimum[4] = census.nonzero_delta[4].min(0);
        if i == RUN as u64 {
            // Clearing then restoring the same word leaves a zero net change.
            effects.minimum[5] = -1;
            effects.touched |= 0x20;
        }
        let (result, allocations) = watch_allocations(|| {
            directory.push(
                &segment,
                &data,
                &exit,
                &effects,
                4 * (i / 7) * 7,
                Changes {
                    dirty,
                    total: 1 + i % 2,
                },
            )
        });
        assert_eq!(result?, &data.record_counts[offset..]);
        assert_eq!(allocations, 0);
    }
    let (result, allocations) = watch_allocations(|| directory.finish());
    result?;
    assert_eq!(allocations, 0);
    Ok((directory, data))
}

// keep: (c) Ranges spanning resets and the partial last run match exact scalar reductions.
#[test]
fn indexed_ranges_match_scalar_slices() -> Checked<()> {
    let mut deltas = Vec::with_capacity(BUCKETS);
    let census = Census {
        rows: 1024,
        nonzero_delta: std::array::from_fn(|i| i as i64 - 32),
        ..Census::default()
    };
    let effects = Effects {
        minimum: census.nonzero_delta.map(|d| d.min(0) - 1),
        touched: (1_u128 << BUCKETS) - 1,
        ..Effects::empty()
    };
    let dense = Recorded::pack(&census, &effects, 0, &mut deltas)?;
    let clean = Recorded::pack(&Census::default(), &Effects::empty(), 0, &mut deltas)?;
    assert_eq!(deltas.len(), BUCKETS);
    assert_eq!(dense.unpack(&deltas, |d| d.net)?, census.nonzero_delta);
    assert_eq!(dense.unpack(&deltas, |d| d.minimum)?, effects.minimum);
    assert_eq!(clean.unpack(&deltas, |d| d.net)?, [0; BUCKETS]);

    let n = RUN * 8 + 17;
    let (directory, mut data) = emitted(n)?;
    assert_eq!(
        directory
            .levels
            .iter()
            .map(|level| level.nodes.len())
            .collect::<Vec<_>>(),
        [9, 4, 2, 1]
    );
    for range in [
        0..n,
        1..n,
        1..3,
        RUN..RUN + 1,
        0..RUN * 2,
        17..19,
        RUN..RUN,
        17..n - 9,
        RUN..RUN * 7,
        n - 9..n,
    ] {
        let summary = directory.summary(range.clone(), &data)?;
        let c = summary.census;
        let rows = range.len() as u64;
        let odds = (range.end / 2 - range.start / 2) as u64;
        assert_eq!(c.rows, 4 * rows);
        assert_eq!(c.tape_words, 14 * rows);
        assert_eq!(c.ports, rows);
        assert_eq!(summary.effects.flavours, [0, 0, rows, 0]);
        assert_eq!(summary.effects.single_words, 2 * rows);
        assert_eq!(
            summary.effects.minimum[4],
            -i64::from(!range.start.is_multiple_of(2) && rows != 0)
        );
        assert_eq!(c.nonzero_delta[5], 0);
        assert_eq!(summary.effects.minimum[5], -i64::from(range.contains(&RUN)));
        assert_eq!(summary.counts, [rows, odds]);
        assert_eq!(
            c.highest_word,
            range
                .map(|i| if i == 0 { 9999 } else { i as u64 })
                .max()
                .unwrap_or_default()
        );
        assert_eq!(c.nonzero_delta[4], rows as i64 - 2 * odds as i64);
    }
    let (wide, slab) = sparse(RUN * 3 + 1, 256)?;
    let totals = wide.summary(0..wide.len(), &slab)?;
    assert_eq!(totals.counts[0], wide.len() as u64);
    assert_eq!(totals.counts[255], (wide.len() / 2) as u64);
    assert!(totals.counts[1..255].iter().all(|&count| count == 0));
    assert_eq!(directory.counts(3, &data)?, [1, 1]);
    assert_eq!(directory.origin(17)?, 56);
    assert_eq!(directory.fragment(3, &data)?.tape, [3; 14]);
    assert_eq!(directory.fragment(3, &data)?.ports[0].post_start, 12);
    let _ = data.record_counts.pop();
    assert!(directory.counts(n - 1, &data).is_err());
    assert!(directory.summary(0..n + 1, &data).is_err());
    assert!(Directory::new(1, 257, &point(0)).is_err());
    Ok(())
}

// keep: (c) A directory must stay within one reservation with absolute port and record indices.
#[test]
fn bounded_slab_rejects_rebased_offsets() -> Checked<()> {
    let (source, mut data) = emitted(1)?;
    let segment = source.segment(0)?;
    let effects = source.effects(0)?;
    let mut directory = Directory::new(31, 2, &point(0))?;
    let append = |dir: &mut Directory, data: &SegmentData, part| {
        dir.push(
            &part,
            data,
            &point(4),
            &effects,
            0,
            Changes {
                dirty: &[0],
                total: 1,
            },
        )
        .map(|_| ())
    };
    assert!(append(&mut directory, &data, segment).is_err());
    directory.reserve(1)?;
    data.record_counts[1] = 1;
    assert!(directory
        .push(
            &segment,
            &data,
            &point(4),
            &effects,
            0,
            Changes {
                dirty: &[0],
                total: 2
            }
        )
        .is_err());
    data.record_counts[1] = 0;
    for invalid in [&[0, 0][..], &[1], &[2], &[]] {
        assert!(directory
            .push(
                &segment,
                &data,
                &point(4),
                &effects,
                0,
                Changes {
                    dirty: invalid,
                    total: 1
                }
            )
            .is_err());
    }
    let mut wrong = segment;
    wrong.port_start = 1;
    assert!(append(&mut directory, &data, wrong).is_err());
    wrong = segment;
    wrong.census.record_start = 2;
    assert!(append(&mut directory, &data, wrong).is_err());
    append(&mut directory, &data, segment)?;
    assert!(matches!(
        append(&mut directory, &data, segment),
        Err(ChunkingError::HostMemory)
    ));
    assert_eq!(directory.len(), 1);
    Ok(())
}

// keep: (c) Even two interior endpoints in one segment consume each source byte once.
#[test]
fn splice_receipts_keep_original_absolute_offsets() -> Checked<()> {
    let (mut directory, data) = emitted(4)?;
    for (a, b, left, right, n) in [
        (0, 16, false, false, 5),
        (1, 15, true, true, 5),
        (4, 7, false, true, 2),
        (5, 8, true, false, 2),
        (5, 7, true, true, 2),
    ] {
        directory.forget();
        directory.remember(&point(a))?;
        directory.remember(&point(b))?;
        let r = directory.receipt(31, &point(a), &point(b), &data)?;
        assert_eq!(r.checkpoint_count(), n);
        assert_eq!(r.splices[0].map(|s| s.device_index), left.then_some(0));
        assert_eq!(r.splices[1].map(|s| s.device_index), right.then_some(n - 1));
        let at = |row: u64| ((row / 4) * 2 + (row % 4).min(2) + (row + 1) / 4 * 12) as usize * 8;
        assert_eq!(r.tape, at(a)..at(b));
        assert_eq!(r.checkpoints.len() + r.relocated_bytes(), 320 * n);
        let header = vec![0; 64 + r.relocated_bytes()];
        let external = r.windows(&directory, &data, &header, &[], 4096, |_, _| {
            Provenance::External
        })?;
        assert!(external.len() <= 5);
        assert!(external
            .iter()
            .all(|w| w.pages.start.is_multiple_of(4096) && w.pages.end.is_multiple_of(4096)));
        let resident = r.windows(&directory, &data, &header[..64], &[], 4096, |_, _| {
            Provenance::Resident
        })?;
        assert_eq!(resident.len(), 1);
        assert_eq!(resident[0].bytes, 0..64);
        let hybrid = r.windows(
            &directory,
            &data,
            &header[..64],
            &[],
            4096,
            |stream, bytes| match stream {
                Stream::Tape => Provenance::Missing(bytes.start..bytes.start + 8),
                _ => Provenance::Resident,
            },
        )?;
        assert_eq!(hybrid.len(), 2);
        assert_eq!(hybrid[1].bytes.len(), 8);
    }
    let first = directory.receipt(31, &point(0), &point(8), &data)?;
    let last = directory.receipt(31, &point(8), &point(16), &data)?;
    let external = |_, _| Provenance::External;
    let spans = first.windows(&directory, &data, &[0; 64], &[1; 9], 4096, external)?;
    assert_eq!(spans.len(), 6);
    assert_eq!(spans[5].stream, Stream::Genesis);
    assert_eq!(spans[5].bytes, 0..9);
    assert!(last
        .windows(&directory, &data, &[0; 64], &[1; 9], 4096, external)
        .is_err());
    assert!(last
        .windows(&directory, &data, &[0; 64], &[], 4096, |_, span| {
            Provenance::Missing(span.start..span.end + 1)
        })
        .is_err());
    directory.remember(&point(9))?;
    let mut stale = point(4);
    stale.checkpoint.registers[31] += 1;
    assert!(directory.receipt(31, &stale, &point(9), &data).is_err());
    assert!(directory.receipt(32, &point(0), &point(16), &data).is_err());
    let mut unconsumed = point(7);
    unconsumed.port_cursor -= 1;
    assert!(directory
        .receipt(31, &point(5), &unconsumed, &data)
        .is_err());
    Ok(())
}

// keep: (c) Adjacent declarations cannot agree on a forged interior replay checkpoint.
#[test]
fn interior_seams_belong_to_one_trial() -> Checked<()> {
    let (mut directory, data) = emitted(3)?;
    let seam = point(5);
    let check = |d: &Directory, cursor: &ReplayCursor, valid| {
        assert_eq!(d.receipt(31, &point(4), cursor, &data).is_ok(), valid);
        assert_eq!(d.receipt(31, cursor, &point(8), &data).is_ok(), valid);
    };
    check(&directory, &seam, false);
    directory.remember(&seam)?;
    directory.remember(&seam)?;
    check(&directory, &seam, true);
    assert!(directory.receipt(30, &point(4), &seam, &data).is_err());
    let mut changed = [seam; 7];
    changed[0].checkpoint.registers[17] += 1;
    changed[1].checkpoint.word_zero += 1;
    changed[2].checkpoint.pc += 4;
    changed[3].checkpoint.tape_cursor += 1;
    changed[4].port_cursor += 1;
    changed[5].post_cursor += 1;
    changed[6].checkpoint.row += 1;
    for altered in &changed {
        check(&directory, altered, false);
    }
    assert!(directory.remember(&changed[0]).is_err());
    check(&directory, &seam, true);
    directory.forget();
    check(&directory, &seam, false);
    Ok(())
}
