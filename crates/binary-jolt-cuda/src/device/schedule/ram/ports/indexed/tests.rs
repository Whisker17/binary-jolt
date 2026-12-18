use super::super::append_rules;
#[cfg(feature = "cuda")]
use super::super::Build;
use super::source::REPLAY_COMPLETE;
use super::*;
use crate::device::Device;
use binary_jolt_isa::KeccakCall;
use binary_jolt_verifier::stages::reduce::ports::FamilyLowering;
use std::error::Error;
#[cfg(feature = "cuda")]
use std::{ffi::c_void, ptr};

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn binary_jolt_z_pack(
        build: &Build,
        history: &Pack,
        bit: *const c_void,
        stream: Handle,
    ) -> Status;
    fn binary_jolt_z_weights(
        build: &Build,
        history: &Pack,
        prefix: *const c_void,
        fields: u64,
        reads: Handle,
        point: Handle,
        groups: Handle,
        stream: Handle,
    ) -> Status;
}

// keep: (e) a full tile and aliased Keccak lanes must pack by cycle after a rejected generation
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
fn native_indexed_history_packs_keccak_by_cycle() -> Result<(), Box<dyn Error>> {
    const T: usize = 512;
    const WORDS: usize = 9;
    const PACKED_WORDS: usize = WORDS.next_multiple_of(2);
    const LIVE: usize = 129;
    const N: usize = 2 * LIVE;
    let calls = [KeccakCall::Sha3_256_64, KeccakCall::KeccakFXor];
    let mut recipes = Vec::new();
    for (slot, call) in calls.into_iter().enumerate() {
        let lowering = FamilyLowering::new(&[PortCall::Keccak(call)]).ok_or_else(invalid)?;
        append_rules(&mut recipes, &lowering, slot, 8)?;
    }
    assert_eq!(recipes.len(), 2);
    let mut headers = [Vec::new(), Vec::new()];
    let mut payloads = [Vec::new(), Vec::new()];
    let mut locals = [0u8; N];
    let mut rows = Vec::new();
    let mut keys = Vec::new();
    let mut lanes = Vec::new();
    let mut outputs = Vec::new();
    let mut lifted = Vec::new();
    let mut image = [0u64; 64];
    image[7] = 99;
    let incoming = image;
    for (i, cycle) in (0u32..256).chain([257, 511]).enumerate() {
        let slot = i % 2;
        let rank = i / 2;
        let bases = [[3, 21, 7], [7, 9, 0]][slot];
        let call = calls[slot];
        headers[slot].push(cycle | ((call as u32) << 26));
        headers[slot].extend(bases);
        locals[slot * LIVE + rank] = (i % 256) as u8;
        let words = (lanes.len() / 2) as u32;
        rows.extend([cycle, words, outputs.len() as u32, slot as u32]);
        keys.push(rank as u64 | ((slot as u64) << 32) | ((slot as u64) << 48));
        let raw = &mut payloads[slot];
        let mut writes = Vec::new();
        for (base, port) in bases.into_iter().zip(PortCall::Keccak(call).ports()) {
            for j in 0..port.words {
                let target = base + j as u32;
                if port.access.writes() {
                    outputs.push((lanes.len() / 2) as u32);
                    writes.push(target as usize);
                }
                lanes.extend([i as u32, target]);
                raw.push(image[target as usize]);
            }
        }
        for (j, target) in writes.into_iter().enumerate() {
            let change = (u64::from(cycle) * 131 + j as u64).rotate_left(58);
            lifted.push(F128::from_raw(u128::from(change >> 63)));
            image[target] ^= change;
            raw.push(change);
        }
    }
    let words = lanes.len() / 2;
    let writes = outputs.len();
    rows.extend([T as u32, words as u32, writes as u32, 0]);
    let mut shape = Shape::new(9, 1, Vec::new());
    let [prefix_id, bad_prefix_id, point_id, reads_id, ok_id, bad_id] =
        [335, 335, 16, words, 5 * N + 1, 5 * N + 1].map(|n| shape.table::<F128>(n, 0..=0));
    let failed_id = shape.table::<u32>(2, 0..=0)?;
    // The same declaration must cover reservation and stream ordering for
    // both raw launches, including the inputs the failure paths overwrite.
    macro_rules! history_tables {
        ($ctx:ident, $all:ident; $($ty:ty { $($name:ident: $size:expr),+ $(,)? })+) => {
            $($(let $name = {
                let len = $size;
                (shape.table::<$ty>(len, 0..=0)?, len)
            };)+)+
            let $ctx = Device::new(0, &shape)?.begin()?;
            $($(let $name = $ctx.reserve($name.0, $name.1)?;)+)+
            let leases = [$($($name.ordered_fields(),)+)+];
            let $all = leases.iter();
        };
    }
    assert_eq!(headers.each_ref().map(Vec::len), [4 * LIVE; 2]);
    assert_eq!(payloads.each_ref().map(Vec::len), [16 * LIVE, 67 * LIVE]);
    history_tables!(ctx, all;
        u32 {
            short: headers[0].len(), sponge: headers[1].len(), fault: MAX_RULES + 1,
            bases: 3, summaries: 2, cycles: rows.len(), occurrences: lanes.len(), writers: writes,
        }
        u64 {
            s: payloads[0].len(), p: payloads[1].len(), input: PACKED_WORDS, initial: 64,
            out: 64, trace: T, inc: T, zeros: T, presence: 8, records: N, seen: 2 * N + 2, done: 4,
        }
        u8 { local: N }
        F128 { bit: 6, expected_bit: 6, lift: 64, deltas: writes, blocks: 2, rules: 4 }
    );
    ctx.write_host(&input, &incoming[..PACKED_WORDS])?;
    for column in [&zeros, &trace, &inc] {
        ctx.write_host(column, &[0; T])?;
    }
    ctx.write_host_at(&trace, 300, &[(1 << 63) | 63])?;
    ctx.write_host_at(&inc, 300, &[17])?;
    image[63] = 17;
    ctx.write_host(&bit, &[F128::from_raw(1); 6])?;
    ctx.write_host(&expected_bit, &[F128::from_raw(1); 6])?;
    let mut streams = Streams {
        count: 2,
        groups: N as u32,
        fault: address(&fault),
        ..Streams::default()
    };
    for (slot, (kind, h, data, stride)) in [
        (Kind::Short, &short, &s, 16),
        (Kind::Sponge, &sponge, &p, 67),
    ]
    .into_iter()
    .enumerate()
    {
        streams.families[slot] = Stream {
            kind: kind as u32,
            headers: address(h),
            old: address(data),
            stride,
            delta_width: if slot == 0 { 4 } else { 25 },
            start: (slot * LIVE) as u32,
            live: LIVE as u32,
            first_rule: slot as u32,
            rule_count: 1,
            ..Stream::default()
        };
    }
    let mut expected = [0; MAX_RULES];
    expected[..2].fill(LIVE as u32);
    let mut prepare = Prepare {
        streams,
        incoming: address(&input),
        trace: address(&trace),
        inc: address(&inc),
        rd_pre: address(&zeros),
        old: address(&zeros),
        initial: address(&initial),
        final_words: address(&out),
        presence: address(&presence),
        masks: [0; 2],
        bases: address(&bases),
        local: address(&local),
        summaries: address(&summaries),
        cycles: T as u32,
        entries: 64,
        words: WORDS as u32,
        tiles: 2,
        rules: address(&rules),
        expected,
        completion: address(&done),
        generation: 0,
        invocation: 19,
    };
    #[cfg(feature = "cuda")]
    let pack = Build {
        events: ptr::null(),
        raw_deltas: ptr::null(),
        trace: trace.device(),
        inc: inc.device(),
        rd_pre: zeros.device(),
        lift: lift.device(),
        rules: rules.device(),
        cycles: cycles.device_mut(),
        occurrences: occurrences.device_mut(),
        writers: writers.device_mut(),
        records: records.device_mut(),
        deltas: deltas.device_mut(),
        blocks: blocks.device_mut(),
        count: N as u32,
        words: words as u32,
        writes: writes as u32,
        rules_count: 2,
        log_t: 9,
        address_bits: 6,
        raw_count: 0,
        writer_groups: N as u32,
        seen: seen.device_mut(),
    };
    let history = Pack {
        streams,
        local: address(&local),
        bases: address(&bases),
        bit: address(&bit),
    };
    // keep: (b) Each failed scatter must clear the previous contents before publication.
    for (generation, completion, padding) in [
        (0, [0; 4], 0),
        (1, [1, 0, REPLAY_COMPLETE, 19], 0),
        (2, [1, 0, REPLAY_COMPLETE, 19], 0),
        (3, [3, 1, REPLAY_COMPLETE, 19], 0),
        (4, [4, 0, REPLAY_COMPLETE, 18], 0),
        // keep: (b) The high half of the final packed word must be initialized and zero.
        (4, [4, 0, REPLAY_COMPLETE, 19], 1),
        // keep: (e) The resident bit draw must agree with the indexed point.
        (5, [5, 0, REPLAY_COMPLETE, 19], 0),
        (4, [4, 0, REPLAY_COMPLETE, 19], 0),
    ] {
        ctx.write_host(&short, &headers[0])?;
        ctx.write_host(&sponge, &headers[1])?;
        ctx.write_host(&s, &payloads[0])?;
        ctx.write_host(&p, &payloads[1])?;
        ctx.write_host(&done, &completion)?;
        ctx.write_host_at(&input, WORDS, &[padding])?;
        ctx.write_host_at(
            &expected_bit,
            0,
            &[F128::from_raw(u128::from(generation != 5))],
        )?;
        prepare.generation = generation;
        if generation == 1 {
            // A valid scatter can still collide across families.
            ctx.write_host_at(&sponge, 0, &[headers[1][0] - 1])?;
        }
        ctx.launch("bjg_ram_history", all.clone(), |stream| {
            // SAFETY: both family payloads cover every rank and all regions are live.
            unsafe { bjg_ram_history(&raw const prepare, recipes.as_ptr(), 2, stream) }
        })?;
        ctx.launch("binary_jolt_z_pack", all.clone(), |stream| {
            #[cfg(feature = "cuda")]
            // SAFETY: all family ranks, bit points and output buffers are included in all.
            unsafe {
                binary_jolt_z_pack(&pack, &history, expected_bit.device(), stream)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = stream;
                ERROR_NO_DEVICE
            }
        })?;
        if completion != [generation, 0, REPLAY_COMPLETE, prepare.invocation] {
            for table in [&short, &sponge] {
                assert!(table.to_host()?.iter().all(|&v| v == 0));
            }
            for table in [&s, &p] {
                assert!(table.to_host()?.iter().all(|&v| v == 0));
            }
        } else {
            assert_eq!(p.to_host()?, payloads[1]);
        }
        if generation != 4 || completion[3] != prepare.invocation || padding != 0 {
            assert_ne!(fault.to_host()?[0], 0, "generation {generation}");
            assert!(cycles.to_host()?.iter().all(|&v| v == 0));
        }
    }
    assert_eq!(initial.to_host()?, incoming);
    assert_eq!(fault.to_host()?[0], 0);
    assert_eq!(bases.to_host()?, [0, 256, N as u32]);
    assert_eq!(local.to_host()?, locals);
    assert_eq!(cycles.to_host()?, rows);
    assert_eq!(records.to_host()?, keys);
    assert_eq!(occurrences.to_host()?, lanes);
    assert_eq!(writers.to_host()?, outputs);
    assert_eq!(deltas.to_host()?, lifted);
    assert_eq!(out.to_host()?, image);
    let zero = F128::from_raw(0);
    let one = F128::from_raw(1);
    let pair = |lo: u128, hi: u128| F128::from_raw(lo | (hi << 64));
    let mut prefix = [zero; 335];
    prefix[0] = pair(2, 4 | (3 << 16) | (8 << 32));
    prefix[1] = pair(14, 32 | (2 << 16) | (8 << 32));
    // One term per family on the first lane of the writing port.
    prefix[10] = pair(78, 335);
    prefix[14] = prefix[10];
    prefix[78] = pair(0, 8);
    prefix[79..].fill(one);
    let valid = DeviceTable::from_host(&ctx, prefix_id?, &prefix)?;
    prefix[78] = pair(0, 32);
    let poison = DeviceTable::from_host(&ctx, bad_prefix_id?, &prefix)?;
    let mut point = [zero; 16];
    point[7] = one;
    point[8] = one;
    let point = DeviceTable::from_host(&ctx, point_id?, &point)?;
    let reads = ctx.reserve(reads_id?, words)?;
    let failed = DeviceTable::from_host(&ctx, failed_id, &[0, 0])?;
    let bad = DeviceTable::from_host(&ctx, bad_id?, &vec![one; 5 * N + 1])?;
    let good = DeviceTable::from_host(&ctx, ok_id?, &vec![zero; 5 * N + 1])?;
    for (terms, groups, ledger) in [(&poison, &bad, &failed), (&valid, &good, &fault)] {
        let mut indexed = history;
        indexed.streams.fault = address(ledger);
        let failure = ledger.ordered_fields();
        let tables = all.clone().chain([terms, groups, &point, &reads, &failure]);
        ctx.launch("binary_jolt_z_weights", tables, |stream| {
            #[cfg(feature = "cuda")]
            // SAFETY: tables covers both launches, including the point, groups and fault ledger.
            unsafe {
                binary_jolt_z_weights(
                    &pack,
                    &indexed,
                    terms.device(),
                    terms.len() as u64,
                    reads.device_mut(),
                    point.device_mut(),
                    groups.device_mut(),
                    stream,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (indexed, stream);
                ERROR_NO_DEVICE
            }
        })?;
    }
    assert_ne!(failed.to_host()?[0], 0);
    assert_eq!(fault.to_host()?[0], 0);
    assert!(bad.to_host()?.iter().all(|&x| x == zero));
    let projected = good.to_host()?;
    for (i, row) in rows.as_chunks::<4>().0.iter().take(N).enumerate() {
        assert_eq!(projected[5 * i], one);
        assert_eq!(projected[5 * i + 1], lifted[row[2] as usize]);
    }
    Ok(())
}

// keep: (c) Exercise fused stores, signed loads, all call flavours and both delayed PAD words.
#[test]
#[expect(
    unsafe_code,
    reason = "synchronous host instantiation of the replay hooks"
)]
fn raw_history_from_fragment_cursors() -> Result<(), ScheduleError> {
    use binary_jolt_isa::BigintFlavour;

    unsafe extern "C" {
        fn binary_jolt_z_history_host(rows: *const [u32; 8], count: usize) -> u32;
    }
    let mut rows = Vec::new();
    for family in Family::ALL {
        append_rules(&mut rows, &FamilyLowering::straddle(family), 0, 0)?;
    }
    let calls = KeccakCall::ALL
        .into_iter()
        .map(PortCall::Keccak)
        .chain(BigintFlavour::all().map(PortCall::Bigint));
    for call in calls {
        let lowering = FamilyLowering::new(&[call]).ok_or_else(invalid)?;
        append_rules(&mut rows, &lowering, 0, 0)?;
    }
    // SAFETY: each row has eight words. The synchronous host fixture bounds every read by count.
    let status = unsafe { binary_jolt_z_history_host(rows.as_ptr(), rows.len()) };
    assert_eq!(status, 0);
    Ok(())
}
