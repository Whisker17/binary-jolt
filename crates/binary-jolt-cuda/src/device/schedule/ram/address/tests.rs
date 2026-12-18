use std::error::Error;

use binary_jolt_transcript::schedule::{Op, ValueRange};

use super::*;
use crate::device::Device;

struct Leases<'a>(Vec<&'a DeviceTable<F128>>);

impl Slots<&DeviceTable<F128>> for Leases<'_> {
    fn index(&self) -> usize {
        7
    }

    fn op(&self) -> Op {
        Op::Squeeze {
            into: ValueRange { start: 0, len: 1 },
        }
    }

    fn draw(&self, _: usize) -> Result<*const c_void, Failure> {
        Err(Failure::UnsetValue)
    }

    fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        self.0
            .iter()
            .any(|input| ptr::eq(*input, table))
            .then(|| table.device())
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (Handle, Handle) {
        (ptr::null_mut(), ptr::null_mut())
    }
}

// keep: (b) crossing loads can leave a declared writer point outside the address leases.
#[cfg(not(feature = "cuda"))]
#[test]
fn cached_port_writes_follow_live_leases() -> Result<(), Box<dyn Error>> {
    for bits in [3, 4, 13, 14] {
        let mut shape = Shape::new(10, 1, Vec::new());
        let [dir, occ, read, write, delta, point] =
            [4, 3, 5, 1, 1, bits].map(|len| shape.table(len, 0..=0));
        let ctx = Device::backed(&shape)?.begin()?;
        let cycles = ctx.reserve(dir?, 4)?;
        let occurrences = ctx.reserve(occ?, 3)?;
        let reads = ctx.reserve(read?, 5)?;
        let writer_indices = ctx.reserve(write?, 1)?;
        let deltas = ctx.reserve(delta?, 1)?;
        let q = ctx.reserve(point?, bits)?;
        for writers in [0, 1] {
            // Two crossing loads each read two words. The optional writer adds one more.
            let counts = RamPortCounts {
                occurrences: 4 + writers,
                cycles: 2 + writers,
                groups: 2 + writers,
                writers,
                writer_groups: writers,
                families: 2,
                writer_families: 1,
                protected: true,
            };
            let plan = address_plan(1 << 10, bits, counts)?;
            let ports = AddressPorts {
                counts,
                cycles: &cycles,
                occurrences: &occurrences,
                reads: &reads,
                writers: &writer_indices,
                deltas: &deltas,
                q: Some(&q),
            };
            assert!(ports.fits_address(bits, true));
            let step = Leases(ports.address_inputs().collect());
            let direct = ports
                .address_args(&step, plan.cycles())
                .map_err(|e| ScheduleError::at(7, e))?;
            if writers == 0 {
                assert_eq!(step.input(&q), Err(Failure::Sink));
                assert_eq!(direct.q, 0);
            } else {
                assert_eq!(direct.q, q.device().addr() as u64);
                assert_eq!(
                    ports.cached_writes(&Leases(Vec::new()), true, plan.blocks()),
                    Err(Failure::Sink)
                );
            }
            let mut cached = Vec::new();
            for round in 0..bits {
                if RamRound::of(round, bits, 10) == Some(RamRound::CachedAddress) {
                    cached.push(round);
                    for masked in [false, true] {
                        let (address, grid) = ports
                            .cached_writes(&step, masked, plan.blocks())
                            .map_err(|e| ScheduleError::at(9, e))?;
                        assert_eq!(address.addr() as u64, direct.q);
                        assert_eq!(grid, u32::from(masked && writers != 0));
                    }
                }
            }
            let expected = if bits < 10 {
                vec![1]
            } else {
                vec![1, 3, 5, 7, 11]
            };
            assert_eq!(cached, expected);
        }
    }
    Ok(())
}

// keep: (e) a flipped high bit leaves the projected value and final XOR unchanged
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
fn native_chronological_old_words_precede_any_address_bind() -> Result<(), Box<dyn Error>> {
    history::<18, 11>(&[(0, 1), (1, 2), (1024, 5), (1025, 9)], &[])
}

// keep: (e) tagged old words remain mandatory across a split cycle even at zero weight
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
fn native_tagged_old_words_precede_aliased_port_writes() -> Result<(), Box<dyn Error>> {
    history::<13, 2>(&[(0, 11), (1, 27)], &[509, 4089, 4090, 8180])
}

fn history<const LOG_T: usize, const BITS: usize>(
    seeds: &[(u64, u64)],
    events: &[u64],
) -> Result<(), Box<dyn Error>> {
    const ZERO: F128 = F128::from_raw(0);
    const ONE: F128 = F128::from_raw(1);
    let t = 1 << LOG_T;
    let n = events.len();
    let tagged = n != 0;
    let mut state: Vec<_> = seeds.iter().map(|&(_, word)| word).collect();
    let mut old = vec![0u64; t];
    let mut delta = vec![0u64; t];
    let mut indices = vec![0; t];
    let mut stores = vec![false; t];
    let mut payload = Vec::new();
    let mut starts = Vec::new();
    for j in 0..t {
        let crossing = events.iter().position(|&c| c as usize == j);
        let lane = if crossing.is_some() {
            0
        } else if !tagged && j >= t - 1025 {
            2 + j % 2
        } else {
            j % 2
        };
        indices[j] = seeds[lane].0;
        old[j] = state[lane];
        if let Some(r) = crossing {
            // The two tagged reads and native slot precede the write at rank 4096.
            if matches!(j, 4089 | 8180) {
                starts.push([state[0], state[1]]);
            }
            stores[j] = true;
            let changes = [1 << (63 - r), if r == 2 { 0 } else { 1 << (12 + r) }];
            payload.extend_from_slice(&state);
            payload.extend(changes);
            state[0] ^= changes[0];
            state[1] ^= changes[1];
        } else if tagged {
            stores[j] = matches!(j, 31 | 32 | 512 | 4096);
            delta[j] = u64::from(stores[j]) << 43;
        } else {
            stores[j] = j.is_multiple_of(3) && j + 96 < t;
            if stores[j] && !j.is_multiple_of(11) {
                delta[j] = (j as u64).rotate_left(39);
            }
        }
        state[lane] ^= delta[j];
    }
    let counts = RamPortCounts {
        cycles: n,
        groups: n,
        writer_groups: n,
        occurrences: 2 * n,
        writers: 2 * n,
        families: usize::from(tagged),
        writer_families: usize::from(tagged),
        protected: false,
    };
    let mut shape = Shape::new(LOG_T as u32, 1, Vec::new());
    let layout = AddressLayout::declare_with_ports(&mut shape, LOG_T, BITS, 0..=0, counts)?;
    let [trace_id, initial_id, ranges_id, gamma_id, lift_id, inc_id, fault_id, point_id, bad_id] =
        [t / 2, seeds.len(), 1, 1, 64, t, 1, BITS, 1].map(|len| shape.table(len, 0..=0));
    let [dir_id, occ_id, writers_id, ledger_id] =
        [20, 16, 8, 2].map(|len| shape.table::<u32>(len, 0..=0));
    let [reads_id, deltas_id] = [8; 2].map(|len| shape.table(len, 0..=0));
    let [headers_id, records_id, payload_id, clean_id, old_id, raw_id] =
        [4, 4, 16, 16, t, t].map(|len| shape.table(len, 0..=0));
    let ctx = Device::new(0, &shape)?.begin()?;
    let old_table = DeviceTable::from_host(&ctx, old_id?, &old)?;
    let lifted: Vec<_> = delta
        .iter()
        .map(|&d| F128::from_raw(u128::from(d & 1)))
        .collect();
    let delta = DeviceTable::from_host(&ctx, raw_id?, &delta)?;
    let fault = DeviceTable::from_host(&ctx, fault_id?, &[ZERO])?;
    let mut weights = [ZERO; 64];
    weights[0] = ONE;
    let tables = AddressTables {
        expanded: None,
        trace: &RamTrace::upload(&ctx, trace_id?, &indices, &stores, BITS, LOG_T)?,
        initial: &RamInitial::upload(&ctx, initial_id?, seeds, BITS)?,
        ranges: &RamRanges::upload(&ctx, ranges_id?, &[], BITS)?,
        gamma: &DeviceTable::from_host(&ctx, gamma_id?, &[ZERO])?,
        inc: &DeviceTable::from_host(&ctx, inc_id?, &lifted)?,
        lift: &DeviceTable::from_host(&ctx, lift_id?, &weights)?,
        ports: None,
        compact_weights: None,
    };
    let prepare = |ports| -> Result<_, ScheduleError> {
        let mut read = layout.prepare(&ctx, &[ZERO; LOG_T], AddressTables { ports, ..tables })?;
        read.native = Some([old_table.ordered_fields(), delta.ordered_fields()]);
        let cells = &read.work[Work::Checkpoints as usize];
        ctx.write_host(cells, &vec![ZERO; cells.len()])?;
        Ok(read)
    };
    let submit = |read: &FoldedAddress<'_>,
                  kind,
                  prior,
                  receipt: &DeviceTable<F128>,
                  extra: &[&DeviceTable<F128>],
                  mut raw: RawHistory|
     -> Result<(), ScheduleError> {
        let leases = Leases(read.inputs().collect());
        let mut scan = read
            .scan(&leases, prior, kind, receipt.device_mut())
            .map_err(|e| ScheduleError::at(7, e))?;
        raw.native_old = scan.raw.native_old;
        raw.native_inc = scan.raw.native_inc;
        raw.status = scan.raw.status;
        scan.raw = raw;
        let inputs = leases
            .0
            .into_iter()
            .chain([receipt])
            .chain(extra.iter().copied());
        ctx.launch("RAM history", inputs, |stream| {
            // SAFETY: the scan includes its bound draws, counters and all input leases.
            unsafe { scan.enqueue(stream) }
        })?;
        Ok(())
    };
    if !tagged {
        let read = prepare(None)?;
        let cells = &read.work[Work::Checkpoints as usize];
        let point: [F128; BITS] = std::array::from_fn(|i| F128::from_raw((i + 3) as u128));
        let draws = DeviceTable::from_host(&ctx, point_id?, &point)?;
        let launch = |round| {
            let kind = RamRound::of(round, BITS, LOG_T).ok_or_else(table_shape)?;
            let mut prior = [ptr::null(); MAX_POINT_BITS];
            for (k, slot) in prior.iter_mut().take(round).enumerate() {
                *slot = draws.device().wrapping_byte_add(16 * k);
            }
            submit(&read, kind, prior, &fault, &[&draws], RawHistory::default())
        };
        let controls = &read.work[Work::Controls as usize];
        let poison = vec![F128::from_raw(u128::MAX); controls.len()];
        for round in [0, 10] {
            ctx.write_host(controls, &poison)?;
            launch(round)?;
            assert_eq!(fault.to_host()?, [ZERO]);
            let (lo, hi) = point[..round].split_at(round / 2);
            let expected = [equality(lo), equality(hi)].concat();
            assert_eq!(&controls.to_host()?[..expected.len()], expected);
            if round == 0 {
                assert_eq!(&cells.to_host()?[..2], &[ONE, F128::from_raw(2)]);
                launch(2)?;
                assert_eq!(cells.to_host()?[0], (ONE + point[0]) * (ONE + point[1]));
            }
        }
        for j in [31, 32, 511, 512, 4095, 4096, t - 1] {
            ctx.write_host(&fault, &[ZERO])?;
            ctx.write_host_at(&old_table, j, &[old[j] ^ (1 << 63)])?;
            launch(0)?;
            launch(2)?;
            assert_eq!(cells.to_host()?[0], ONE);
            assert_eq!(fault.to_host()?[0].to_raw(), (4 << 64) | 8, "cycle {j}");
            ctx.write_host_at(&old_table, j, &[old[j]])?;
        }
        ctx.write_host(&fault, &[ZERO])?;
        launch(0)?;
        assert_eq!(fault.to_host()?, [ZERO]);
        return Ok(());
    }

    let ledger = DeviceTable::from_host(&ctx, ledger_id?, &[0; 2])?;
    let rejected = DeviceTable::from_host(&ctx, bad_id?, &[ZERO])?;
    let headers = DeviceTable::from_host(&ctx, headers_id?, events)?;
    let records = DeviceTable::from_host(&ctx, records_id?, &[0, 1, 2, 3])?;
    let words = DeviceTable::from_host(&ctx, payload_id?, &payload)?;
    let clean = DeviceTable::from_host(&ctx, clean_id?, &payload)?.ordered_fields();
    let inputs = [&headers, &records, &words].map(DeviceTable::ordered_fields);
    let rows = events
        .iter()
        .map(|&c| c as u32)
        .chain([t as u32])
        .zip([0, 2, 4, 6, 8])
        .flat_map(|(c, r)| [c, r, r, 0])
        .collect::<Vec<_>>();
    let occ = [0, 1, 2, 3].map(|r| [r, 0, r, 1]);
    let cycles = DeviceTable::from_host(&ctx, dir_id?, &rows)?.ordered_fields();
    let occurrences = DeviceTable::from_host(&ctx, occ_id?, occ.as_flattened())?.ordered_fields();
    let writers =
        DeviceTable::from_host(&ctx, writers_id?, &[0, 1, 2, 3, 4, 5, 6, 7])?.ordered_fields();
    let reads = DeviceTable::from_host(&ctx, reads_id?, &[ZERO; 8])?;
    let deltas = DeviceTable::from_host(&ctx, deltas_id?, &[ZERO; 8])?;
    let read = prepare(Some(AddressPorts {
        counts,
        cycles: &cycles,
        occurrences: &occurrences,
        reads: &reads,
        writers: &writers,
        deltas: &deltas,
        q: None,
    }))?;
    let addr = |t: &DeviceTable<F128>| t.device().addr() as u64;
    let [head, keys, _] = inputs.each_ref().map(addr);
    let [dir, occ, wr] = [&cycles, &occurrences, &writers].map(addr);
    let kind = RamRound::with_ports(0, BITS, LOG_T).ok_or_else(table_shape)?;
    let cells = read.work[Work::Checkpoints as usize].clone();
    let flags = ledger.ordered_fields();
    let launch = |index, data: &DeviceTable<F128>, receipt| {
        let flag = ledger.device().wrapping_byte_add(4 * index).addr() as u64;
        let raw = RawHistory::crossing_test(keys, dir, occ, wr, [head, addr(data)], 4, flag);
        let prior = [ptr::null(); MAX_POINT_BITS];
        submit(
            &read,
            kind,
            prior,
            receipt,
            &[&flags, &inputs[0], &inputs[1], data],
            raw,
        )
    };
    for flip in [None, Some(4), Some(5), Some(9), None] {
        let mut supplied = payload.clone();
        if let Some(k) = flip {
            supplied[k] ^= 1 << 63;
        }
        ctx.write_host(&words, &supplied)?;
        let index = usize::from(flip.is_none());
        let receipt = if flip.is_some() { &rejected } else { &fault };
        ctx.write_host(receipt, &[ZERO])?;
        ctx.write_host_at(&ledger, index, &[0])?;
        launch(index, &inputs[2], receipt)?;
        let expected_fault = if flip.is_some() { (4 << 64) | 8 } else { 0 };
        assert_eq!(receipt.to_host()?[0].to_raw(), expected_fault);
        assert_eq!(ledger.to_host()?[index], u32::from(flip.is_some()));
        let checkpoints = cells.to_host()?;
        for (block, expected) in starts.iter().enumerate() {
            let start = (block + 1) * 1024;
            let pair = expected.map(|v| F128::from_raw(u128::from(v)));
            assert_eq!(&checkpoints[start..start + 2], pair);
        }
    }
    ctx.write_host(&fault, &[ZERO])?;
    ctx.write_host(&rejected, &[ZERO])?;
    ctx.write_host(&ledger, &[0, 0])?;
    payload[9] ^= 1 << 63;
    ctx.write_host(&words, &payload)?;
    launch(0, &inputs[2], &rejected)?;
    launch(1, &clean, &fault)?;
    assert_eq!(fault.to_host()?, [ZERO]);
    assert_eq!(rejected.to_host()?[0].to_raw(), (4 << 64) | 8);
    assert_eq!(ledger.to_host()?, [1, 0]);
    Ok(())
}
