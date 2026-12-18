use super::{admitted::Case, run, CudaDriver};
use crate::device::schedule::ram::{
    output::pack_words,
    ports::indexed::{
        source::{
            Fragments, ReplayChecks, ReplayTrace, ScatterArgs, Slab, SourceRanges, SourceTables,
        },
        IncomingImage,
    },
    RamTrace,
};
use crate::device::{Device, DeviceTable, Shape, MEMORY_VALUE};
use crate::keccak_gkr::records::{history::ReplayHandoff, HistoryIdentity};
use crate::keccak_gkr::KeccakGkrError;
use binary_jolt_isa::{KeccakCall, PortCall};
use binary_jolt_kernels::source::layout::TraceLayout;
use std::ffi::c_void;

// SAFETY: the C wrapper copies the repr(C) packet and the six column
// addresses, geometry, first advice code and tape lengths into kernel arguments.
unsafe extern "C" {
    fn bjk_scatter_fixture(
        args: *const ScatterArgs,
        columns: *const [u64; 13],
        stream: *mut c_void,
    ) -> i32;
}

pub(super) struct Attempt {
    identity: HistoryIdentity,
    ticket: ReplayHandoff,
}

// The source consists of the guest's port facts. Only Z's cursor computes
// ranked offsets, normalized bases and deltas. Other cycles have no RAM op.
pub(super) fn exercise(mut case: Case, fail: bool, previous: Option<Attempt>) -> Attempt {
    if let Some(old) = &previous {
        case.replay.proof = old.identity.proof;
        assert_eq!(case.replay, old.identity);
    }
    let id = case.replay;
    let t = 1usize << id.log_t;
    let bits = id.address_bits as usize;
    let rows = case.events.last().map_or(1, |e| e.cycle + 1);
    let fragments = Fragments::new(0..rows as u64, id.log_t).unwrap();
    let mut text = vec![[0u64; 8]];
    text[0][7] = 1;
    let mut index = vec![u32::MAX; t];
    index[..rows].fill(0);
    let mut columns = [(); 8].map(|()| vec![0u64; t]);
    let mut tape = Vec::new();
    let mut lengths = [0; 4];
    let mut ports = Vec::new();
    let mut posts = Vec::new();
    for event in &case.events {
        let PortCall::Keccak(call) = event.call else {
            unreachable!()
        };
        let pc = 128 + 4 * ports.len() as u64;
        index[event.cycle] = text.len() as u32;
        text.push([
            pc,
            pc + 4,
            pc,
            event.call.advice_code().into(),
            0x000c_0b0a,
            0,
            call.word().into(),
            1,
        ]);
        let first = tape.len();
        let start = posts.len();
        for (p, port) in event.ports.iter().enumerate() {
            columns[p][event.cycle] = port.first_address;
            tape.extend_from_slice(&port.pre_words);
            if let Some(change) = &port.xor_deltas {
                posts.extend(
                    port.pre_words
                        .iter()
                        .zip(change)
                        .map(|(old, delta)| old ^ delta),
                );
            }
        }
        lengths[call as usize] = (tape.len() - first) as u64;
        ports.push([
            event.cycle as u64,
            start as u64,
            (posts.len() - start) as u64,
        ]);
    }
    for i in 2..t.min(rows + 2) {
        columns[TraceLayout::prev_ft2()][i] = text[index[i - 2] as usize][1];
    }
    columns[TraceLayout::prev_address()][0] = u64::from(fail);
    let mut prefixes = Vec::new();
    for checkpoint in 0..fragments.checkpoints() {
        let stop = fragments.row(checkpoint).unwrap() as usize;
        for family in 0..case.recipe.counts().families {
            let mut total = 0;
            for p in case
                .recipe
                .population()
                .iter()
                .filter(|p| p.family == family)
            {
                let call = case.recipe.call(family, p.flag).unwrap();
                total += case
                    .events
                    .iter()
                    .filter(|e| e.cycle < stop && e.call == call)
                    .count();
            }
            prefixes.push(total as u32);
        }
    }
    let mut initial = vec![
        0u64;
        case.initial
            .iter()
            .map(|(i, _)| *i as usize + 1)
            .max()
            .unwrap()
    ];
    for &(word, value) in &case.initial {
        initial[word as usize] = value;
    }
    let mut shape = Shape::new(id.log_t, 1, vec![]);
    let life = 0..=MEMORY_VALUE + 1;
    let layout = case
        .recipe
        .clone()
        .declare(&mut shape, *life.end())
        .unwrap();
    let slot = shape.table::<u64>(6, life.clone()).unwrap();
    let ram = shape.table(t / 2, life.clone()).unwrap();
    let image = shape
        .table(initial.len().div_ceil(2), life.clone())
        .unwrap();
    let prefix = shape.table(prefixes.len(), life.clone()).unwrap();
    let indices = shape.table(t, life.clone()).unwrap();
    let words = columns
        .each_ref()
        .map(|_| shape.table(t, life.clone()).unwrap());
    let masks = shape.table(t * 4, life.clone()).unwrap();
    let code = shape.table(8 * text.len(), life.clone()).unwrap();
    let input = [tape.as_slice(), ports.as_flattened(), posts.as_slice()];
    let slabs = input.map(|v| (!v.is_empty()).then(|| shape.table(v.len(), life.clone()).unwrap()));
    let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
    let targets = layout.reserve(&ctx, id).unwrap();
    case.id.history_token = targets.invocation();
    let slot = ctx.reserve(slot, 6).unwrap();
    let incoming = IncomingImage::new(
        DeviceTable::from_host(&ctx, image, &pack_words(&initial)).unwrap(),
        initial.len(),
    )
    .unwrap();
    let ram = RamTrace::upload(
        &ctx,
        ram,
        &vec![0; t],
        &vec![false; t],
        bits,
        id.log_t as usize,
    )
    .unwrap();
    let indices = DeviceTable::from_host(&ctx, indices, &index).unwrap();
    let words = std::array::from_fn::<_, 8, _>(|i| {
        DeviceTable::from_host(&ctx, words[i], &columns[i]).unwrap()
    });
    let original = DeviceTable::from_host(&ctx, masks, &vec![0; t * 4]).unwrap();
    let text = DeviceTable::from_host(&ctx, code, text.as_flattened()).unwrap();
    let prefix = DeviceTable::from_host(&ctx, prefix, &prefixes).unwrap();
    let data = std::array::from_fn::<_, 3, _>(|i| {
        slabs[i].map(|s| DeviceTable::from_host(&ctx, s, input[i]).unwrap())
    });
    let [tape_source, port_source, post_source] = data.each_ref().map(|v| Slab {
        first: 0,
        words: v.as_ref(),
    });
    let tables = SourceTables {
        tape: tape_source,
        ports: port_source,
        posts: post_source,
        overflow: Slab {
            first: 0,
            words: None,
        },
        prefixes: &prefix,
    };
    let ranges = SourceRanges {
        rows: 0..rows as u64,
        tape: 0..tape.len() as u64,
        ports: 0..ports.len() as u64,
        posts: 0..posts.len() as u64,
        x32: 0,
    };
    let trace = ReplayTrace::fixture(&ram, &indices, &words);
    let checks = ReplayChecks {
        original: &original,
        text: &text,
        pad_index: u32::MAX.into(),
        pad_fall: 0,
        pos_start: 64,
        patches: None,
    };
    let args = std::array::from_fn(|i| match i {
        6 => id.lowest_address,
        7 => u64::from(id.address_bits),
        8 => u64::from(PortCall::Keccak(KeccakCall::KeccakF).advice_code()),
        9.. => lengths[i - 9],
        _ => words[i].device().addr() as u64,
    });
    let mut d = CudaDriver::open(0).unwrap();
    let mut retained = None;
    let (f, starts) = case.build_with(&mut d, |plan| {
        let ticket = plan.reserve_replay(&targets).unwrap();
        retained = Some(plan.reserve_replay(&targets).unwrap());
        let replay = targets
            .scatter(&ctx, id, &ranges, tables, &incoming)
            .unwrap()
            .enqueue(&ctx, trace, checks, [], |packet, stream| {
                // SAFETY: Scatter tracks all column and source leases on this stream.
                // The fixture retains the trace through the final graph drain.
                unsafe { bjk_scatter_fixture(packet, &raw const args, stream) }
            })
            .unwrap()
            .finish()
            .unwrap();
        if let Some(old) = previous {
            assert!(matches!(
                old.ticket.bind(&replay, plan, &slot),
                Err(KeccakGkrError::Order("stale Keccak reservation"))
            ));
        }
        Some(ticket.bind(&replay, plan, &slot).unwrap())
    });
    ctx.sync().unwrap();
    run(
        ctx.device().compute.addr() as u64,
        &mut d,
        f,
        Some(starts),
        fail.then_some(1),
    );
    Attempt {
        identity: id,
        ticket: retained.unwrap(),
    }
}
