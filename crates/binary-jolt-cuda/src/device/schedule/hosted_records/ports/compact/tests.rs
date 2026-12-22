use std::ptr::null;

use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::AccessKind;
use binary_jolt_arith::NibbleLinearMap;
use binary_jolt_kernels::link::RecordProductNode as Node;
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_prover::stages::hosted::device::{SymbolicPortFactor, SymbolicPortTable};
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::reduce::ports::{delta_words, result_word};
use jolt_field::{One, Zero, F128};

use super::super::interpolation_matrix;
use super::super::lower::{schedule_member_dag, Meta, ScheduledMemberDag};
#[cfg(feature = "cuda")]
use super::launch_compact_port_sender_endpoint;
use super::{
    compact_partials_fields, compact_port_dict_fold_host, compact_port_family_round_host,
    compact_port_materialize_fold2_host, compact_port_pingpong_bind_host,
    compact_port_pushed_prebank_host, compact_port_sender_endpoint_host, CompactBankLayout,
    CompactColDesc, CompactDictFoldArgs, CompactEndpointField, CompactFactorClass,
    CompactFamilyRoundArgs, CompactFoldJob, CompactMaterializeFold2Args, CompactMemberProg,
    CompactMultiChunk, CompactOp, CompactOpcode, CompactPingPongBindArgs, CompactPushedPrebankArgs,
    CompactSenderEndpointArgs, CompactSplitEqDesc, CompactWordKind, PortHeaderKind, PortSourceDesc,
    COMPACT_NONE, COMPACT_PORT_STRIDE, COMPACT_STATE_EQ_LANE_OFFSET, COMPACT_STATE_SPLIT_EQ_OFFSET,
    COMPACT_STATE_TILE_B_OFFSET, COMPACT_STATE_TILE_META_OFFSET,
};
#[cfg(feature = "cuda")]
use crate::device::{Device, DeviceTable, GpuError, Shape};

fn f(seed: u64) -> F128 {
    let lo = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(0xbf58_476d_1ce4_e5b9);
    let hi = (seed ^ 0x517c_c1b7_2722_0a95)
        .wrapping_mul(0x94d0_49bb_1331_11eb)
        .wrapping_add(1);
    F128::from_raw(u128::from(lo) | (u128::from(hi) << 64))
}

fn pair_field(lo: usize, hi: usize) -> F128 {
    F128::from_raw(u128::from(lo as u64) | (u128::from(hi as u64) << 64))
}

fn build_nibble_lut(r_bit: &[F128; 6]) -> ([F128; 64], Vec<F128>) {
    let weights: [F128; 64] = equality_table(r_bit)
        .expect("6 bit coords")
        .try_into()
        .expect("64 bit weights");
    let mut lut = Vec::with_capacity(256);
    for nibble in 0..16 {
        for pat in 0..16 {
            let mut acc = F128::zero();
            for b in 0..4 {
                if (pat >> b) & 1 == 1 {
                    acc += weights[nibble * 4 + b];
                }
            }
            lut.push(acc);
        }
    }
    (weights, lut)
}

fn build_suffix_pyramid(coords: &[F128]) -> Vec<F128> {
    let mut out = Vec::new();
    for k in 0..=coords.len() {
        out.extend_from_slice(&eq_table(&coords[k..], None));
    }
    out
}

/// Builds a genuine `ReadLayout` `Prefix` table for 1 family at `slot` with `ports` ports,
/// `lanes = 1 << lane_bits`, and `record_bits = m`, returning `(prefix_fields, eval_closure)`
/// where `eval_closure(port, is_output, lane, record)` is the exact direct-sum ground truth.
struct MockPrefix {
    fields: Vec<F128>,
    slot: u32,
    ports: usize,
    lanes: usize,
    records: usize,
    dense: Vec<F128>, // indexed by ((is_output * ports + port) * lanes + lane) * records + g
}

impl MockPrefix {
    fn build(slot: u32, ports: usize, lane_bits: usize, record_bits: usize, seed: u64) -> Self {
        let lanes = 1usize << lane_bits;
        let records = 1usize << record_bits;
        let slot_count = slot as usize + 1;
        let mut fields = vec![F128::zero(); slot_count];
        let dir_base = fields.len();
        fields[slot as usize] = pair_field(dir_base, lanes | (ports << 16) | (record_bits << 32));
        fields.resize(dir_base + ports * lanes, F128::zero());
        let mut dense = vec![F128::zero(); 2 * ports * lanes * records];

        for port in 0..ports {
            for lane in 0..lanes {
                let first = fields.len();
                for is_output in [false, true] {
                    let post = usize::from(is_output);
                    let low = record_bits.min(1);
                    let high = record_bits - low;
                    let rows = 1usize << low;
                    let low_vals: Vec<F128> = (0..rows)
                        .map(|r| {
                            f(seed
                                + (port as u64) * 1009
                                + (lane as u64) * 37
                                + (post as u64) * 503
                                + r as u64)
                        })
                        .collect();
                    let hi_pts: Vec<F128> = (0..high)
                        .map(|b| {
                            f(seed + 7777 + (port as u64) * 53 + (lane as u64) * 11 + b as u64)
                        })
                        .collect();
                    let tag = low | (high << 8) | (post << 16);
                    fields.push(pair_field(0, tag));
                    fields.extend_from_slice(&low_vals);
                    fields.extend_from_slice(&hi_pts);

                    for g in 0..records {
                        let mut w = low_vals[g & (rows - 1)];
                        for (b, &pt) in hi_pts.iter().enumerate() {
                            let bit = (g >> (low + b)) & 1;
                            w *= pt + if bit == 0 { F128::one() } else { F128::zero() };
                        }
                        let in_idx = (port * lanes + lane) * records + g;
                        dense[in_idx] += w;
                        if is_output {
                            let out_idx = ((ports + port) * lanes + lane) * records + g;
                            dense[out_idx] += w;
                        }
                    }
                }
                fields[dir_base + port * lanes + lane] = pair_field(first, fields.len());
            }
        }
        Self {
            fields,
            slot,
            ports,
            lanes,
            records,
            dense,
        }
    }

    fn eval(&self, port: usize, is_output: bool, lane: usize, g: usize) -> F128 {
        let idx =
            ((usize::from(is_output) * self.ports + port) * self.lanes + lane) * self.records + g;
        self.dense[idx]
    }
}

/// Direct-sum §1.1 member: `P_u(x) = sum_t coeff_t * prod_{c in factors_t} T_c(x)`.
#[derive(Clone)]
struct DirectMember {
    offset: usize,
    width: usize,
    terms: Vec<(F128, Vec<usize>)>,
}

/// Direct-sum §1.1 oracle over full `(nu + m)`-variable dense tables `T_c(l + 2^nu * g)`.
struct DirectOracle {
    lane_bits: usize,
    record_bits: usize,
    tables: Vec<Vec<F128>>,
    members: Vec<DirectMember>,
    challenges: Vec<F128>,
}

impl DirectOracle {
    fn new(
        lane_bits: usize,
        record_bits: usize,
        tables: Vec<Vec<F128>>,
        members: Vec<DirectMember>,
    ) -> Self {
        let dom = 1usize << (lane_bits + record_bits);
        for t in &tables {
            assert_eq!(t.len(), dom);
        }
        Self {
            lane_bits,
            record_bits,
            tables,
            members,
            challenges: Vec::new(),
        }
    }

    fn round_samples(&self, round: usize) -> Vec<(usize, Vec<F128>)> {
        let total = self.lane_bits + self.record_bits;
        let pairs = 1usize << (total - 1 - round);
        let mut out = Vec::new();
        for (mi, member) in self.members.iter().enumerate() {
            if round < member.offset {
                continue;
            }
            let mut sums = vec![F128::zero(); member.width];
            for pair in 0..pairs {
                for (s, sum) in sums.iter_mut().enumerate() {
                    let s_f = F128::from_raw(s as u128);
                    let mut poly_val = F128::zero();
                    for (coeff, factors) in &member.terms {
                        let mut prod = *coeff;
                        for &col in factors {
                            let lo = self.tables[col][2 * pair];
                            let hi = self.tables[col][2 * pair + 1];
                            prod *= lo + s_f * (lo + hi);
                        }
                        poly_val += prod;
                    }
                    *sum += poly_val;
                }
            }
            out.push((mi, sums));
        }
        out
    }

    fn bind(&mut self, challenge: F128) {
        self.challenges.push(challenge);
        for table in &mut self.tables {
            let next_len = table.len() / 2;
            let mut next = Vec::with_capacity(next_len);
            for j in 0..next_len {
                let lo = table[2 * j];
                let hi = table[2 * j + 1];
                next.push(lo + challenge * (lo + hi));
            }
            *table = next;
        }
    }

    fn endpoint(&self, fields: &[(usize, Option<Vec<F128>>)]) -> Vec<F128> {
        assert_eq!(self.challenges.len(), self.lane_bits + self.record_bits);
        let eq_lane = eq_table(&self.challenges[..self.lane_bits], None);
        fields
            .iter()
            .map(|(col, consts)| {
                let mut v = self.tables[*col][0];
                if let Some(c) = consts {
                    for (w, &k) in eq_lane.iter().zip(c) {
                        v += *w * k;
                    }
                }
                v
            })
            .collect()
    }
}

/// Runs the full compact port lifecycle (all rounds + pending final bind + endpoint) on the
/// C++17 host mirrors and asserts bit-exact agreement with `DirectOracle` at every round,
/// every active member, every sample, every interpolated monomial, and every endpoint field.
struct CompactFixture {
    source: PortSourceDesc,
    pub_tables: Vec<F128>,
    meta: Vec<u32>,
    fold_state: Vec<F128>,
    cols_at: u32,
    num_cols: u32,
    fold_jobs_at: u32,
    fold_job_count: u32,
    split_eq_at: u32,
    split_eq_count: u32,
    has_tile: u32,
    witness_cols_at: u32,
    num_witness_cols: u32,
    pushed_cols_at: u32,
    num_pushed_cols: u32,
    fields_at: u32,
    num_fields: u32,
    word_lut_offset: u32,
    member_progs: Vec<(usize, CompactMemberProg)>, // (offset, prog)
    blocks: u32,
    poison_witness_banks_when_empty: bool,
}

impl CompactFixture {
    fn verify_against_direct(
        &mut self,
        oracle: &mut DirectOracle,
        endpoint_fields: &[(usize, Option<Vec<F128>>)],
        challenges: &[F128],
    ) {
        let nu = self.source.lane_bits as usize;
        let m = self.source.record_bits as usize;
        let total_rounds = nu + m;
        assert_eq!(challenges.len(), total_rounds);

        let w = self.num_witness_cols as usize;
        let p = self.num_pushed_cols as usize;
        let cap = self.source.capacity as usize;
        let bank_a_layout = CompactBankLayout::bank_a(m, cap, w, p).expect("bank A layout");
        let bank_b_layout = CompactBankLayout::bank_b(m, cap, w, p).expect("bank B layout");
        let ba_w_stride = bank_a_layout.witness_stride;
        let bb_w_stride = bank_b_layout.witness_stride;
        let ba_p_stride = bank_a_layout.pushed_stride;
        let bb_p_stride = bank_b_layout.pushed_stride;
        let ba_p_base = bank_a_layout.pushed_base;
        let bb_p_base = bank_b_layout.pushed_base;
        let init_val = if self.poison_witness_banks_when_empty && self.source.live == 0 {
            f(0xdead_beef)
        } else {
            F128::zero()
        };
        let mut bank_a = vec![init_val; bank_a_layout.fields];
        let mut bank_b = vec![init_val; bank_b_layout.fields];
        let mut fault = 0u32;

        for round in 0..total_rounds {
            // 1. Bind previous round r - 1 (exact §6 schedule).
            if round > 0 {
                let prev = round - 1;
                let prev_c = challenges[prev];
                if prev <= nu {
                    let args = CompactDictFoldArgs {
                        pub_tables: self.pub_tables.as_ptr().cast(),
                        meta: self.meta.as_ptr().cast(),
                        fold_state: self.fold_state.as_mut_ptr().cast(),
                        challenge: (&raw const prev_c).cast(),
                        fault: &raw mut fault,
                        round: prev as u32,
                        lane_bits: self.source.lane_bits,
                        record_bits: self.source.record_bits,
                        fold_jobs_at: self.fold_jobs_at,
                        fold_job_count: self.fold_job_count,
                        split_eq_at: self.split_eq_at,
                        split_eq_count: self.split_eq_count,
                        has_tile: self.has_tile,
                    };
                    // SAFETY: all fixture slices and pointers remain live for this host mirror call.
                    assert_eq!(unsafe { compact_port_dict_fold_host(&args) }, 0);
                } else if prev == nu + 1 {
                    let args = CompactMaterializeFold2Args {
                        source: self.source,
                        pub_tables: self.pub_tables.as_ptr().cast(),
                        meta: self.meta.as_ptr().cast(),
                        fold_state: self.fold_state.as_mut_ptr().cast(),
                        dst_bank: bank_a.as_mut_ptr().cast(),
                        c0: (&raw const challenges[nu]).cast(),
                        c1: (&raw const challenges[nu + 1]).cast(),
                        src_pushed_bank: null(),
                        fault: &raw mut fault,
                        dst_witness_stride: ba_w_stride as u64,
                        dst_pushed_base: ba_p_base as u64,
                        dst_pushed_stride: ba_p_stride as u64,
                        src_pushed_stride: 0,
                        fold_steps: 2,
                        cols_at: self.cols_at,
                        num_cols: self.num_cols,
                        witness_cols_at: self.witness_cols_at,
                        num_witness_cols: self.num_witness_cols,
                        pushed_cols_at: self.pushed_cols_at,
                        num_pushed_cols: self.num_pushed_cols,
                        split_eq_at: self.split_eq_at,
                        split_eq_count: self.split_eq_count,
                        has_tile: self.has_tile,
                        word_lut_offset: self.word_lut_offset,
                        src_pushed_steps: 0,
                    };
                    // SAFETY: all fixture slices and pointers remain live for this host mirror call.
                    assert_eq!(unsafe { compact_port_materialize_fold2_host(&args) }, 0);
                } else {
                    let k = prev - nu;
                    let src_is_a = k.is_multiple_of(2);
                    let (src_ptr, dst_ptr, sw, dw, spb, sps, dpb, dps) = if src_is_a {
                        (
                            bank_a.as_ptr(),
                            bank_b.as_mut_ptr(),
                            ba_w_stride,
                            bb_w_stride,
                            ba_p_base,
                            ba_p_stride,
                            bb_p_base,
                            bb_p_stride,
                        )
                    } else {
                        (
                            bank_b.as_ptr(),
                            bank_a.as_mut_ptr(),
                            bb_w_stride,
                            ba_w_stride,
                            bb_p_base,
                            bb_p_stride,
                            ba_p_base,
                            ba_p_stride,
                        )
                    };
                    let args = CompactPingPongBindArgs {
                        pub_tables: self.pub_tables.as_ptr().cast(),
                        meta: self.meta.as_ptr().cast(),
                        fold_state: self.fold_state.as_mut_ptr().cast(),
                        src_bank: src_ptr.cast(),
                        dst_bank: dst_ptr.cast(),
                        challenge: (&raw const prev_c).cast(),
                        fault: &raw mut fault,
                        src_witness_stride: sw as u64,
                        dst_witness_stride: dw as u64,
                        src_pushed_base: spb as u64,
                        src_pushed_stride: sps as u64,
                        dst_pushed_base: dpb as u64,
                        dst_pushed_stride: dps as u64,
                        record_round: k as u32,
                        record_bits: self.source.record_bits,
                        live: self.source.live,
                        cols_at: self.cols_at,
                        num_cols: self.num_cols,
                        witness_cols_at: self.witness_cols_at,
                        num_witness_cols: self.num_witness_cols,
                        num_pushed_cols: self.num_pushed_cols,
                        split_eq_at: self.split_eq_at,
                        split_eq_count: self.split_eq_count,
                        has_tile: self.has_tile,
                        reserved: 0,
                    };
                    // SAFETY: all fixture slices and pointers remain live for this host mirror call.
                    assert_eq!(unsafe { compact_port_pingpong_bind_host(&args) }, 0);
                }
                assert_eq!(fault, 0, "unexpected fault binding round {prev}");
                oracle.bind(prev_c);
            }

            // 2. Active members for `round`.
            let active: Vec<CompactMemberProg> = self
                .member_progs
                .iter()
                .filter(|(off, _)| round >= *off)
                .map(|(_, prog)| *prog)
                .collect();
            let members_at = self.meta.len() as u32;
            for prog in &active {
                self.meta.extend_from_slice(&prog.to_words());
            }
            let max_width = active.iter().map(|p| p.width).max().unwrap_or(1);
            let pairs = 1u64 << (total_rounds - 1 - round);
            let mut partials =
                vec![F128::zero(); compact_partials_fields(active.len(), self.blocks as usize)];

            let (active_bank_ptr, bw, bpb, bps) = if round >= nu + 2 {
                let k = round - nu;
                if k.is_multiple_of(2) {
                    (bank_a.as_ptr().cast(), ba_w_stride, ba_p_base, ba_p_stride)
                } else {
                    (bank_b.as_ptr().cast(), bb_w_stride, bb_p_base, bb_p_stride)
                }
            } else {
                (null(), 0, 0, 0)
            };
            let record_c0 = if round == nu + 1 {
                (&raw const challenges[nu]).cast()
            } else {
                null()
            };
            let round_args = CompactFamilyRoundArgs {
                source: self.source,
                pub_tables: self.pub_tables.as_ptr().cast(),
                meta: self.meta.as_ptr().cast(),
                fold_state: self.fold_state.as_ptr().cast(),
                active_bank: active_bank_ptr,
                record_c0,
                partials: partials.as_mut_ptr().cast(),
                fault: &raw mut fault,
                pairs,
                bank_witness_stride: bw as u64,
                bank_pushed_base: bpb as u64,
                bank_pushed_stride: bps as u64,
                round: round as u32,
                cols_at: self.cols_at,
                num_cols: self.num_cols,
                members_at,
                num_members: active.len() as u32,
                max_width,
                blocks: self.blocks,
                word_lut_offset: self.word_lut_offset,
                max_slots: 0,
                max_active_cols: 0,
            };
            // SAFETY: all fixture slices and pointers remain live for this host mirror call.
            assert_eq!(unsafe { compact_port_family_round_host(&round_args) }, 0);
            assert_eq!(fault, 0, "unexpected fault at round {round}");

            let expected = oracle.round_samples(round);
            assert_eq!(expected.len(), active.len());
            for (mi, ((_, exp_samples), prog)) in expected.iter().zip(&active).enumerate() {
                let mut got = vec![F128::zero(); prog.width as usize];
                for b in 0..self.blocks as usize {
                    let row = &partials[(mi * self.blocks as usize + b) * COMPACT_PORT_STRIDE..];
                    for s in 0..prog.width as usize {
                        got[s] += row[s];
                    }
                    for (s, tail) in row[..COMPACT_PORT_STRIDE]
                        .iter()
                        .enumerate()
                        .skip(prog.width as usize)
                    {
                        assert_eq!(*tail, F128::zero(), "non-zero tail partial at s={s}");
                    }
                }
                assert_eq!(
                    &got, exp_samples,
                    "round {round} member {mi} sample mismatch"
                );
                // Verify interpolation matrix recovers exact evaluations.
                let mat = interpolation_matrix(prog.width as usize).expect("interp matrix");
                let mut coeffs = vec![F128::zero(); prog.width as usize];
                for k in 0..prog.width as usize {
                    for i in 0..prog.width as usize {
                        coeffs[k] += got[i] * mat[i * COMPACT_PORT_STRIDE + k];
                    }
                }
                let eval0 = coeffs[0];
                let eval1: F128 = coeffs.iter().copied().sum();
                assert_eq!(eval0, got[0]);
                if prog.width > 1 {
                    assert_eq!(eval1, got[1]);
                }
            }
            self.meta.truncate(members_at as usize);
        }

        // 3. Pending final bind at `Outputs` (exact §1.3 & §6 schedule for all m >= 0).
        if total_rounds > 0 {
            oracle.bind(challenges[total_rounds - 1]);
        }
        let (final_bank_ptr, fw, fpb, fps) = if m == 0 {
            if nu > 0 {
                let args = CompactDictFoldArgs {
                    pub_tables: self.pub_tables.as_ptr().cast(),
                    meta: self.meta.as_ptr().cast(),
                    fold_state: self.fold_state.as_mut_ptr().cast(),
                    challenge: (&raw const challenges[nu - 1]).cast(),
                    fault: &raw mut fault,
                    round: (nu - 1) as u32,
                    lane_bits: self.source.lane_bits,
                    record_bits: self.source.record_bits,
                    fold_jobs_at: self.fold_jobs_at,
                    fold_job_count: self.fold_job_count,
                    split_eq_at: self.split_eq_at,
                    split_eq_count: self.split_eq_count,
                    has_tile: self.has_tile,
                };
                // SAFETY: all fixture slices and pointers remain live for this host mirror call.
                assert_eq!(unsafe { compact_port_dict_fold_host(&args) }, 0);
            }
            let args = CompactMaterializeFold2Args {
                source: self.source,
                pub_tables: self.pub_tables.as_ptr().cast(),
                meta: self.meta.as_ptr().cast(),
                fold_state: self.fold_state.as_mut_ptr().cast(),
                dst_bank: bank_a.as_mut_ptr().cast(),
                c0: null(),
                c1: null(),
                src_pushed_bank: null(),
                fault: &raw mut fault,
                dst_witness_stride: ba_w_stride as u64,
                dst_pushed_base: ba_p_base as u64,
                dst_pushed_stride: ba_p_stride as u64,
                src_pushed_stride: 0,
                fold_steps: 0,
                cols_at: self.cols_at,
                num_cols: self.num_cols,
                witness_cols_at: self.witness_cols_at,
                num_witness_cols: self.num_witness_cols,
                pushed_cols_at: self.pushed_cols_at,
                num_pushed_cols: self.num_pushed_cols,
                split_eq_at: self.split_eq_at,
                split_eq_count: self.split_eq_count,
                has_tile: self.has_tile,
                word_lut_offset: self.word_lut_offset,
                src_pushed_steps: 0,
            };
            // SAFETY: all fixture slices and pointers remain live for this host mirror call.
            assert_eq!(unsafe { compact_port_materialize_fold2_host(&args) }, 0);
            (bank_a.as_ptr().cast(), ba_w_stride, ba_p_base, ba_p_stride)
        } else if m <= 2 {
            let args = CompactMaterializeFold2Args {
                source: self.source,
                pub_tables: self.pub_tables.as_ptr().cast(),
                meta: self.meta.as_ptr().cast(),
                fold_state: self.fold_state.as_mut_ptr().cast(),
                dst_bank: bank_a.as_mut_ptr().cast(),
                c0: (&raw const challenges[nu]).cast(),
                c1: if m == 2 {
                    (&raw const challenges[nu + 1]).cast()
                } else {
                    null()
                },
                src_pushed_bank: null(),
                fault: &raw mut fault,
                dst_witness_stride: ba_w_stride as u64,
                dst_pushed_base: ba_p_base as u64,
                dst_pushed_stride: ba_p_stride as u64,
                src_pushed_stride: 0,
                fold_steps: m as u32,
                cols_at: self.cols_at,
                num_cols: self.num_cols,
                witness_cols_at: self.witness_cols_at,
                num_witness_cols: self.num_witness_cols,
                pushed_cols_at: self.pushed_cols_at,
                num_pushed_cols: self.num_pushed_cols,
                split_eq_at: self.split_eq_at,
                split_eq_count: self.split_eq_count,
                has_tile: self.has_tile,
                word_lut_offset: self.word_lut_offset,
                src_pushed_steps: 0,
            };
            // SAFETY: all fixture slices and pointers remain live for this host mirror call.
            assert_eq!(unsafe { compact_port_materialize_fold2_host(&args) }, 0);
            (bank_a.as_ptr().cast(), ba_w_stride, ba_p_base, ba_p_stride)
        } else {
            let k = m - 1;
            let src_is_a = k.is_multiple_of(2);
            let (src_ptr, dst_ptr, sw, dw, spb, sps, dpb, dps) = if src_is_a {
                (
                    bank_a.as_ptr(),
                    bank_b.as_mut_ptr(),
                    ba_w_stride,
                    bb_w_stride,
                    ba_p_base,
                    ba_p_stride,
                    bb_p_base,
                    bb_p_stride,
                )
            } else {
                (
                    bank_b.as_ptr(),
                    bank_a.as_mut_ptr(),
                    bb_w_stride,
                    ba_w_stride,
                    bb_p_base,
                    bb_p_stride,
                    ba_p_base,
                    ba_p_stride,
                )
            };
            let args = CompactPingPongBindArgs {
                pub_tables: self.pub_tables.as_ptr().cast(),
                meta: self.meta.as_ptr().cast(),
                fold_state: self.fold_state.as_mut_ptr().cast(),
                src_bank: src_ptr.cast(),
                dst_bank: dst_ptr.cast(),
                challenge: (&raw const challenges[nu + k]).cast(),
                fault: &raw mut fault,
                src_witness_stride: sw as u64,
                dst_witness_stride: dw as u64,
                src_pushed_base: spb as u64,
                src_pushed_stride: sps as u64,
                dst_pushed_base: dpb as u64,
                dst_pushed_stride: dps as u64,
                record_round: k as u32,
                record_bits: self.source.record_bits,
                live: self.source.live,
                cols_at: self.cols_at,
                num_cols: self.num_cols,
                witness_cols_at: self.witness_cols_at,
                num_witness_cols: self.num_witness_cols,
                num_pushed_cols: self.num_pushed_cols,
                split_eq_at: self.split_eq_at,
                split_eq_count: self.split_eq_count,
                has_tile: self.has_tile,
                reserved: 0,
            };
            // SAFETY: all fixture slices and pointers remain live for this host mirror call.
            assert_eq!(unsafe { compact_port_pingpong_bind_host(&args) }, 0);
            if src_is_a {
                (bank_b.as_ptr().cast(), bb_w_stride, bb_p_base, bb_p_stride)
            } else {
                (bank_a.as_ptr().cast(), ba_w_stride, ba_p_base, ba_p_stride)
            }
        };
        assert_eq!(fault, 0, "unexpected fault during pending final bind");

        // 4. Sender endpoint.
        let mut out = vec![F128::zero(); self.num_fields as usize];
        let ep_args = CompactSenderEndpointArgs {
            pub_tables: self.pub_tables.as_ptr().cast(),
            meta: self.meta.as_ptr().cast(),
            fold_state: self.fold_state.as_ptr().cast(),
            final_bank: final_bank_ptr,
            out: out.as_mut_ptr().cast(),
            fault: &raw mut fault,
            bank_witness_stride: fw as u64,
            bank_pushed_base: fpb as u64,
            bank_pushed_stride: fps as u64,
            lane_bits: self.source.lane_bits,
            live: self.source.live,
            cols_at: self.cols_at,
            num_cols: self.num_cols,
            fields_at: self.fields_at,
            num_fields: self.num_fields,
        };
        // SAFETY: all fixture slices and pointers remain live for this host mirror call.
        assert_eq!(unsafe { compact_port_sender_endpoint_host(&ep_args) }, 0);
        assert_eq!(fault, 0, "unexpected fault at sender endpoint");
        assert_eq!(out, oracle.endpoint(endpoint_fields), "endpoint mismatch");
    }
}

fn init_fold_state(live: u32, num_split_eq: usize) -> Vec<F128> {
    let mut state = vec![F128::zero(); COMPACT_STATE_SPLIT_EQ_OFFSET as usize + num_split_eq];
    state[COMPACT_STATE_EQ_LANE_OFFSET as usize] = F128::one();
    state[COMPACT_STATE_TILE_B_OFFSET as usize] = if live > 0 { F128::one() } else { F128::zero() };
    state[COMPACT_STATE_TILE_META_OFFSET as usize] = F128::from_raw(u128::from(live));
    for id in 0..num_split_eq {
        state[COMPACT_STATE_SPLIT_EQ_OFFSET as usize + id] = F128::one();
    }
    state
}

// keep: (c) verifies all 8 factor classes (including 6-bit RAM chunks, non-zero lane_start,
// factorless ConstOne, MaskedEquality, Tile, Pushed, DictPtr, MultiPtr, Flag, Word),
// shift-and-XOR interpolation up to width 21, and multi-member fusion against §1.1 direct sum.
#[test]
fn all_eight_factor_classes_match_direct_sum() {
    let nu = 2usize;
    let m = 4usize;
    let live = 11usize; // odd partial occupancy with non-zero pointer tails and Tile boundary
    let lanes = 1usize << nu;
    let records = 1usize << m;
    let dom = 1usize << (nu + m);

    let r_bit: [F128; 6] = std::array::from_fn(|i| f(100 + i as u64));
    let (bit_weights, nibble_lut) = build_nibble_lut(&r_bit);
    let lift = NibbleLinearMap::new(&bit_weights);

    // Call4 source (3 ports, 4 words, flavour_base = 2, count = 2: Keccak Short Z2 layout).
    let mut headers = vec![0u32; 4 * live];
    let mut payload = vec![0u64; 16 * live];
    for g in 0..live {
        let cyc = (g as u32 * 13 + 5) & 0x3ff;
        let flav = 2u32 + (g as u32 & 1);
        headers[4 * g] = cyc | (flav << 26);
        headers[4 * g + 1] = (g as u32 * 7 + 3) & 0xfff; // base0 (6-bit chunks)
        headers[4 * g + 2] = (g as u32 * 19 + 11) & 0xfff;
        headers[4 * g + 3] = (g as u32 * 23 + 17) & 0xfff;
        for l in 0..4 {
            payload[16 * g + 12 + l] = 0x1020_3040_5060_7080u64
                .wrapping_mul((g * 4 + l + 1) as u64)
                ^ 0xa5a5_0000_0000_5a5au64;
        }
    }
    let prefix = MockPrefix::build(1, 3, nu, m, 900);

    let mut pub_tables = Vec::new();
    let mut meta = Vec::new();
    let mut fold_state = init_fold_state(live as u32, 1);
    let word_lut_offset = pub_tables.len() as u32;
    pub_tables.extend_from_slice(&nibble_lut);

    // SplitEq record point u[0..m] + pyramids.
    let u_point: Vec<F128> = (0..m).map(|i| f(200 + i as u64)).collect();
    let half = m / 2;
    let u_off = pub_tables.len() as u32;
    pub_tables.extend_from_slice(&u_point);
    let lo_pyr_off = pub_tables.len() as u32;
    pub_tables.extend_from_slice(&build_suffix_pyramid(&u_point[..half]));
    let hi_pyr_off = pub_tables.len() as u32;
    pub_tables.extend_from_slice(&build_suffix_pyramid(&u_point[half..]));
    let split_eq_at = meta.len() as u32;
    meta.extend_from_slice(
        &CompactSplitEqDesc {
            u_point_offset: u_off,
            reserved: 0,
        }
        .to_words(),
    );

    // ConstLane 0 (Mask words=3 on 0..2) and ConstLane 1 (zero-chunk constant pointer row on 1..2).
    let mask_lane_vals = [F128::one(), F128::one(), F128::one(), F128::zero()];
    let mask_state_off = fold_state.len() as u32;
    fold_state.extend_from_slice(&mask_lane_vals);
    let const_ptr_vals = [f(301), f(302)];
    let const_ptr_state_off = fold_state.len() as u32;
    fold_state.extend_from_slice(&const_ptr_vals);

    // MaskedEquality lane weights (0..2, masked to words = 3).
    let rho_lane = [f(310), f(311)];
    let mut meq_lane = eq_table(&rho_lane, None);
    meq_lane[3] = F128::zero();
    let meq_lane_off = fold_state.len() as u32;
    fold_state.extend_from_slice(&meq_lane);

    // DictPtr A: 6-bit RAM chunk (radix = 64, mask = 63, shift = 0, low = 0, Base(0)).
    let dict64: Vec<F128> = (0..64).map(|d| f(400 + d as u64)).collect();
    let dict64_off = pub_tables.len() as u32;
    pub_tables.extend_from_slice(&dict64);

    // DictPtr B: lane-varying single chunk with non-zero lane_start = 1, lane_end = 2 (width=2, radix=16).
    let dict_lane: Vec<F128> = (0..16 * 2).map(|i| f(500 + i as u64)).collect();
    let dict_lane_state_off = fold_state.len() as u32;
    fold_state.extend_from_slice(&dict_lane);

    // MultiPtr: 3 chunks on Base(1) (4 bits each, radix = 16, low = 0), const folded once into chunk 0.
    let multi_chunks_meta_at = meta.len() as u32;
    let mut multi_dicts = Vec::new();
    for c in 0..3usize {
        let d: Vec<F128> = (0..16).map(|v| f(600 + (c * 32 + v) as u64)).collect();
        let off = pub_tables.len() as u32;
        pub_tables.extend_from_slice(&d);
        meta.extend_from_slice(&CompactMultiChunk::new((c * 4) as u8, 15, false, off).to_words());
        multi_dicts.push(d);
    }
    let multi_tail = multi_dicts[0][0] + multi_dicts[1][0] + multi_dicts[2][0];
    let multi_tail_off = pub_tables.len() as u32;
    pub_tables.push(multi_tail);

    let fold_jobs = [
        CompactFoldJob {
            state_offset: mask_state_off,
            radix: 1,
            lane_start: 0,
            lane_end: 2,
        },
        CompactFoldJob {
            state_offset: const_ptr_state_off,
            radix: 1,
            lane_start: 1,
            lane_end: 2,
        },
        CompactFoldJob {
            state_offset: meq_lane_off,
            radix: 1,
            lane_start: 0,
            lane_end: 2,
        },
        CompactFoldJob {
            state_offset: dict_lane_state_off,
            radix: 16,
            lane_start: 1,
            lane_end: 2,
        },
    ];
    let fold_jobs_at = meta.len() as u32;
    for job in &fold_jobs {
        meta.extend_from_slice(&job.to_words());
    }

    // Columns (0..11):
    // 0: ConstOne
    // 1: ConstLane (Mask 0..2)
    // 2: ConstLane (constant pointer row 1..2)
    // 3: ConstLane (MaskedEquality lane weights 0..2)
    // 4: SplitEq (MaskedEquality using col 3)
    // 5: Tile
    // 6: Pushed (port 2, Out, 0..2) -> pushed_col 0
    // 7: DictPtr (Base(0), 6-bit radix=64, low=0) -> witness_col 0
    // 8: DictPtr (Cycle, shift=2, radix=16, lane 1..2) -> witness_col 1
    // 9: MultiPtr (Base(1), 3 chunks) -> witness_col 2
    // 10: Flag (local_flavour = 1) -> witness_col 3
    // 11: Word (Increment, 4 words, 0..2) -> witness_col 4
    let cols = [
        CompactColDesc {
            kind: CompactFactorClass::ConstOne as u32,
            lane_window: 0,
            bank_col: COMPACT_NONE,
            data_offset: COMPACT_NONE,
            aux1: 0,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::ConstLane as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 2, 0),
            bank_col: COMPACT_NONE,
            data_offset: mask_state_off,
            aux1: 0,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::ConstLane as u32,
            lane_window: CompactColDesc::pack_lane_window(1, 2, 0),
            bank_col: COMPACT_NONE,
            data_offset: const_ptr_state_off,
            aux1: 0,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::ConstLane as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 2, 0),
            bank_col: COMPACT_NONE,
            data_offset: meq_lane_off,
            aux1: 0,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::SplitEq as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 2, (half as u16) << 8),
            bank_col: COMPACT_NONE,
            data_offset: u_off,
            aux1: lo_pyr_off,
            aux2: hi_pyr_off,
            aux3: 3,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::Tile as u32,
            lane_window: 0,
            bank_col: COMPACT_NONE,
            data_offset: COMPACT_NONE,
            aux1: 0,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::Pushed as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 2, 2 | (1 << 8)),
            bank_col: 0,
            data_offset: COMPACT_NONE,
            aux1: 0,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::DictPtr as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 0, 1),
            bank_col: 0,
            data_offset: dict64_off,
            aux1: 63,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::DictPtr as u32,
            lane_window: CompactColDesc::pack_lane_window(1, 2, 2 << 8),
            bank_col: 1,
            data_offset: dict_lane_state_off,
            aux1: 15,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::MultiPtr as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 0, 2 | (3 << 8)),
            bank_col: 2,
            data_offset: multi_chunks_meta_at,
            aux1: multi_tail_off,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::Flag as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 0, 1),
            bank_col: 3,
            data_offset: COMPACT_NONE,
            aux1: 0,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
        CompactColDesc {
            kind: CompactFactorClass::Word as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 2, CompactWordKind::Increment as u16),
            bank_col: 4,
            data_offset: COMPACT_NONE,
            aux1: 4,
            aux2: 0,
            aux3: 0,
            reserved: 0,
        },
    ];
    let cols_at = meta.len() as u32;
    for c in &cols {
        meta.extend_from_slice(&c.to_words());
    }
    let witness_cols_at = meta.len() as u32;
    meta.extend_from_slice(&[7, 8, 9, 10, 11]);
    let pushed_cols_at = meta.len() as u32;
    meta.extend_from_slice(&[6]);

    // Build dense ground-truth tables from §1.1.
    let eq_rec = eq_table(&u_point, None);
    let mut dense = vec![vec![F128::zero(); dom]; cols.len()];
    for g in 0..records {
        for l in 0..lanes {
            let row = l + (g << nu);
            dense[0][row] = F128::one();
            dense[1][row] = mask_lane_vals[l];
            dense[2][row] = const_ptr_vals[l >> 1];
            dense[3][row] = meq_lane[l];
            dense[4][row] = meq_lane[l] * eq_rec[g];
            dense[5][row] = if g < live { F128::one() } else { F128::zero() };
            dense[6][row] = prefix.eval(2, true, l, g);
            if g < live {
                let cyc = headers[4 * g] & 0x3ff_ffff;
                let flav = (headers[4 * g] >> 26) - 2;
                let base0 = headers[4 * g + 1];
                let base1 = headers[4 * g + 2];
                dense[7][row] = dict64[(base0 & 63) as usize];
                dense[8][row] = dict_lane[((cyc >> 2) & 15) as usize * 2 + (l >> 1)];
                dense[9][row] = multi_dicts[0][(base1 & 15) as usize]
                    + multi_dicts[1][((base1 >> 4) & 15) as usize]
                    + multi_dicts[2][((base1 >> 8) & 15) as usize];
                dense[10][row] = if flav == 1 { F128::one() } else { F128::zero() };
                dense[11][row] = lift.evaluate(payload[16 * g + 12 + l]);
            } else {
                dense[7][row] = dict64[0];
                dense[8][row] = dict_lane[l >> 1];
                dense[9][row] = multi_tail;
                dense[10][row] = F128::zero();
                dense[11][row] = F128::zero();
            }
        }
    }

    // Two fused members:
    // Member 0 (offset = 0, width = 21 to exercise all 5 shift-and-XOR bits & cold slots >= 8!):
    //   c0 * T4*T5*T6*T7*T8*T9*T10*T11 * T7^3 * T9^3 * T5^3 * T11^3 (deg 20 -> width 21)
    //   + c1 * T0 * T1 * T2
    // Member 1 (offset = nu = 2, record-only, width = 5):
    //   c2 * (T7 + T9) * T5 * T10
    let c0 = f(801);
    let c1 = f(802);
    let c2 = f(803);
    let c0_off = pub_tables.len() as u32;
    pub_tables.push(c0);
    let c1_off = pub_tables.len() as u32;
    pub_tables.push(c1);
    let c2_off = pub_tables.len() as u32;
    pub_tables.push(c2);

    // Program 0 uses slots on both sides of the register-only limit.
    let ops0 = [
        CompactOp::encode(CompactOpcode::LoadCol, 15, 0, 0, 4),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 5),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 6),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 7),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 8),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 9),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 10),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 11),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 7),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 7),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 7),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 9),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 9),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 9),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 5),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 5),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 5),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 11),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 11),
        CompactOp::encode(CompactOpcode::MulCol, 15, 15, 0, 11),
        CompactOp::encode(CompactOpcode::MulConst, 23, 15, 0, c0_off),
        CompactOp::encode(CompactOpcode::LoadCol, 2, 0, 0, 0),
        CompactOp::encode(CompactOpcode::MulCol, 2, 2, 0, 1),
        CompactOp::encode(CompactOpcode::MulCol, 2, 2, 0, 2),
        CompactOp::encode(CompactOpcode::FmaConst, 23, 2, 0, c1_off),
    ];
    let ops0_at = meta.len() as u32;
    for op in &ops0 {
        meta.extend_from_slice(&op.to_words());
    }

    let ops1 = [
        CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 7),
        CompactOp::encode(CompactOpcode::AddCol, 0, 0, 0, 9),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 5),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 10),
        CompactOp::encode(CompactOpcode::MulConst, 0, 0, 0, c2_off),
    ];
    let ops1_at = meta.len() as u32;
    for op in &ops1 {
        meta.extend_from_slice(&op.to_words());
    }

    // Sender endpoint fields covering every factor class + affine lane constants.
    let mut ep_specs = Vec::new();
    let fields_at = meta.len() as u32;
    for col_idx in 0..cols.len() {
        let has_const = col_idx % 2 == 0;
        let const_offset = if has_const {
            let off = pub_tables.len() as u32;
            let vals: Vec<F128> = (0..lanes)
                .map(|l| f(900 + (col_idx * 8 + l) as u64))
                .collect();
            pub_tables.extend_from_slice(&vals);
            ep_specs.push((col_idx, Some(vals)));
            off
        } else {
            ep_specs.push((col_idx, None));
            COMPACT_NONE
        };
        meta.extend_from_slice(
            &CompactEndpointField {
                col_idx: col_idx as u32,
                const_offset,
            }
            .to_words(),
        );
    }

    let direct_members = vec![
        DirectMember {
            offset: 0,
            width: 21,
            terms: vec![
                (
                    c0,
                    vec![
                        4, 5, 6, 7, 8, 9, 10, 11, 7, 7, 7, 9, 9, 9, 5, 5, 5, 11, 11, 11,
                    ],
                ),
                (c1, vec![0, 1, 2]),
            ],
        },
        DirectMember {
            offset: nu,
            width: 5,
            terms: vec![(c2, vec![7, 5, 10]), (c2, vec![9, 5, 10])],
        },
    ];
    let mut oracle = DirectOracle::new(nu, m, dense, direct_members);
    let mut fixture = CompactFixture {
        source: PortSourceDesc {
            headers_or_keys: headers.as_ptr().cast(),
            words: payload.as_ptr(),
            prefix: prefix.fields.as_ptr().cast(),
            prefix_fields: prefix.fields.len() as u64,
            header_kind: PortHeaderKind::Call4 as u32,
            live: live as u32,
            capacity: records as u32,
            lane_bits: nu as u32,
            record_bits: m as u32,
            log_t: 10,
            address_bits: 13,
            ports: 3,
            flavour_base: 2,
            flavour_count: 2,
            prefix_slot: prefix.slot,
            word_stride: 16,
            word_offset: 12,
            word_count: 4,
            port_words: [4, 4, 4],
            reserved: 0,
        },
        pub_tables,
        meta,
        fold_state,
        cols_at,
        num_cols: cols.len() as u32,
        fold_jobs_at,
        fold_job_count: fold_jobs.len() as u32,
        split_eq_at,
        split_eq_count: 1,
        has_tile: 1,
        witness_cols_at,
        num_witness_cols: 5,
        pushed_cols_at,
        num_pushed_cols: 1,
        fields_at,
        num_fields: cols.len() as u32,
        word_lut_offset,
        member_progs: vec![
            (
                0,
                CompactMemberProg {
                    ops_at: ops0_at,
                    num_ops: ops0.len() as u32,
                    result_slot: 23,
                    width: 21,
                },
            ),
            (
                nu,
                CompactMemberProg {
                    ops_at: ops1_at,
                    num_ops: ops1.len() as u32,
                    result_slot: 0,
                    width: 5,
                },
            ),
        ],
        blocks: 3,
        poison_witness_banks_when_empty: false,
    };
    let challenges: Vec<F128> = (0..nu + m).map(|i| f(1200 + i as u64)).collect();
    fixture.verify_against_direct(&mut oracle, &ep_specs, &challenges);
}

// keep: (c) verifies every Call4 record decoder row (Keccak Sponge Z2 & scatter, Keccak Short Z2
// & scatter, Bigint 2-port & 3-port) against §1.1 direct sums across all rounds and endpoints.
#[test]
fn call4_decoder_rows_match_direct_sum() {
    struct Case {
        nu: usize,
        m: usize,
        live: usize,
        ports: u32,
        port_words: [u16; 3],
        flavour_base: u32,
        flavour_count: u32,
        word_stride: u32,
        word_offset: u32,
        word_count: u32,
        has_tile: bool,
    }
    let cases = [
        // Keccak Sponge Z2
        Case {
            nu: 5,
            m: 3,
            live: 5,
            ports: 2,
            port_words: [25, 17, 0],
            flavour_base: 0,
            flavour_count: 2,
            word_stride: 67,
            word_offset: 42,
            word_count: 25,
            has_tile: false,
        },
        // Keccak Sponge scatter
        Case {
            nu: 5,
            m: 3,
            live: 6,
            ports: 2,
            port_words: [25, 17, 0],
            flavour_base: 0,
            flavour_count: 2,
            word_stride: 25,
            word_offset: 0,
            word_count: 25,
            has_tile: false,
        },
        // Keccak Short Z2 (global calls 2..3 -> local 0..1)
        Case {
            nu: 2,
            m: 3,
            live: 5,
            ports: 3,
            port_words: [4, 4, 4],
            flavour_base: 2,
            flavour_count: 2,
            word_stride: 16,
            word_offset: 12,
            word_count: 4,
            has_tile: false,
        },
        // Keccak Short scatter (local 0..1)
        Case {
            nu: 2,
            m: 3,
            live: 7,
            ports: 3,
            port_words: [4, 4, 4],
            flavour_base: 0,
            flavour_count: 2,
            word_stride: 4,
            word_offset: 0,
            word_count: 4,
            has_tile: false,
        },
        // Bigint 3-port (nonzero flavour_base = 5)
        Case {
            nu: 2,
            m: 3,
            live: 5,
            ports: 3,
            port_words: [4, 4, 4],
            flavour_base: 5,
            flavour_count: 1,
            word_stride: 4,
            word_offset: 0,
            word_count: 4,
            has_tile: true,
        },
        // Bigint 2-port (nonzero flavour_base = 9)
        Case {
            nu: 2,
            m: 3,
            live: 3,
            ports: 2,
            port_words: [4, 4, 0],
            flavour_base: 9,
            flavour_count: 1,
            word_stride: 4,
            word_offset: 0,
            word_count: 4,
            has_tile: true,
        },
    ];

    for (ci, case) in cases.iter().enumerate() {
        let lanes = 1usize << case.nu;
        let records = 1usize << case.m;
        let dom = 1usize << (case.nu + case.m);
        let r_bit: [F128; 6] = std::array::from_fn(|i| f(2000 + (ci * 16 + i) as u64));
        let (bit_weights, nibble_lut) = build_nibble_lut(&r_bit);
        let lift = NibbleLinearMap::new(&bit_weights);

        let mut headers = vec![0u32; 4 * case.live];
        let mut words = vec![0u64; case.word_stride as usize * case.live];
        for g in 0..case.live {
            let cyc = (g as u32 * 5 + ci as u32 + 1) & 0xff;
            let local = (g as u32) % case.flavour_count;
            headers[4 * g] = cyc | ((case.flavour_base + local) << 26);
            headers[4 * g + 1] = (g as u32 * 3 + 1) & 0x3ff;
            headers[4 * g + 2] = if case.ports == 2 && case.flavour_count == 2 && local == 0 {
                0 // KeccakF: base1 == 0
            } else {
                (g as u32 * 7 + 2) & 0x3ff
            };
            if case.ports == 3 {
                headers[4 * g + 3] = (g as u32 * 11 + 3) & 0x3ff;
            }
            for w in 0..case.word_count as usize {
                words[g * case.word_stride as usize + case.word_offset as usize + w] =
                    0x0123_4567_89ab_cdefu64.wrapping_mul((g * 31 + w + ci + 1) as u64);
            }
        }

        let prefix = MockPrefix::build(0, case.ports as usize, case.nu, case.m, 3000 + ci as u64);
        let mut pub_tables = Vec::new();
        let mut meta = Vec::new();
        let fold_state = init_fold_state(case.live as u32, 0);
        let word_lut_offset = pub_tables.len() as u32;
        pub_tables.extend_from_slice(&nibble_lut);

        let dict: Vec<F128> = (0..64).map(|d| f(4000 + (ci * 64 + d) as u64)).collect();
        let dict_off = pub_tables.len() as u32;
        pub_tables.extend_from_slice(&dict);

        // Cols: 0 = DictPtr(Base(ports-1)), 1 = Word(Increment), 2 = Flag(0), 3 = Pushed(writer, Out), 4 = Tile/ConstOne
        let writer_port = (case.ports - 1) as u16;
        let cols = [
            CompactColDesc {
                kind: CompactFactorClass::DictPtr as u32,
                lane_window: CompactColDesc::pack_lane_window(0, 0, case.ports as u16),
                bank_col: 0,
                data_offset: dict_off,
                aux1: 63,
                aux2: 0,
                aux3: 0,
                reserved: 0,
            },
            CompactColDesc {
                kind: CompactFactorClass::Word as u32,
                lane_window: CompactColDesc::pack_lane_window(
                    0,
                    case.nu as u8,
                    CompactWordKind::Increment as u16,
                ),
                bank_col: 1,
                data_offset: COMPACT_NONE,
                aux1: case.word_count,
                aux2: 0,
                aux3: 0,
                reserved: 0,
            },
            CompactColDesc {
                kind: CompactFactorClass::Flag as u32,
                lane_window: CompactColDesc::pack_lane_window(0, 0, 0),
                bank_col: 2,
                data_offset: COMPACT_NONE,
                aux1: 0,
                aux2: 0,
                aux3: 0,
                reserved: 0,
            },
            CompactColDesc {
                kind: CompactFactorClass::Pushed as u32,
                lane_window: CompactColDesc::pack_lane_window(
                    0,
                    case.nu as u8,
                    writer_port | (1 << 8),
                ),
                bank_col: 0,
                data_offset: COMPACT_NONE,
                aux1: 0,
                aux2: 0,
                aux3: 0,
                reserved: 0,
            },
            CompactColDesc {
                kind: if case.has_tile {
                    CompactFactorClass::Tile as u32
                } else {
                    CompactFactorClass::ConstOne as u32
                },
                lane_window: 0,
                bank_col: COMPACT_NONE,
                data_offset: COMPACT_NONE,
                aux1: 0,
                aux2: 0,
                aux3: 0,
                reserved: 0,
            },
        ];
        let cols_at = meta.len() as u32;
        for c in &cols {
            meta.extend_from_slice(&c.to_words());
        }
        let witness_cols_at = meta.len() as u32;
        meta.extend_from_slice(&[0, 1, 2]);
        let pushed_cols_at = meta.len() as u32;
        meta.extend_from_slice(&[3]);

        let ops = [
            CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 0),
            CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 1),
            CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 3),
            CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 4),
            CompactOp::encode(CompactOpcode::LoadCol, 1, 0, 0, 2),
            CompactOp::encode(CompactOpcode::MulCol, 1, 1, 0, 0),
            CompactOp::encode(CompactOpcode::Add, 0, 0, 1, 0),
        ];
        let ops_at = meta.len() as u32;
        for op in &ops {
            meta.extend_from_slice(&op.to_words());
        }

        let fields_at = meta.len() as u32;
        let mut ep_specs = Vec::new();
        for col_idx in 0..cols.len() {
            meta.extend_from_slice(
                &CompactEndpointField {
                    col_idx: col_idx as u32,
                    const_offset: COMPACT_NONE,
                }
                .to_words(),
            );
            ep_specs.push((col_idx, None));
        }

        let mut dense = vec![vec![F128::zero(); dom]; cols.len()];
        for g in 0..records {
            for l in 0..lanes {
                let row = l + (g << case.nu);
                dense[3][row] = prefix.eval(writer_port as usize, true, l, g);
                dense[4][row] = if case.has_tile {
                    if g < case.live {
                        F128::one()
                    } else {
                        F128::zero()
                    }
                } else {
                    F128::one()
                };
                if g < case.live {
                    let local = (headers[4 * g] >> 26) - case.flavour_base;
                    let base = headers[4 * g + case.ports as usize];
                    dense[0][row] = dict[(base & 63) as usize];
                    dense[1][row] = if l < case.word_count as usize {
                        lift.evaluate(
                            words[g * case.word_stride as usize + case.word_offset as usize + l],
                        )
                    } else {
                        F128::zero()
                    };
                    dense[2][row] = if local == 0 {
                        F128::one()
                    } else {
                        F128::zero()
                    };
                } else {
                    dense[0][row] = dict[0];
                }
            }
        }
        let mut oracle = DirectOracle::new(
            case.nu,
            case.m,
            dense,
            vec![DirectMember {
                offset: 0,
                width: 5,
                terms: vec![(F128::one(), vec![0, 1, 3, 4]), (F128::one(), vec![2, 0])],
            }],
        );
        let mut fixture = CompactFixture {
            source: PortSourceDesc {
                headers_or_keys: headers.as_ptr().cast(),
                words: words.as_ptr(),
                prefix: prefix.fields.as_ptr().cast(),
                prefix_fields: prefix.fields.len() as u64,
                header_kind: PortHeaderKind::Call4 as u32,
                live: case.live as u32,
                capacity: records as u32,
                lane_bits: case.nu as u32,
                record_bits: case.m as u32,
                log_t: 9,
                address_bits: 12,
                ports: case.ports,
                flavour_base: case.flavour_base,
                flavour_count: case.flavour_count,
                prefix_slot: prefix.slot,
                word_stride: case.word_stride,
                word_offset: case.word_offset,
                word_count: case.word_count,
                port_words: case.port_words,
                reserved: 0,
            },
            pub_tables,
            meta,
            fold_state,
            cols_at,
            num_cols: cols.len() as u32,
            fold_jobs_at: 0,
            fold_job_count: 0,
            split_eq_at: 0,
            split_eq_count: 0,
            has_tile: u32::from(case.has_tile),
            witness_cols_at,
            num_witness_cols: 3,
            pushed_cols_at,
            num_pushed_cols: 1,
            fields_at,
            num_fields: cols.len() as u32,
            word_lut_offset,
            member_progs: vec![(
                0,
                CompactMemberProg {
                    ops_at,
                    num_ops: ops.len() as u32,
                    result_slot: 0,
                    width: 5,
                },
            )],
            blocks: 2,
            poison_witness_banks_when_empty: false,
        };
        let challenges: Vec<F128> = (0..case.nu + case.m)
            .map(|i| f(5000 + (ci * 16 + i) as u64))
            .collect();
        fixture.verify_against_direct(&mut oracle, &ep_specs, &challenges);
    }
}

// keep: (c) verifies StraddleLoad (Result(h) across all 15 non-discard pairs + 26-flag
// GroupFlags running prefix sum vs 325 literal pair terms) and StraddleStore (both Z2 stride-4
// and port_emit stride-2, Old + rd_pre Source + all 11 Delta(h) pairs + 11-flag GroupFlags).
#[test]
fn straddle_load_and_store_decoders_and_group_flags_match_direct_sum() {
    for (is_store, old_stride) in [(false, 2usize), (true, 4usize), (true, 2usize)] {
        let family = if is_store {
            StraddleFamily::StraddleStore
        } else {
            StraddleFamily::StraddleLoad
        };
        let pairs_cat = family.pairs();
        let num_flags = pairs_cat.len();
        let nu = 1usize;
        let m = 3usize;
        let live = 6usize;
        let lanes = 2usize;
        let records = 1usize << m;
        let dom = 1usize << (nu + m);

        let r_bit: [F128; 6] = std::array::from_fn(|i| f(6000 + (old_stride * 10 + i) as u64));
        let (bit_weights, nibble_lut) = build_nibble_lut(&r_bit);
        let lift = NibbleLinearMap::new(&bit_weights);

        let log_t = 8usize;
        let mut rd_pre = vec![0u64; 1 << log_t];
        for (c, slot) in rd_pre.iter_mut().enumerate() {
            // Non-zero upper bits above SH/SW widths to verify exact masking.
            *slot = 0xfeed_face_cafe_babeu64 ^ ((c as u64).wrapping_mul(0x0101_0101_0101_0101));
        }

        let mut keys = vec![0u64; live];
        let mut words = vec![0u64; old_stride * live];
        for g in 0..live {
            let cyc = (g * 17 + 3) as u64;
            let base0 = (g * 9 + 4) as u64;
            let pair_idx = (g * 5 + 1) % num_flags;
            keys[g] = cyc | (base0 << 32) | ((pair_idx as u64) << 57);
            words[g * old_stride] = 0x8123_4567_89ab_cde0u64.wrapping_mul(g as u64 + 1);
            words[g * old_stride + 1] = 0xfedc_ba98_7654_3210u64.wrapping_mul(g as u64 + 3);
        }

        let mut pub_tables = Vec::new();
        let mut meta = Vec::new();
        let fold_state = init_fold_state(live as u32, 1);
        let word_lut_offset = pub_tables.len() as u32;
        pub_tables.extend_from_slice(&nibble_lut);

        let u_point: Vec<F128> = (0..m).map(|i| f(6100 + i as u64)).collect();
        let half = m / 2;
        let u_off = pub_tables.len() as u32;
        pub_tables.extend_from_slice(&u_point);
        let lo_pyr_off = pub_tables.len() as u32;
        pub_tables.extend_from_slice(&build_suffix_pyramid(&u_point[..half]));
        let hi_pyr_off = pub_tables.len() as u32;
        pub_tables.extend_from_slice(&build_suffix_pyramid(&u_point[half..]));
        let split_eq_at = meta.len() as u32;
        meta.extend_from_slice(
            &CompactSplitEqDesc {
                u_point_offset: u_off,
                reserved: 0,
            }
            .to_words(),
        );

        // Columns:
        // 0: SplitEq
        // 1..=num_flags: Flag(0..num_flags)
        // num_flags + 1: Old (low = 1)
        // For Load: Result(h) for every non-discard pair h
        // For Store: Source (low = 0) + Delta(h) for every pair h
        let mut cols = Vec::new();
        let mut witness_col_indices = Vec::new();
        cols.push(CompactColDesc {
            kind: CompactFactorClass::SplitEq as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 0, (half as u16) << 8),
            bank_col: COMPACT_NONE,
            data_offset: u_off,
            aux1: lo_pyr_off,
            aux2: hi_pyr_off,
            aux3: COMPACT_NONE,
            reserved: 0,
        });
        let mut next_w = 0u32;
        for h in 0..num_flags {
            let ci = cols.len() as u32;
            cols.push(CompactColDesc {
                kind: CompactFactorClass::Flag as u32,
                lane_window: CompactColDesc::pack_lane_window(0, 0, h as u16),
                bank_col: next_w,
                data_offset: COMPACT_NONE,
                aux1: 0,
                aux2: 0,
                aux3: 0,
                reserved: 0,
            });
            witness_col_indices.push(ci);
            next_w += 1;
        }
        // Pack direct columns independently of the verifier's pair oracle below.
        let stride = 3 + num_flags * if is_store { 2 } else { 1 };
        let mut direct = Vec::with_capacity(stride * live);
        for (g, old) in words.chunks_exact(old_stride).enumerate() {
            let source = rd_pre[keys[g] as u32 as usize];
            direct.extend([old[0], old[1], source]);
            let pair_word = u128::from(old[0]) | (u128::from(old[1]) << 64);
            for pair in pairs_cat {
                let shift = 8 * pair.offset;
                let bits = 8 * pair.kind.width();
                let mask = (1u128 << bits) - 1;
                if is_store {
                    let d = (pair_word ^ (u128::from(source) << shift)) & (mask << shift);
                    direct.extend([d as u64, (d >> 64) as u64]);
                } else {
                    let value = (pair_word >> shift) & mask;
                    direct.push(match pair.kind {
                        AccessKind::LOAD2_X0 | AccessKind::LOAD4_X0 | AccessKind::LOAD8_X0 => 0,
                        AccessKind::LH | AccessKind::LW if value >> (bits - 1) != 0 => {
                            (value | !mask) as u64
                        }
                        _ => value as u64,
                    });
                }
            }
        }
        let mut word = |kind: CompactWordKind, first: usize, width: u32| {
            let ci = cols.len() as u32;
            cols.push(CompactColDesc {
                kind: CompactFactorClass::Word as u32,
                lane_window: CompactColDesc::pack_lane_window(
                    0,
                    (width - 1) as u8,
                    kind as u16 | ((first as u16) << 8),
                ),
                bank_col: next_w,
                data_offset: COMPACT_NONE,
                aux1: width,
                aux2: 0,
                aux3: 0,
                reserved: 0,
            });
            witness_col_indices.push(ci);
            next_w += 1;
            ci
        };
        let old_col = word(CompactWordKind::Increment, 0, 2);
        let source_col = if is_store {
            word(CompactWordKind::Increment, 2, 1)
        } else {
            COMPACT_NONE
        };
        let derived_word_cols: Vec<_> = (0..num_flags)
            .map(|h| {
                let ci = if is_store {
                    word(CompactWordKind::Delta, 3 + 2 * h, 2)
                } else {
                    word(CompactWordKind::Increment, 3 + h, 1)
                };
                (h, ci)
            })
            .collect();

        let cols_at = meta.len() as u32;
        for c in &cols {
            meta.extend_from_slice(&c.to_words());
        }
        let witness_cols_at = meta.len() as u32;
        meta.extend_from_slice(&witness_col_indices);

        // GroupFlags running prefix sum descriptor + coefficients Group(0..num_flags-1).
        let gf_coeffs: Vec<F128> = (0..num_flags - 1).map(|i| f(6300 + i as u64)).collect();
        let gf_coeffs_off = pub_tables.len() as u32;
        pub_tables.extend_from_slice(&gf_coeffs);
        let gf_desc_at = meta.len() as u32;
        meta.push(0); // eq_col = 0
        meta.push(gf_coeffs_off);
        for h in 0..num_flags {
            meta.push(1 + h as u32);
        }

        // Member 0 (offset = 0): eq * (old + sum_h flag_h * derived_h [+ source])
        let mut ops0 = vec![CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, old_col)];
        if is_store {
            ops0.push(CompactOp::encode(
                CompactOpcode::AddCol,
                0,
                0,
                0,
                source_col,
            ));
        }
        for &(h, wcol) in &derived_word_cols {
            ops0.push(CompactOp::encode(
                CompactOpcode::LoadCol,
                1,
                0,
                0,
                1 + h as u32,
            ));
            ops0.push(CompactOp::encode(CompactOpcode::MulCol, 1, 1, 0, wcol));
            ops0.push(CompactOp::encode(CompactOpcode::Add, 0, 0, 1, 0));
        }
        ops0.push(CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 0));
        let ops0_at = meta.len() as u32;
        for op in &ops0 {
            meta.extend_from_slice(&op.to_words());
        }

        // Member 1 (offset = nu = 1, record-only): GroupFlags via OP_GROUP_FLAGS_PREFIX!
        let ops1 = [CompactOp::encode(
            CompactOpcode::GroupFlagsPrefix,
            0,
            0,
            num_flags as u8,
            gf_desc_at,
        )];
        let ops1_at = meta.len() as u32;
        for op in &ops1 {
            meta.extend_from_slice(&op.to_words());
        }

        // Direct ground-truth tables using verifier's `result_word` and `delta_words`.
        let eq_rec = eq_table(&u_point, None);
        let mut dense = vec![vec![F128::zero(); dom]; cols.len()];
        for g in 0..records {
            for l in 0..lanes {
                let row = l + (g << nu);
                dense[0][row] = eq_rec[g];
                if g < live {
                    let cyc = (keys[g] & 0xffff_ffff) as usize;
                    let pair_idx = (keys[g] >> 57) as usize;
                    dense[1 + pair_idx][row] = F128::one();
                    let old = [words[g * old_stride], words[g * old_stride + 1]];
                    dense[old_col as usize][row] = lift.evaluate(old[l]);
                    if is_store {
                        dense[source_col as usize][row] = lift.evaluate(rd_pre[cyc]);
                        for &(h, wcol) in &derived_word_cols {
                            let d = delta_words(pairs_cat[h], old, rd_pre[cyc]);
                            dense[wcol as usize][row] = lift.evaluate(d[l]);
                        }
                    } else {
                        for &(h, wcol) in &derived_word_cols {
                            let r = result_word(pairs_cat[h], old);
                            dense[wcol as usize][row] = lift.evaluate(r);
                        }
                    }
                }
            }
        }

        // Literal 325-term (Load) / 55-term (Store) expansion for GroupFlags direct oracle.
        let mut gf_terms = Vec::with_capacity(num_flags * (num_flags - 1) / 2);
        for i in 1..num_flags {
            for j in 0..i {
                gf_terms.push((gf_coeffs[i - 1], vec![0, 1 + i, 1 + j]));
            }
        }
        let mut m0_terms = vec![(F128::one(), vec![0, old_col as usize])];
        if is_store {
            m0_terms.push((F128::one(), vec![0, source_col as usize]));
        }
        for &(h, wcol) in &derived_word_cols {
            m0_terms.push((F128::one(), vec![0, 1 + h, wcol as usize]));
        }

        let fields_at = meta.len() as u32;
        let mut ep_specs = Vec::new();
        for ci in 0..cols.len() {
            meta.extend_from_slice(
                &CompactEndpointField {
                    col_idx: ci as u32,
                    const_offset: COMPACT_NONE,
                }
                .to_words(),
            );
            ep_specs.push((ci, None));
        }

        let mut oracle = DirectOracle::new(
            nu,
            m,
            dense,
            vec![
                DirectMember {
                    offset: 0,
                    width: 4,
                    terms: m0_terms,
                },
                DirectMember {
                    offset: nu,
                    width: 4,
                    terms: gf_terms,
                },
            ],
        );
        let mut fixture = CompactFixture {
            source: PortSourceDesc {
                headers_or_keys: keys.as_ptr().cast(),
                words: direct.as_ptr(),
                prefix: null(),
                prefix_fields: 0,
                header_kind: PortHeaderKind::Key64 as u32,
                live: live as u32,
                capacity: records as u32,
                lane_bits: nu as u32,
                record_bits: m as u32,
                log_t: log_t as u32,
                address_bits: 12,
                ports: 1,
                flavour_base: 0,
                flavour_count: num_flags as u32,
                prefix_slot: 0,
                word_stride: stride as u32,
                word_offset: 0,
                word_count: stride as u32,
                port_words: [2, 0, 0],
                reserved: 0,
            },
            pub_tables,
            meta,
            fold_state,
            cols_at,
            num_cols: cols.len() as u32,
            fold_jobs_at: 0,
            fold_job_count: 0,
            split_eq_at,
            split_eq_count: 1,
            has_tile: 0,
            witness_cols_at,
            num_witness_cols: next_w,
            pushed_cols_at: 0,
            num_pushed_cols: 0,
            fields_at,
            num_fields: cols.len() as u32,
            word_lut_offset,
            member_progs: vec![
                (
                    0,
                    CompactMemberProg {
                        ops_at: ops0_at,
                        num_ops: ops0.len() as u32,
                        result_slot: 0,
                        width: 4,
                    },
                ),
                (
                    nu,
                    CompactMemberProg {
                        ops_at: ops1_at,
                        num_ops: ops1.len() as u32,
                        result_slot: 0,
                        width: 4,
                    },
                ),
            ],
            blocks: 2,
            poison_witness_banks_when_empty: false,
        };
        let challenges: Vec<F128> = (0..nu + m).map(|i| f(6500 + i as u64)).collect();
        fixture.verify_against_direct(&mut oracle, &ep_specs, &challenges);
    }
}

// keep: (c) restricted equality and trace windows at m=0..4, nu=0..3, live == 0 (null headers +
// poisoned witness banks verifying bank-0 is never read while Pushed still evaluates its full cube),
// partial live, full live == 2^m, and the pending final bind at Outputs.
#[test]
fn small_cubes_empty_live_and_pending_final_bind_match_direct_sum() {
    for nu in [0usize, 1usize, 2usize] {
        for m in [0usize, 1, 2, 3] {
            let max_rec = 1usize << m;
            let mut lives = vec![0usize, max_rec];
            if max_rec >= 2 {
                lives.push(1);
            }
            if max_rec >= 4 {
                lives.push(3);
            }
            if max_rec >= 8 {
                lives.push(5);
            }
            for live in lives {
                let lanes = 1usize << nu;
                let dom = 1usize << (nu + m);
                let mut headers = vec![0u32; 4 * live];
                for g in 0..live {
                    headers[4 * g] = g as u32 * 3 + 1;
                    headers[4 * g + 1] = (g as u32 * 5 + 2) & 0x3f;
                    headers[4 * g + 2] = (g as u32 * 7 + 4) & 0x3f;
                }
                let prefix =
                    MockPrefix::build(0, 2, nu, m, 7000 + (nu * 100 + m * 10 + live) as u64);
                let mut pub_tables = Vec::new();
                let mut meta = Vec::new();
                let mut fold_state = init_fold_state(live as u32, usize::from(m >= 1));

                let mut split_eq_at = 0u32;
                let mut u_point = Vec::new();
                let (mut u_off, mut lo_pyr_off, mut hi_pyr_off) = (0u32, 0u32, 0u32);
                if m >= 1 {
                    u_point = (0..m).map(|i| f(7100 + i as u64)).collect();
                    let half = m / 2;
                    u_off = pub_tables.len() as u32;
                    pub_tables.extend_from_slice(&u_point);
                    lo_pyr_off = pub_tables.len() as u32;
                    pub_tables.extend_from_slice(&build_suffix_pyramid(&u_point[..half]));
                    hi_pyr_off = pub_tables.len() as u32;
                    pub_tables.extend_from_slice(&build_suffix_pyramid(&u_point[half..]));
                    split_eq_at = meta.len() as u32;
                    meta.extend_from_slice(
                        &CompactSplitEqDesc {
                            u_point_offset: u_off,
                            reserved: 0,
                        }
                        .to_words(),
                    );
                }

                // Lane-varying DictPtr (radix=64, 0..nu) with non-zero tail!
                let dict: Vec<F128> = (0..64 * lanes).map(|i| f(7200 + i as u64)).collect();
                let (dict_off, fold_jobs_at, fold_job_count) = if nu > 0 {
                    let off = fold_state.len() as u32;
                    fold_state.extend_from_slice(&dict);
                    let at = meta.len() as u32;
                    meta.extend_from_slice(
                        &CompactFoldJob {
                            state_offset: off,
                            radix: 64,
                            lane_start: 0,
                            lane_end: nu as u32,
                        }
                        .to_words(),
                    );
                    (off, at, 1u32)
                } else {
                    let off = pub_tables.len() as u32;
                    pub_tables.extend_from_slice(&dict);
                    (off, 0, 0u32)
                };

                let mut weight = |bank_col, windows: &[(usize, usize, F128, &[F128])]| {
                    let at = meta.len() as u32;
                    for &(start, end, scale, point) in windows {
                        meta.extend([
                            start as u32,
                            end as u32,
                            pub_tables.len() as u32,
                            point.len() as u32,
                        ]);
                        pub_tables.push(scale);
                        pub_tables.extend_from_slice(point);
                    }
                    CompactColDesc {
                        kind: CompactFactorClass::RankWeight as u32,
                        lane_window: 0,
                        bank_col,
                        data_offset: at,
                        aux1: windows.len() as u32,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    }
                };
                let joint = weight(1, &[(0, live, F128::one(), &u_point)]);
                let mut trace = vec![F128::zero(); max_rec];
                let mut windows = Vec::new();
                let mut start = 0;
                while start < live {
                    let log = (live - start).ilog2() as usize;
                    let end = start + (1 << log);
                    let scale = f(7400 + start as u64);
                    let point = &u_point[..log];
                    windows.push((start, end, scale, point));
                    for (dst, eq) in trace[start..end].iter_mut().zip(eq_table(point, None)) {
                        *dst = scale * eq;
                    }
                    start = end;
                }
                let gather = weight(2, &windows);
                let cols = [
                    CompactColDesc {
                        kind: CompactFactorClass::DictPtr as u32,
                        lane_window: CompactColDesc::pack_lane_window(0, nu as u8, 1),
                        bank_col: 0,
                        data_offset: dict_off,
                        aux1: 63,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    },
                    CompactColDesc {
                        kind: CompactFactorClass::Pushed as u32,
                        lane_window: CompactColDesc::pack_lane_window(0, nu as u8, 1),
                        bank_col: 0,
                        data_offset: COMPACT_NONE,
                        aux1: 0,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    },
                    CompactColDesc {
                        kind: CompactFactorClass::Tile as u32,
                        lane_window: 0,
                        bank_col: COMPACT_NONE,
                        data_offset: COMPACT_NONE,
                        aux1: 0,
                        aux2: 0,
                        aux3: 0,
                        reserved: 0,
                    },
                    if m >= 1 {
                        CompactColDesc {
                            kind: CompactFactorClass::SplitEq as u32,
                            lane_window: CompactColDesc::pack_lane_window(
                                0,
                                0,
                                ((m / 2) as u16) << 8,
                            ),
                            bank_col: COMPACT_NONE,
                            data_offset: u_off,
                            aux1: lo_pyr_off,
                            aux2: hi_pyr_off,
                            aux3: COMPACT_NONE,
                            reserved: 0,
                        }
                    } else {
                        CompactColDesc {
                            kind: CompactFactorClass::ConstOne as u32,
                            lane_window: 0,
                            bank_col: COMPACT_NONE,
                            data_offset: COMPACT_NONE,
                            aux1: 0,
                            aux2: 0,
                            aux3: 0,
                            reserved: 0,
                        }
                    },
                    joint,
                    gather,
                ];
                let cols_at = meta.len() as u32;
                for c in &cols {
                    meta.extend_from_slice(&c.to_words());
                }
                let witness_cols_at = meta.len() as u32;
                meta.extend_from_slice(&[0, 4, 5]);
                let pushed_cols_at = meta.len() as u32;
                meta.extend_from_slice(&[1]);

                let ops = [
                    CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 0),
                    CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 1),
                    CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 3),
                    CompactOp::encode(CompactOpcode::LoadCol, 1, 0, 0, 2),
                    CompactOp::encode(CompactOpcode::MulCol, 1, 1, 0, 1),
                    CompactOp::encode(CompactOpcode::Add, 0, 0, 1, 0),
                    CompactOp::encode(CompactOpcode::AddCol, 0, 0, 0, 4),
                    CompactOp::encode(CompactOpcode::AddCol, 0, 0, 0, 5),
                ];
                let ops_at = meta.len() as u32;
                for op in &ops {
                    meta.extend_from_slice(&op.to_words());
                }

                let lane_consts: Vec<F128> = (0..lanes).map(|l| f(7900 + l as u64)).collect();
                let lc_off = pub_tables.len() as u32;
                pub_tables.extend_from_slice(&lane_consts);

                let fields_at = meta.len() as u32;
                let mut ep_specs = Vec::new();
                for ci in 0..cols.len() {
                    let c_off = if ci == 0 { lc_off } else { COMPACT_NONE };
                    meta.extend_from_slice(
                        &CompactEndpointField {
                            col_idx: ci as u32,
                            const_offset: c_off,
                        }
                        .to_words(),
                    );
                    ep_specs.push((
                        ci,
                        if ci == 0 {
                            Some(lane_consts.clone())
                        } else {
                            None
                        },
                    ));
                }

                let eq_rec = if m >= 1 {
                    eq_table(&u_point, None)
                } else {
                    vec![F128::one()]
                };
                let mut dense = vec![vec![F128::zero(); dom]; cols.len()];
                for g in 0..max_rec {
                    for l in 0..lanes {
                        let row = l + (g << nu);
                        let digit = if g < live {
                            (headers[4 * g + 1] & 63) as usize
                        } else {
                            0
                        };
                        dense[0][row] = dict[digit * lanes + l];
                        dense[1][row] = prefix.eval(1, false, l, g);
                        dense[2][row] = if g < live { F128::one() } else { F128::zero() };
                        dense[3][row] = eq_rec[g];
                        dense[4][row] = dense[2][row] * eq_rec[g];
                        dense[5][row] = trace[g];
                    }
                }
                let mut oracle = DirectOracle::new(
                    nu,
                    m,
                    dense,
                    vec![DirectMember {
                        offset: 0,
                        width: 4,
                        terms: vec![
                            (F128::one(), vec![0, 1, 3]),
                            (F128::one(), vec![2, 1]),
                            (F128::one(), vec![4]),
                            (F128::one(), vec![5]),
                        ],
                    }],
                );
                let mut fixture = CompactFixture {
                    source: PortSourceDesc {
                        headers_or_keys: if live == 0 {
                            null()
                        } else {
                            headers.as_ptr().cast()
                        },
                        words: null(),
                        prefix: prefix.fields.as_ptr().cast(),
                        prefix_fields: prefix.fields.len() as u64,
                        header_kind: PortHeaderKind::Call4 as u32,
                        live: live as u32,
                        capacity: max_rec as u32,
                        lane_bits: nu as u32,
                        record_bits: m as u32,
                        log_t: 6,
                        address_bits: 10,
                        ports: 2,
                        flavour_base: 0,
                        flavour_count: 1,
                        prefix_slot: prefix.slot,
                        word_stride: 0,
                        word_offset: 0,
                        word_count: 0,
                        port_words: [4, 4, 0],
                        reserved: 0,
                    },
                    pub_tables,
                    meta,
                    fold_state,
                    cols_at,
                    num_cols: cols.len() as u32,
                    fold_jobs_at,
                    fold_job_count,
                    split_eq_at,
                    split_eq_count: u32::from(m >= 1),
                    has_tile: 1,
                    witness_cols_at,
                    num_witness_cols: 3,
                    pushed_cols_at,
                    num_pushed_cols: 1,
                    fields_at,
                    num_fields: cols.len() as u32,
                    word_lut_offset: COMPACT_NONE,
                    member_progs: vec![(
                        0,
                        CompactMemberProg {
                            ops_at,
                            num_ops: ops.len() as u32,
                            result_slot: 0,
                            width: 4,
                        },
                    )],
                    blocks: 2,
                    poison_witness_banks_when_empty: true,
                };
                let challenges: Vec<F128> = (0..nu + m).map(|i| f(7600 + i as u64)).collect();
                fixture.verify_against_direct(&mut oracle, &ep_specs, &challenges);
            }
        }
    }
}

fn const_one_column() -> CompactColDesc {
    CompactColDesc {
        kind: CompactFactorClass::ConstOne as u32,
        lane_window: 0,
        bank_col: COMPACT_NONE,
        data_offset: COMPACT_NONE,
        aux1: 0,
        aux2: 0,
        aux3: 0,
        reserved: 0,
    }
}

// keep: (b) a bad field in warp one must reach the sender latch in warp zero.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn sender_rejects_bad_field_in_second_warp() -> Result<(), GpuError> {
    const FIELDS: usize = 33;
    let mut meta = const_one_column().to_words().to_vec();
    let fields_at = meta.len() as u32;
    let field = CompactEndpointField {
        col_idx: 0,
        const_offset: COMPACT_NONE,
    };
    meta.extend(field.to_words().repeat(FIELDS - 1));
    let last = meta.len();
    meta.extend(field.to_words());
    let state = init_fold_state(1, 0);
    let mut shape = Shape::new(16, 1, Vec::new());
    let meta_id = shape.table(meta.len(), 0..=0).expect("metadata");
    let state_id = shape.table(state.len(), 0..=0).expect("fold state");
    let out_id = shape.table(FIELDS, 0..=0).expect("sender output");
    let fault_id = shape.table(1, 0..=0).expect("fault latch");
    let ctx = Device::new(0, &shape)?.begin()?;
    let state = DeviceTable::from_host(&ctx, state_id, &state)?;
    for (last_col, latch, expected) in [(0, 0, F128::one()), (1, 1, F128::zero())] {
        meta[last] = last_col;
        let metadata = DeviceTable::from_host(&ctx, meta_id, &meta)?;
        let out = DeviceTable::from_host(&ctx, out_id, &[f(1); FIELDS])?;
        let fault = DeviceTable::from_host(&ctx, fault_id, &[0u32])?;
        let args = CompactSenderEndpointArgs {
            pub_tables: null(),
            meta: metadata.device(),
            fold_state: state.device(),
            final_bank: null(),
            out: out.device_mut(),
            fault: fault.device_mut().cast(),
            bank_witness_stride: 0,
            bank_pushed_base: 0,
            bank_pushed_stride: 0,
            lane_bits: 0,
            live: 1,
            cols_at: 0,
            num_cols: 1,
            fields_at,
            num_fields: FIELDS as u32,
        };
        let leases = [&metadata.lease, &state.lease, &out.lease, &fault.lease];
        ctx.launch_leases("compact sender", leases.into_iter(), |stream| {
            // SAFETY: all buffers stay leased through readback. ConstOne needs no bank or tables.
            unsafe { launch_compact_port_sender_endpoint(&args, stream) }
        })?;
        assert_eq!(fault.to_host()?, [latch]);
        assert_eq!(out.to_host()?, [expected; FIELDS]);
    }
    Ok(())
}

fn call_source(headers: &[u32], live: u32, cap: u32, record_bits: u32) -> PortSourceDesc {
    PortSourceDesc {
        headers_or_keys: headers.as_ptr().cast(),
        words: null(),
        prefix: null(),
        prefix_fields: 0,
        header_kind: PortHeaderKind::Call4 as u32,
        live,
        capacity: cap,
        lane_bits: 0,
        record_bits,
        log_t: 4,
        address_bits: 6,
        ports: 2,
        flavour_base: 2,
        flavour_count: 2,
        prefix_slot: 0,
        word_stride: 0,
        word_offset: 0,
        word_count: 0,
        port_words: [4, 4, 0],
        reserved: 0,
    }
}

fn test_round(meta: &[u32], state: &[F128], members_at: u32) -> CompactFamilyRoundArgs {
    CompactFamilyRoundArgs {
        source: call_source(&[], 0, 2, 1),
        pub_tables: null(),
        meta: meta.as_ptr().cast(),
        fold_state: state.as_ptr().cast(),
        active_bank: null(),
        record_c0: null(),
        partials: std::ptr::null_mut(),
        fault: std::ptr::null_mut(),
        pairs: 1,
        bank_witness_stride: 0,
        bank_pushed_base: 0,
        bank_pushed_stride: 0,
        round: 0,
        cols_at: 0,
        num_cols: 1,
        members_at,
        num_members: 1,
        max_width: 2,
        blocks: 1,
        word_lut_offset: COMPACT_NONE,
        max_slots: 0,
        max_active_cols: 0,
    }
}

// keep: (c) split groups share the full family's grid and backing rows.
#[test]
fn port_round_grid_respects_domain_scratch_and_device_limits() {
    use super::super::launch::round_blocks;
    use super::COMPACT_MAX_BLOCKS;

    let cap = compact_partials_fields(4, COMPACT_MAX_BLOCKS);
    assert_eq!(round_blocks(5, 4, cap, 0), Some(3));
    assert_eq!(round_blocks(4096, 4, cap, 0), Some(COMPACT_MAX_BLOCKS));
    assert_eq!(round_blocks(4096, 4, cap, 3), Some(12));
    let short = compact_partials_fields(4, 3) - 1;
    assert_eq!(round_blocks(4096, 4, short, 3), Some(2));
    assert_eq!(round_blocks(4096, 4, 0, 3), None);
}

// keep: (c) split launches skip inactive slots and stop on the first failure.
#[test]
fn mixed_record_widths_stop_on_error() {
    use super::super::projection::launch_record_groups;

    let args = CompactFamilyRoundArgs {
        num_members: 3,
        max_width: 20,
        ..test_round(&[], &[], 17)
    };
    let slots = [Some((0, 4)), None, Some((1, 20)), Some((2, 16))];
    let mut calls = Vec::new();
    let status = launch_record_groups(&args, &slots, |a| {
        calls.push((a.members_at, a.max_width));
        if calls.len() == 2 {
            7
        } else {
            0
        }
    })
    .expect("valid groups");
    assert_eq!((status, calls), (7, vec![(17, 4), (21, 20)]));
}

pub(in super::super) fn folded_program(
    tables: &[SymbolicPortTable],
    nodes: &[Node],
    terms: &[(F128, usize)],
    nonzero: bool,
) -> ScheduledMemberDag {
    let mut meta = Meta::default();
    for i in 0..tables.len() {
        let col = CompactColDesc {
            kind: CompactFactorClass::ConstLane as u32,
            data_offset: i as u32,
            ..const_one_column()
        };
        meta.extend(col.to_words());
    }
    let mut constants = vec![f(999)];
    let code = schedule_member_dag(nodes, terms, tables, &mut meta, &mut constants).expect("DAG");
    let members_at = meta.at().expect("offset");
    meta.extend(code.program(1).to_words());
    for seed in [71, 313] {
        let state: Vec<_> = tables
            .iter()
            .enumerate()
            .map(|(i, table)| match table.factor {
                SymbolicPortFactor::ConstOne => F128::one(),
                _ => f(seed + i as u64),
            })
            .collect();
        let mut values: Vec<F128> = Vec::new();
        for node in nodes {
            let v = match node {
                Node::Column(i) => state[*i],
                Node::Product2(i, j) => values[*i] * values[*j],
                Node::Product(cols) => cols.iter().map(|&i| values[i]).product(),
                Node::Sum(cols) => cols.iter().map(|&i| values[i]).sum(),
            };
            values.push(v);
        }
        let expected: F128 = terms.iter().map(|&(c, i)| c * values[i]).sum();
        if nonzero {
            assert!(!expected.is_zero());
        }
        let mut out = [f(1); COMPACT_PORT_STRIDE];
        let mut fault = 0;
        let args = CompactFamilyRoundArgs {
            num_cols: tables.len() as u32,
            pub_tables: constants.as_ptr().cast(),
            partials: out.as_mut_ptr().cast(),
            fault: &raw mut fault,
            ..test_round(&meta.words, &state, members_at)
        };
        // SAFETY: one pair, all columns backed by state, no live headers or bank reads.
        assert_eq!(unsafe { compact_port_family_round_host(&args) }, 0);
        assert_eq!((fault, out[0]), (0, expected));
    }
    code
}

// keep: (c) folded flag sums preserve the original products and share one selector across paths.
#[test]
fn folded_flag_products_match_original_terms() {
    let tables: Vec<_> = (0..49)
        .map(|i| SymbolicPortTable {
            column: None,
            slots: 0,
            lane_start: 0,
            lane_end: 0,
            records: i < 26,
            factor: if i < 26 {
                SymbolicPortFactor::Flag { flavour: i }
            } else {
                SymbolicPortFactor::ConstLane { values: vec![f(1)] }
            },
        })
        .collect();
    let mut nodes: Vec<_> = (0..tables.len()).map(Node::Column).collect();
    let mut access = Vec::new();
    // Each head path shares the mask, seven cycle digits and six head digits.
    for path in 40..47 {
        let common = nodes.len();
        nodes.push(Node::Product((26..40).chain([path]).collect()));
        for flag in 0..26 {
            access.push((f(3), nodes.len()));
            nodes.push(Node::Product2(flag, common));
        }
    }
    let code = folded_program(&tables, &nodes, &access, true);
    assert_eq!((code.product_count, code.num_ops), (16, 49));
    assert!(code.peak_slots <= 3);

    let start = nodes.len();
    nodes.push(Node::Product(vec![0, 26, 26]));
    nodes.push(Node::Product(vec![26, 1, 26]));
    nodes.push(Node::Sum(vec![0, 1]));
    nodes.push(Node::Product2(0, 1));
    let mut overflow = Vec::new();
    for i in 1..=23 {
        for flag in [0, i] {
            overflow.push((F128::one(), nodes.len()));
            nodes.push(Node::Product2(flag, 25 + i));
        }
    }
    let check = |terms: &[(F128, usize)], nz| folded_program(&tables, &nodes, terms, nz);
    assert_eq!(check(&overflow, true).product_count, 46);
    let a = (f(2), start);
    let b = (f(2), start + 1);
    let zero = (F128::zero(), start);
    let one = F128::one();
    let mixed = check(&[a, a, b, (f(3), start), zero], true);
    assert_eq!((mixed.product_count, mixed.num_ops), (6, 10));
    assert_eq!(mixed.peak_slots, 2);
    assert_eq!(check(&[zero], false).num_ops, 0);
    let cancel = check(&[a, a], false);
    assert_eq!((cancel.product_count, cancel.num_ops), (3, 5));
    assert_eq!(check(&[(one, 0), (one, 1)], true).num_ops, 2);
    assert_eq!(check(&[a, (f(3), start + 1)], true).product_count, 6);
    assert_eq!(check(&[a, b, (one, 26)], true).product_count, 6);
    assert_eq!(check(&[a, b, (one, start + 2)], true).product_count, 6);
    assert_eq!(check(&[(f(2), start + 3)], true).num_ops, 1);
}

// keep: (c) distributive factoring collapses carry heads and link-address recurrences.
#[test]
fn distributive_factoring_collapses_carry_heads_and_link_addr() {
    let tables: Vec<_> = (0..24)
        .map(|_| SymbolicPortTable {
            column: None,
            slots: 0,
            lane_start: 0,
            lane_end: 0,
            records: false,
            factor: SymbolicPortFactor::ConstLane { values: vec![f(1)] },
        })
        .collect();
    let mut nodes: Vec<_> = (0..tables.len()).map(Node::Column).collect();
    let mut write_terms = Vec::new();
    for top in [None, Some(19usize)] {
        for p in 0..7usize {
            let mut cols = vec![0usize, 3 + p];
            if let Some(t) = top {
                cols.push(t);
            }
            cols.extend(11..11 + p);
            let head = nodes.len();
            nodes.push(Node::Product(cols));
            let r5 = nodes.len();
            nodes.push(Node::Product2(1, head));
            write_terms.push((f(5), r5));
            let r4 = nodes.len();
            nodes.push(Node::Product2(2, head));
            write_terms.push((f(5) * f(7), r4));
        }
    }
    let write_code = folded_program(&tables, &nodes, &write_terms, true);
    assert!(write_code.product_count <= 20);
    assert!(write_code.peak_slots <= 4);

    let mut link_terms = Vec::new();
    for j in 0..8usize {
        for base in [j, 8 + j] {
            let mut cols = vec![base];
            cols.extend(16..16 + j);
            link_terms.push((F128::one(), nodes.len()));
            nodes.push(Node::Product(cols));
        }
    }
    let link_code = folded_program(&tables, &nodes, &link_terms, true);
    assert!(link_code.product_count <= 12);
    assert!(link_code.peak_slots <= 4);
}

// keep: (c) both CUDA tiles must reduce to the host and direct samples, including tails and faults.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn compact_round_tiles_match_host_and_direct_samples() -> Result<(), GpuError> {
    use super::launch_compact_port_family_round;

    const BANK_START: usize = 1 + 32 * 2;
    const KEYS: [(u8, u8); 6] = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)];
    const COLS: usize = KEYS.len();
    let mut meta = const_one_column().to_words().repeat(123);
    for (col, &(ptr_kind, shift)) in KEYS.iter().enumerate() {
        let aux0 = u16::from(ptr_kind) | (u16::from(shift) << 8);
        let desc = CompactColDesc {
            kind: CompactFactorClass::DictPtr as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 1, aux0),
            data_offset: 1,
            bank_col: col as u32,
            aux1: 31,
            ..const_one_column()
        };
        meta.extend(desc.to_words());
    }
    let op0 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadOne, 8, 0, 0, 0).to_words());
    let op1 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, 123).to_words());
    let op2 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, 124).to_words());
    meta.extend(CompactOp::encode(CompactOpcode::MulCol, 8, 8, 0, 125).to_words());
    let op3 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, 126).to_words());
    for i in [127, 128, 123] {
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, 8, 8, 0, i).to_words());
    }
    let members_at = meta.len();
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(members_at + 5 * 4, 0..=0).expect("programs");
    let hd = shape.table(32 * 4, 0..=0).expect("headers");
    let sd = shape
        .table(BANK_START + 48 + 24, 0..=0)
        .expect("state and banks");
    let capacity = compact_partials_fields(5, 3);
    let pd = shape.table(capacity, 0..=0).expect("rows");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    for widths in [&[1, 2, 3, 4][..], &[1, 2, 3, 5], &[1, 2, 3, 4, 2]] {
        meta.truncate(members_at);
        let mut members = Vec::new();
        for &width in widths {
            let (ops_at, num_ops, factors): (u32, u32, &[usize]) = match width {
                1 => (op0, 1, &[]),
                2 => (op1, 1, &[0]),
                3 => (op2, 2, &[1, 2]),
                4 => (op3, 3, &[3, 4, 5]),
                _ => (op3, 4, &[3, 4, 5, 0]),
            };
            let prog = CompactMemberProg {
                ops_at,
                num_ops,
                result_slot: 8,
                width,
            };
            meta.extend(prog.to_words());
            members.push(DirectMember {
                width: width as usize,
                offset: 0,
                terms: vec![(F128::one(), factors.to_vec())],
            });
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let len = compact_partials_fields(widths.len(), 3);
        for (m, live, bad) in (0..=5)
            .flat_map(|m| [(m, 0, false), (m, ((1usize << m) - 1).max(1), false)])
            .chain([(5, 31, true)])
        {
            let rows = 1usize << m;
            let mut headers = vec![0u32; 4 * rows];
            let bank_a = CompactBankLayout::bank_a(m, rows, COLS, 0).expect("A");
            let bank_b = CompactBankLayout::bank_b(m, rows, COLS, 0).expect("B");
            let mut state: Vec<_> = (0..BANK_START as u64).map(f).collect();
            state[0] = f(71);
            state.resize(BANK_START + bank_a.fields + bank_b.fields, f(999));
            let mut dense = vec![vec![F128::zero(); rows * 2]; COLS];
            for g in 0..rows {
                let cycle = g as u32;
                let base0 = (cycle * 7 + 1) & 31;
                let base1 = (cycle * 11 + 3) & 31;
                headers[4 * g] = (2 << 26) | cycle;
                headers[4 * g + 1] = base0;
                headers[4 * g + 2] = base1;
                let ptrs = [cycle, base0, base1];
                for (&(ptr_kind, shift), table) in KEYS.iter().zip(&mut dense) {
                    let digit = ((ptrs[usize::from(ptr_kind)] >> shift) & 31) as usize;
                    let at = if g < live { 1 + 2 * digit } else { 1 };
                    table[2 * g..2 * g + 2].copy_from_slice(&state[at..at + 2]);
                }
            }
            if bad {
                headers[4 * 29] |= 32;
            }
            let mut source = call_source(&headers, live as u32, rows as u32, m as u32);
            source.log_t = 5;
            source.lane_bits = 1;
            let records = DeviceTable::from_host(&ctx, hd, &headers)?;
            let mut oracle = DirectOracle::new(1, m, dense, members.clone());
            for round in 0..=m {
                let mut fault = 0;
                let mut host = vec![f(1); len];
                let (bank, stride) = if round.is_multiple_of(2) {
                    (BANK_START + bank_a.fields, bank_b.witness_stride)
                } else {
                    (BANK_START, bank_a.witness_stride)
                };
                if round >= 3 {
                    for (i, table) in oracle.tables.iter().enumerate() {
                        let at = bank + i * stride;
                        state[at..at + table.len()].copy_from_slice(table);
                    }
                }
                let mut args = CompactFamilyRoundArgs {
                    source,
                    round: round as u32,
                    pairs: (rows >> round) as u64,
                    blocks: 3,
                    num_cols: 129,
                    num_members: widths.len() as u32,
                    max_width: *widths.iter().max().expect("members"),
                    record_c0: state.as_ptr().cast(),
                    active_bank: state[bank..].as_ptr().cast(),
                    bank_witness_stride: stride as u64,
                    partials: host.as_mut_ptr().cast(),
                    fault: &raw mut fault,
                    ..test_round(&meta, &state, members_at as u32)
                };
                // SAFETY: state holds c0, the shared dictionary and both banks.
                assert_eq!(unsafe { compact_port_family_round_host(&args) }, 0);
                assert_eq!(fault, u32::from(bad));
                let data = DeviceTable::from_host(&ctx, sd, &state)?;
                let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
                let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
                args.source.headers_or_keys = records.device();
                args.meta = metadata.device();
                args.fold_state = data.device();
                args.record_c0 = data.device();
                args.active_bank = data.device().cast::<F128>().wrapping_add(bank).cast();
                args.partials = out.device_mut();
                args.fault = latch.device_mut().cast();
                let leases = [
                    &records.lease,
                    &metadata.lease,
                    &data.lease,
                    &out.lease,
                    &latch.lease,
                ];
                ctx.launch_leases("compact round", leases.into_iter(), |stream| {
                    // SAFETY: all input and output pointers refer to leased device tables.
                    unsafe { launch_compact_port_family_round(&args, stream) }
                })?;
                assert_eq!(latch.to_host()?, [fault]);
                let gpu = out.to_host()?;
                let narrow = round == 0 && widths.len() <= 4 && args.max_width <= 4;
                if !bad && narrow {
                    assert_eq!(gpu, host);
                } else if !bad && round == 0 && m >= 2 && live > 1 {
                    assert_ne!(gpu, host);
                }
                for (mi, expected) in oracle.round_samples(round) {
                    for partials in [&gpu, &host] {
                        let blocks = partials.as_chunks::<COMPACT_PORT_STRIDE>().0;
                        let rows = &blocks[3 * mi..3 * mi + 3];
                        if bad {
                            assert!(rows[2].iter().all(Zero::is_zero));
                            continue;
                        }
                        for row in rows {
                            assert!(row[expected.len()..].iter().all(Zero::is_zero));
                        }
                        for (s, &value) in expected.iter().enumerate() {
                            assert_eq!(rows[0][s] + rows[1][s] + rows[2][s], value);
                        }
                    }
                }
                if bad {
                    break;
                }
                let challenge = f(70 + round as u64);
                oracle.bind(challenge);
                if round == 0 {
                    for pair in state[1..BANK_START].as_chunks_mut::<2>().0 {
                        let delta = pair[0] + pair[1];
                        pair[0] += challenge * delta;
                    }
                }
            }
        }
    }
    Ok(())
}

// keep: (c) sixteen-pair lane passes must preserve the original block stripes and sample order.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn compact_lane_round_preserves_block_partials() -> Result<(), GpuError> {
    use super::{
        launch_compact_port_family_round, meta_words, COMPACT_FLAG_SKIP_SAMPLE_ONE,
        COMPACT_LANE_DEP_COLS_SHIFT, COMPACT_STAGE_OPS, COMPACT_STAGE_PAIRS,
        COMPACT_VARY_COLS_SHIFT,
    };

    const LIVE: usize = 193;
    let mut headers = vec![0u32; LIVE * 4];
    for (g, row) in headers.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        row[0] = (2 << 26) | g as u32;
    }
    let state: Vec<_> = (0..LIVE as u64 * 32).map(f).collect();
    let widths = [5, 4, 3];
    let len = compact_partials_fields(widths.len(), 3);
    // Exceed the base staging budget by 20 ops so LaneHot16Pairs4W stages all three
    // members via its extra room while smaller tiles keep the third program global.
    let long_ops = COMPACT_STAGE_OPS + 20;
    let mut shape = Shape::new(16, 1, Vec::new());
    let hd = shape.table(headers.len(), 0..=0).expect("headers");
    let sd = shape.table(state.len(), 0..=0).expect("dictionary");
    let words = 48 * meta_words::<CompactColDesc>()
        + (3 + long_ops) * meta_words::<CompactOp>()
        + widths.len() * meta_words::<CompactMemberProg>();
    let md = shape.table(words, 0..=0).expect("meta");
    let pd = shape.table(len, 0..=0).expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let records = DeviceTable::from_host(&ctx, hd, &headers)?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    // Without packed bounds the full column layout fits only two wide warps.
    let tight = 0x2u32 | (2 << COMPACT_VARY_COLS_SHIFT) | (2 << COMPACT_LANE_DEP_COLS_SHIFT);
    let mut flag = const_one_column();
    flag.kind = CompactFactorClass::Flag as u32;
    for (bits, slot, cols, stripe) in [
        (5u8, 7, tight, 64),
        (4, 7, tight, 32),
        (3, 7, 0, 32),
        (2, 23, 0, 16),
        (5, 23, 0, 32),
        (5, 7, 0, 64), // Two wide warps cannot preserve this stripe.
        (2, 7, 1, 32), // One cached column forces checked evaluation.
    ] {
        let rows = COMPACT_STAGE_PAIRS >> (bits - 1);
        let mut source = call_source(&headers, LIVE as u32, rows as u32, rows.ilog2());
        source.headers_or_keys = records.device();
        source.log_t = 8;
        source.lane_bits = u32::from(bits);
        let mut meta = flag.to_words().repeat(47);
        let dict = CompactColDesc {
            kind: CompactFactorClass::DictPtr as u32,
            lane_window: CompactColDesc::pack_lane_window(0, bits, 0),
            data_offset: 0,
            aux1: 255,
            ..const_one_column()
        };
        meta.extend(dict.to_words());
        let short_ops_at = meta.len() as u32;
        meta.extend(CompactOp::encode(CompactOpcode::LoadCol, slot, 0, 0, 0).to_words());
        meta.extend(CompactOp::skip_if_col_zero(1, 0).to_words());
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, slot, slot, 0, 47).to_words());
        let long_ops_at = meta.len() as u32;
        let one = CompactOp::encode(CompactOpcode::LoadOne, slot, 0, 0, 0);
        meta.extend(one.to_words().repeat(long_ops - 2));
        meta.extend(CompactOp::encode(CompactOpcode::LoadCol, slot, 0, 0, 0).to_words());
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, slot, slot, 0, 47).to_words());
        let members_at = meta.len() as u32;
        let mut expected = vec![F128::zero(); len];
        for (mi, width) in widths.into_iter().enumerate() {
            let (ops_at, num_ops) = if mi == 2 {
                (long_ops_at, long_ops as u32)
            } else {
                (short_ops_at, 3)
            };
            let prog = CompactMemberProg {
                ops_at,
                num_ops,
                result_slot: u32::from(slot),
                width,
            };
            meta.extend(prog.to_words());
            let live = &state[..(LIVE << bits)];
            let samples = &[0u128, 2, 3, 4][..width as usize - 1];
            for (pair, &[lo, hi]) in live.as_chunks::<2>().0.iter().enumerate() {
                let row = (3 * mi + (pair / stripe) % 3) * COMPACT_PORT_STRIDE;
                for (s, &x) in samples.iter().enumerate() {
                    expected[row + s] += lo + F128::from_raw(x) * (lo + hi);
                }
            }
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
        let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
        let args = CompactFamilyRoundArgs {
            source,
            pairs: COMPACT_STAGE_PAIRS as u64,
            blocks: 3,
            num_cols: 48,
            num_members: widths.len() as u32,
            max_width: 5,
            max_slots: u32::from(slot) + 1,
            max_active_cols: COMPACT_FLAG_SKIP_SAMPLE_ONE | cols,
            meta: metadata.device(),
            fold_state: data.device(),
            partials: out.device_mut(),
            fault: latch.device_mut().cast(),
            ..test_round(&meta, &state, members_at)
        };
        let leases = [
            &records.lease,
            &metadata.lease,
            &data.lease,
            &out.lease,
            &latch.lease,
        ];
        ctx.launch_leases("compact lane round", leases.into_iter(), |stream| {
            // SAFETY: the dictionary, headers, programs and outputs stay leased through readback.
            unsafe { launch_compact_port_family_round(&args, stream) }
        })?;
        assert_eq!(latch.to_host()?, [0]);
        assert_eq!(out.to_host()?, expected, "{bits}/{slot}/{cols}");
    }
    Ok(())
}

// keep: (c) complete and oversized programs must preserve every block partial and padding slot.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn staged_port_round_preserves_block_partials() -> Result<(), GpuError> {
    use super::{
        compact_eval_width, launch_compact_port_family_round, COMPACT_FLAG_SKIP_SAMPLE_ONE,
        COMPACT_STAGE_OPS, COMPACT_STAGE_PAIRS,
    };

    const ROWS: usize = 2 * COMPACT_STAGE_PAIRS;
    const LIVE: usize = 193;
    const COLS: usize = 192;
    let mut headers = vec![0u32; LIVE * 4];
    let state = init_fold_state(LIVE as u32, 0);
    let flag = CompactColDesc {
        kind: CompactFactorClass::Flag as u32,
        ..const_one_column()
    }
    .to_words();
    let mut meta = flag.repeat(2);
    meta.extend(const_one_column().to_words().repeat(COLS - 3));
    meta.extend(flag);
    let wide_at = meta.len();
    let last = (COLS - 1) as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, last).to_words());
    for col in 2..last {
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, 8, 8, 0, col).to_words());
    }
    let one = CompactOp::encode(CompactOpcode::LoadOne, 8, 0, 0, 0);
    meta.extend(one.to_words().repeat(COMPACT_STAGE_OPS - 1));
    for col in [0, 1] {
        meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, col).to_words());
    }
    let members_at = meta.len();
    // The second program stays global. The first, third and fourth fill the staged buffer.
    let lengths = [1, COMPACT_STAGE_OPS + 1, COMPACT_STAGE_OPS - 2, 1];
    let programs = lengths.map(|n| (members_at - 2 * n, n));
    let capacity = compact_partials_fields(lengths.len() + 1, 3);
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape
        .table(members_at + 4 * (lengths.len() + 1), 0..=0)
        .expect("meta");
    let hd = shape.table(headers.len(), 0..=0).expect("headers");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let pd = shape.table(capacity, 0..=0).expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    // Only the marked odd record contributes. Its record-round polynomial is x.
    for (round, width, max_slots, max_active_cols, stripe, marker, members) in [
        (0, 4, 9, 2, 16, 39usize, 4),
        (1, 17, 24, COMPACT_FLAG_SKIP_SAMPLE_ONE, 4, 39, 4),
        (1, 16, 9, 1, 4, 39, 4), // Only one of the two referenced columns fits.
        // Pairs 3, 19 and 27 fall in successive stripes. The third spans both passes.
        (1, 20, 16, 191, 4, 7, 4),
        (1, 18, 16, 192, 2, 39, 4),
        (1, 21, 16, COMPACT_FLAG_SKIP_SAMPLE_ONE | 0xbf, 4, 55, 4),
        (1, 20, 16, 192, 2, 55, 4),
        (1, 17, 9, 1, 4, 55, 4),
        // The partial assignment changes at the full-width shared-memory boundary.
        (1, 32, 16, 192, 2, 39, 4),
        (1, 32, 16, 191, 4, 39, 4),
        // The fifth member fills the short record cache or misses its final column.
        (1, 20, 24, 192, 2, 39, 5),
        (1, 32, 24, COMPACT_FLAG_SKIP_SAMPLE_ONE | 0xbf, 2, 55, 5),
    ] {
        for (g, row) in headers.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            row[0] = (2 + u32::from(g != marker)) << 26;
        }
        let records = DeviceTable::from_host(&ctx, hd, &headers)?;
        let mut source = call_source(&headers, LIVE as u32, ROWS as u32, ROWS.ilog2());
        source.headers_or_keys = records.device();
        source.log_t = 8;
        source.lane_bits = 1;
        meta.truncate(members_at);
        let skip = max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE != 0;
        let len = compact_partials_fields(members, 3);
        let mut expected = vec![F128::zero(); len];
        let block = ((marker >> round) / stripe) % 3;
        let all = programs.into_iter().chain([(wide_at, COLS - 2)]);
        for (mi, (start, n)) in all.take(members).enumerate() {
            let prog = CompactMemberProg {
                ops_at: start as u32,
                num_ops: n as u32,
                result_slot: 8,
                width: if mi == 0 { width } else { 3 },
            };
            meta.extend(prog.to_words());
            for s in 0..compact_eval_width(prog.width, skip) {
                let x = s + u32::from(skip && s != 0);
                let value = if round == 0 {
                    F128::one()
                } else {
                    F128::from_raw(u128::from(x))
                };
                expected[(3 * mi + block) * COMPACT_PORT_STRIDE + s as usize] = value;
            }
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
        let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
        let args = CompactFamilyRoundArgs {
            source,
            round,
            pairs: (ROWS >> round) as u64,
            blocks: 3,
            num_cols: COLS as u32,
            num_members: members as u32,
            max_width: width,
            max_slots,
            max_active_cols,
            meta: metadata.device(),
            fold_state: data.device(),
            partials: out.device_mut(),
            fault: latch.device_mut().cast(),
            ..test_round(&meta, &state, members_at as u32)
        };
        let leases = [
            &records.lease,
            &metadata.lease,
            &data.lease,
            &out.lease,
            &latch.lease,
        ];
        ctx.launch_leases("staged port round", leases.into_iter(), |stream| {
            // SAFETY: the inputs, latch and partial rows are leased for this launch.
            unsafe { launch_compact_port_family_round(&args, stream) }
        })?;
        assert_eq!(latch.to_host()?, [0]);
        assert_eq!(
            out.to_host()?,
            expected,
            "{width}/{max_active_cols}/{marker}"
        );
    }
    Ok(())
}

// keep: (c) mixed-width record tiles must preserve per-block partials across exchange and fallback.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn mixed_widths_record_tiles_preserve_block_partials() -> Result<(), GpuError> {
    use super::{
        compact_eval_width, launch_compact_port_family_round, COMPACT_FLAG_SKIP_SAMPLE_ONE,
        COMPACT_STAGE_PAIRS,
    };

    const ROWS: usize = 2 * COMPACT_STAGE_PAIRS;
    const LIVE: usize = 193;
    const COLS: usize = 5;
    let mut headers = vec![0u32; LIVE * 4];
    for (g, row) in headers.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let active = !g.is_multiple_of(5) && g % 7 != 3;
        row[0] = ((2 + u32::from(!active)) << 26) | g as u32;
    }
    let mut state = init_fold_state(LIVE as u32, 0);
    let scale_off = state.len() as u32;
    let scales = [f(101), f(202), f(303), f(404)];
    state.extend_from_slice(&scales);

    let mut meta = CompactColDesc {
        kind: CompactFactorClass::Flag as u32,
        ..const_one_column()
    }
    .to_words()
    .to_vec();
    for mi in 0..4u32 {
        meta.extend(
            CompactColDesc {
                kind: CompactFactorClass::ConstLane as u32,
                lane_window: CompactColDesc::pack_lane_window(0, 1, 0),
                data_offset: scale_off + mi,
                ..const_one_column()
            }
            .to_words(),
        );
    }
    let mut prog_ops = [0u32; 4];
    for (mi, dst) in prog_ops.iter_mut().enumerate() {
        *dst = meta.len() as u32;
        meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 0).to_words());
        meta.extend(CompactOp::skip_if_col_zero(1, 0).to_words());
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 1 + mi as u32).to_words());
    }
    let members_at = meta.len();

    let cap = compact_partials_fields(4, 3);
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(members_at + 16, 0..=0).expect("meta");
    let hd = shape.table(headers.len(), 0..=0).expect("headers");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let pd = shape.table(cap, 0..=0).expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let records = DeviceTable::from_host(&ctx, hd, &headers)?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;

    let cases: [(&[u32], u32, u32, u32, usize); 11] = [
        (&[12, 4, 3, 14], 14, 16, 0, 4),
        (&[17, 5, 4, 16], 17, 16, COMPACT_FLAG_SKIP_SAMPLE_ONE, 4),
        (&[12, 6, 3, 14], 14, 16, 0, 4),
        (&[12, 4, 3, 14], 14, 16, 1, 4),
        (&[12, 4, 3, 14], 14, 8, 0, 8),
        (&[17, 5, 4, 16], 17, 8, COMPACT_FLAG_SKIP_SAMPLE_ONE, 8),
        (&[20, 4, 3, 14], 20, 8, 0, 4),
        (&[21, 5, 4, 16], 21, 8, COMPACT_FLAG_SKIP_SAMPLE_ONE, 4),
        (&[7, 6, 5, 4], 7, 8, 0, 8),
        (&[9, 7, 6, 5], 9, 8, COMPACT_FLAG_SKIP_SAMPLE_ONE, 8),
        (&[4, 3], 6, 8, 0, 8),
    ];
    for (widths, max_width, max_slots, max_active_cols, stripe) in cases {
        meta.truncate(members_at);
        let skip = (max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE) != 0;
        let len = compact_partials_fields(widths.len(), 3);
        let mut expected = vec![F128::zero(); len];
        for (mi, &width) in widths.iter().enumerate() {
            let prog = CompactMemberProg {
                ops_at: prog_ops[mi],
                num_ops: 3,
                result_slot: 0,
                width,
            };
            meta.extend(prog.to_words());
            let eval_w = compact_eval_width(width, skip);
            for pair in 0..LIVE.div_ceil(2) {
                let g0 = 2 * pair;
                let b0 = u64::from((headers[4 * g0] >> 26) == 2);
                let b1 = u64::from(g0 + 1 < LIVE && (headers[4 * (g0 + 1)] >> 26) == 2);
                let lo = F128::from_raw(u128::from(b0));
                let delta = F128::from_raw(u128::from(b0 ^ b1));
                let row = (3 * mi + (pair / stripe) % 3) * COMPACT_PORT_STRIDE;
                for s in 0..eval_w {
                    let x = s + u32::from(skip && s != 0);
                    let v = (lo + F128::from_raw(u128::from(x)) * delta) * scales[mi];
                    expected[row + s as usize] += v;
                }
            }
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
        let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
        let mut source = call_source(&headers, LIVE as u32, ROWS as u32, ROWS.ilog2());
        source.headers_or_keys = records.device();
        source.log_t = 8;
        source.lane_bits = 1;
        let args = CompactFamilyRoundArgs {
            source,
            round: 1,
            pairs: COMPACT_STAGE_PAIRS as u64,
            blocks: 3,
            num_cols: COLS as u32,
            num_members: widths.len() as u32,
            max_width,
            max_slots,
            max_active_cols,
            meta: metadata.device(),
            fold_state: data.device(),
            partials: out.device_mut(),
            fault: latch.device_mut().cast(),
            ..test_round(&meta, &state, members_at as u32)
        };
        let leases = [
            &records.lease,
            &metadata.lease,
            &data.lease,
            &out.lease,
            &latch.lease,
        ];
        ctx.launch_leases("mixed widths round", leases.into_iter(), |stream| {
            // SAFETY: all input and output tables stay leased through readback.
            unsafe { launch_compact_port_family_round(&args, stream) }
        })?;
        assert_eq!(latch.to_host()?, [0]);
        assert_eq!(out.to_host()?, expected, "{max_width}/{max_slots}/{stripe}");
    }
    Ok(())
}

// keep: (c) banked-zero tiles must match host on zero, skipped, group-prefix, tail and fault ops.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn banked_zero_tiles_match_host_and_reject_bad_ops() -> Result<(), GpuError> {
    use super::{launch_compact_port_family_round, COMPACT_FLAG_SKIP_SAMPLE_ONE};

    const RECORD_BITS: u32 = 6;
    const LIVE: u32 = 21;
    const WITNESS_STRIDE: usize = 16;
    const COLS: usize = 70;
    let u: [F128; 6] = [f(11), f(13), f(17), f(19), f(23), f(29)];
    let mut pub_tables = u.to_vec();
    let lo_pyr = pub_tables.len() as u32;
    pub_tables.extend(build_suffix_pyramid(&u[..3]));
    let hi_pyr = pub_tables.len() as u32;
    pub_tables.extend(build_suffix_pyramid(&u[3..6]));
    let const_off = pub_tables.len() as u32;
    pub_tables.push(f(37));
    let grp_coeff = pub_tables.len() as u32;
    pub_tables.push(f(41));

    let mut bank = vec![F128::zero(); 2 * WITNESS_STRIDE];
    for col in 0..2 {
        for row in 0..6 {
            bank[col * WITNESS_STRIDE + row] = f(500 + (col * 32 + row) as u64);
        }
    }
    let mut state = init_fold_state(LIVE, 0);
    state.resize(COMPACT_STATE_SPLIT_EQ_OFFSET as usize + 2, F128::zero());
    state[COMPACT_STATE_SPLIT_EQ_OFFSET as usize] = f(61);
    let const_lane_off = COMPACT_STATE_SPLIT_EQ_OFFSET + 1;
    state[const_lane_off as usize] = f(67);

    let mut meta = Vec::new();
    for bc in 0..2u32 {
        meta.extend(
            CompactColDesc {
                kind: CompactFactorClass::Flag as u32,
                bank_col: bc,
                ..const_one_column()
            }
            .to_words(),
        );
    }
    meta.extend(
        CompactColDesc {
            kind: CompactFactorClass::SplitEq as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 0, 3u16 << 8),
            data_offset: 1,
            aux1: lo_pyr,
            aux2: hi_pyr,
            aux3: COMPACT_NONE,
            ..const_one_column()
        }
        .to_words(),
    );
    meta.extend(
        CompactColDesc {
            kind: CompactFactorClass::ConstLane as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 1, 0),
            data_offset: const_lane_off,
            ..const_one_column()
        }
        .to_words(),
    );
    let pad_flag = CompactColDesc {
        kind: CompactFactorClass::Flag as u32,
        ..const_one_column()
    }
    .to_words();
    meta.extend(pad_flag.repeat(COLS - 4));
    let grp_payload = meta.len() as u32;
    meta.extend([2, grp_coeff, 0, 1]);
    let op_zero = meta.len() as u32;
    for op in [
        CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 0),
        CompactOp::encode(CompactOpcode::AddCol, 0, 0, 0, 1),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 2),
        CompactOp::encode(CompactOpcode::MulConst, 0, 0, 0, const_off),
        CompactOp::encode(CompactOpcode::FmaConst, 0, 0, 0, const_off),
        CompactOp::encode(CompactOpcode::LoadOne, 1, 0, 0, 0),
        CompactOp::encode(CompactOpcode::Add, 1, 1, 1, 0),
        CompactOp::encode(CompactOpcode::LoadOne, 2, 0, 0, 0),
        CompactOp::encode(CompactOpcode::Mul, 1, 2, 1, 0),
        CompactOp::skip_if_col_zero(1, 2),
        CompactOp::encode(CompactOpcode::Add, 0, 0, 1, 0),
    ] {
        meta.extend(op.to_words());
    }
    let op_skip = meta.len() as u32;
    for op in [
        CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 0),
        CompactOp::skip_if_col_zero(1, 0),
        CompactOp::encode(CompactOpcode::AddCol, 0, 0, 0, 3),
    ] {
        meta.extend(op.to_words());
    }
    let op_group = meta.len() as u32;
    meta.extend(
        CompactOp::encode(CompactOpcode::GroupFlagsPrefix, 0, 0, 2, grp_payload).to_words(),
    );
    let op_lin = meta.len() as u32;
    for op in [
        CompactOp::encode(CompactOpcode::LoadOne, 0, 0, 0, 0),
        CompactOp::encode(CompactOpcode::AddCol, 0, 0, 0, 0),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 2),
    ] {
        meta.extend(op.to_words());
    }
    let op_const = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 3).to_words());
    let op_bad = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadOne, 24, 0, 0, 0).to_words());
    let members_at = meta.len();

    let dummy_headers = [0u32; 4];
    let max_len = compact_partials_fields(9, 3);
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(members_at + 9 * 4, 0..=0).expect("meta");
    let hd = shape.table(dummy_headers.len(), 0..=0).expect("headers");
    let pub_id = shape.table(pub_tables.len(), 0..=0).expect("pub");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let bd = shape.table(bank.len(), 0..=0).expect("bank");
    let pd = shape.table(max_len, 0..=0).expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let records = DeviceTable::from_host(&ctx, hd, &dummy_headers)?;
    let pub_dev = DeviceTable::from_host(&ctx, pub_id, &pub_tables)?;
    let state_dev = DeviceTable::from_host(&ctx, sd, &state)?;
    let bank_dev = DeviceTable::from_host(&ctx, bd, &bank)?;
    let base = [
        (op_zero, 11u32),
        (op_skip, 3),
        (op_group, 1),
        (op_lin, 3),
        (op_const, 1),
    ];

    for (members, max_width, max_slots, flags, expect_bad) in [
        (5usize, 12u32, 8u32, 0u32, false),
        (9, 12, 16, 0, false),
        (5, 20, 8, 0, false),
        (5, 21, 8, COMPACT_FLAG_SKIP_SAMPLE_ONE, false),
        (5, 20, 16, 0, false),
        (5, 21, 16, COMPACT_FLAG_SKIP_SAMPLE_ONE, false),
        (5, 20, 16, 0, true),
    ] {
        meta.truncate(members_at);
        for mi in 0..members {
            let (ops_at, num_ops) = if expect_bad && mi == 4 {
                (op_bad, 1)
            } else {
                base[mi % base.len()]
            };
            let width = if mi == 0 { max_width } else { 4 };
            meta.extend(
                CompactMemberProg {
                    ops_at,
                    num_ops,
                    result_slot: 0,
                    width,
                }
                .to_words(),
            );
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let len = compact_partials_fields(members, 3);
        let mut source = call_source(&dummy_headers, LIVE, 1 << RECORD_BITS, RECORD_BITS);
        source.lane_bits = 1;
        let mut host = vec![f(1); len];
        let mut h_fault = 0u32;
        let mut args = CompactFamilyRoundArgs {
            source,
            pub_tables: pub_tables.as_ptr().cast(),
            active_bank: bank.as_ptr().cast(),
            bank_witness_stride: WITNESS_STRIDE as u64,
            round: 3,
            pairs: 8,
            blocks: 3,
            num_cols: COLS as u32,
            num_members: members as u32,
            max_width,
            max_slots,
            max_active_cols: flags | COLS as u32,
            partials: host.as_mut_ptr().cast(),
            fault: &raw mut h_fault,
            ..test_round(&meta, &state, members_at as u32)
        };
        // SAFETY: host fixture buffers stay live across the host mirror call.
        assert_eq!(unsafe { compact_port_family_round_host(&args) }, 0);
        assert_eq!(h_fault, u32::from(expect_bad));

        let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
        let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
        args.source.headers_or_keys = records.device();
        args.meta = metadata.device();
        args.pub_tables = pub_dev.device();
        args.fold_state = state_dev.device();
        args.active_bank = bank_dev.device();
        args.partials = out.device_mut();
        args.fault = latch.device_mut().cast();
        let leases = [
            &records.lease,
            &metadata.lease,
            &pub_dev.lease,
            &state_dev.lease,
            &bank_dev.lease,
            &out.lease,
            &latch.lease,
        ];
        ctx.launch_leases("banked zero round", leases.into_iter(), |stream| {
            // SAFETY: all input and output tables stay leased through readback.
            unsafe { launch_compact_port_family_round(&args, stream) }
        })?;
        assert_eq!(latch.to_host()?, [h_fault]);
        let gpu = out.to_host()?;
        if expect_bad {
            assert!(gpu.iter().all(Zero::is_zero));
            continue;
        }
        let g_rows = gpu.as_chunks::<COMPACT_PORT_STRIDE>().0;
        let h_rows = host.as_chunks::<COMPACT_PORT_STRIDE>().0;
        for mi in 0..members {
            for s in 0..COMPACT_PORT_STRIDE {
                let gs = g_rows[3 * mi][s] + g_rows[3 * mi + 1][s] + g_rows[3 * mi + 2][s];
                let hs = h_rows[3 * mi][s] + h_rows[3 * mi + 1][s] + h_rows[3 * mi + 2][s];
                assert_eq!(gs, hs, "{members}/{max_width}/{mi}/{s}");
            }
        }
    }
    Ok(())
}

// keep: (e) verifies fault latching and zeroed outputs on live > capacity, out-of-range cycle,
// out-of-range base + port_words, invalid flavour tag, out-of-bounds bytecode slot, off-diagonal
// materialization fold_steps, and destination bank stride overflow.
#[test]
fn malformed_sources_and_bytecode_latch_fault_and_zero_outputs() {
    let base_headers = [5u32 | (2u32 << 26), 10, 20, 0];
    let mut meta = Vec::new();
    let cols_at = meta.len() as u32;
    meta.extend_from_slice(&const_one_column().to_words());
    let good_ops_at = meta.len() as u32;
    meta.extend_from_slice(&CompactOp::encode(CompactOpcode::LoadOne, 0, 0, 0, 0).to_words());
    let bad_ops_at = meta.len() as u32;
    meta.extend_from_slice(&CompactOp::encode(CompactOpcode::LoadOne, 24, 0, 0, 0).to_words());
    let members_good_at = meta.len() as u32;
    meta.extend_from_slice(
        &CompactMemberProg {
            ops_at: good_ops_at,
            num_ops: 1,
            result_slot: 0,
            width: 2,
        }
        .to_words(),
    );
    let members_bad_at = meta.len() as u32;
    meta.extend_from_slice(
        &CompactMemberProg {
            ops_at: bad_ops_at,
            num_ops: 1,
            result_slot: 0,
            width: 2,
        }
        .to_words(),
    );
    let fold_state = init_fold_state(1, 0);
    let run = |headers: &[u32; 4], live: u32, cap: u32, members_at: u32| -> (u32, Vec<F128>) {
        let mut partials = vec![F128::one(); COMPACT_PORT_STRIDE];
        let mut fault = 0u32;
        let args = CompactFamilyRoundArgs {
            source: call_source(headers, live, cap, 2),
            partials: partials.as_mut_ptr().cast(),
            fault: &raw mut fault,
            pairs: 2,
            cols_at,
            ..test_round(&meta, &fold_state, members_at)
        };
        // SAFETY: all fixture slices and pointers remain live for this host mirror call.
        assert_eq!(unsafe { compact_port_family_round_host(&args) }, 0);
        (fault, partials)
    };

    // 1. live > capacity (even though live <= 2^m = 4).
    let (fault, partials) = run(&base_headers, 2, 1, members_good_at);
    assert_ne!(fault, 0);
    assert!(partials.iter().all(|v| v.is_zero()));

    // 2. cycle >= 2^{log_t} (16 >= 16).
    let bad_cycle = [16u32 | (2u32 << 26), 10, 20, 0];
    let (fault, partials) = run(&bad_cycle, 1, 4, members_good_at);
    assert_ne!(fault, 0);
    assert!(partials.iter().all(|v| v.is_zero()));

    // 3. base_p + port_words[p] > 2^{address_bits} (61 + 4 = 65 > 64).
    let bad_base = [5u32 | (2u32 << 26), 61, 20, 0];
    let (fault, partials) = run(&bad_base, 1, 4, members_good_at);
    assert_ne!(fault, 0);
    assert!(partials.iter().all(|v| v.is_zero()));

    // 4. flavour outside [flavour_base, flavour_base + flavour_count).
    let bad_flavour = [5u32 | (4u32 << 26), 10, 20, 0];
    let (fault, partials) = run(&bad_flavour, 1, 4, members_good_at);
    assert_ne!(fault, 0);
    assert!(partials.iter().all(|v| v.is_zero()));

    // 5. Out-of-bounds bytecode slot >= 24.
    let (fault, partials) = run(&base_headers, 1, 4, members_bad_at);
    assert_ne!(fault, 0);
    assert!(partials.iter().all(|v| v.is_zero()));

    // 6. Fault already latched zeros endpoint outputs.
    let ep_fields_at = meta.len() as u32;
    meta.extend_from_slice(
        &CompactEndpointField {
            col_idx: 0,
            const_offset: COMPACT_NONE,
        }
        .to_words(),
    );
    let mut ep_out = [F128::one()];
    let mut latched = 1u32;
    let ep_args = CompactSenderEndpointArgs {
        pub_tables: null(),
        meta: meta.as_ptr().cast(),
        fold_state: fold_state.as_ptr().cast(),
        final_bank: null(),
        out: ep_out.as_mut_ptr().cast(),
        fault: &raw mut latched,
        bank_witness_stride: 0,
        bank_pushed_base: 0,
        bank_pushed_stride: 0,
        lane_bits: 0,
        live: 1,
        cols_at,
        num_cols: 1,
        fields_at: ep_fields_at,
        num_fields: 1,
    };
    // SAFETY: all fixture slices and pointers remain live for this host mirror call.
    assert_eq!(unsafe { compact_port_sender_endpoint_host(&ep_args) }, 0);
    assert_eq!(ep_out[0], F128::zero());

    // 7. Off-diagonal fold_steps != min(record_bits, 2) rejected before launch, and
    // 8. destination stride smaller than witness_rows latches fault without writing dst_bank.
    let c = f(1);
    let headers5 = base_headers.repeat(5);
    let run_materialize = |live, cap, record_bits, fold_steps, dst_witness_stride| {
        let mut fault = 0u32;
        let mut bank = [F128::one(); 2];
        let mut state = init_fold_state(live, 0);
        let args = CompactMaterializeFold2Args {
            source: call_source(&headers5, live, cap, record_bits),
            pub_tables: null(),
            meta: meta.as_ptr().cast(),
            fold_state: state.as_mut_ptr().cast(),
            dst_bank: bank.as_mut_ptr().cast(),
            c0: (&raw const c).cast(),
            c1: (&raw const c).cast(),
            src_pushed_bank: null(),
            fault: &raw mut fault,
            dst_witness_stride,
            dst_pushed_base: 1,
            dst_pushed_stride: 1,
            src_pushed_stride: 0,
            fold_steps,
            cols_at,
            num_cols: 1,
            witness_cols_at: 0,
            num_witness_cols: 1,
            pushed_cols_at: 0,
            num_pushed_cols: 0,
            split_eq_at: 0,
            split_eq_count: 0,
            has_tile: 0,
            word_lut_offset: COMPACT_NONE,
            src_pushed_steps: 0,
        };
        // SAFETY: all fixture slices and pointers remain live for this host mirror call.
        let status = unsafe { compact_port_materialize_fold2_host(&args) };
        (status, fault, bank)
    };
    let (status, fault, bank) = run_materialize(2, 2, 1, 0, 1);
    assert_ne!(status, 0);
    assert_eq!(fault, 0);
    assert_eq!(bank, [F128::one(); 2]);
    assert_ne!(run_materialize(2, 4, 2, 1, 1).0, 0);

    let (status, fault, bank) = run_materialize(5, 8, 3, 2, 1);
    assert_eq!(status, 0);
    assert_ne!(fault, 0);
    assert_eq!(bank, [F128::one(); 2]);

    // 9. Ping-pong destination stride smaller than dst_live latches fault without writing dst_bank.
    let mut pp_fault = 0u32;
    let mut pp_state = init_fold_state(9, 0);
    let src_bank = [F128::one(); 4];
    let mut dst_bank = [F128::one(); 2];
    let pp_args = CompactPingPongBindArgs {
        pub_tables: null(),
        meta: meta.as_ptr().cast(),
        fold_state: pp_state.as_mut_ptr().cast(),
        src_bank: src_bank.as_ptr().cast(),
        dst_bank: dst_bank.as_mut_ptr().cast(),
        challenge: (&raw const c).cast(),
        fault: &raw mut pp_fault,
        src_witness_stride: 3,
        dst_witness_stride: 1,
        src_pushed_base: 3,
        src_pushed_stride: 1,
        dst_pushed_base: 1,
        dst_pushed_stride: 1,
        record_round: 2,
        record_bits: 4,
        live: 9,
        cols_at,
        num_cols: 1,
        witness_cols_at: 0,
        num_witness_cols: 1,
        num_pushed_cols: 0,
        split_eq_at: 0,
        split_eq_count: 0,
        has_tile: 0,
        reserved: 0,
    };
    // SAFETY: all fixture slices and pointers remain live for this host mirror call.
    assert_eq!(unsafe { compact_port_pingpong_bind_host(&pp_args) }, 0);
    assert_ne!(pp_fault, 0);
    assert_eq!(dst_bank, [F128::one(); 2]);
}

// keep: (c) skip-gated bytecode matches original terms across active, inactive, and folded gates.
#[test]
fn skip_if_col_zero_schedule_matches_original_terms() {
    let tables: Vec<_> = (0..12)
        .map(|i| SymbolicPortTable {
            column: None,
            slots: 0,
            lane_start: 0,
            lane_end: 0,
            records: i < 2,
            factor: match i {
                0 | 1 => SymbolicPortFactor::Flag { flavour: i },
                2 | 3 => SymbolicPortFactor::ConstLane {
                    values: vec![F128::one(), F128::zero()],
                },
                _ => SymbolicPortFactor::ConstLane { values: vec![f(1)] },
            },
        })
        .collect();
    let mut nodes: Vec<_> = (0..tables.len()).map(Node::Column).collect();
    let p0_common = nodes.len();
    nodes.push(Node::Product(vec![2, 4, 5, 6, 7]));
    let p1_common = nodes.len();
    nodes.push(Node::Product(vec![3, 8, 9, 10, 11]));
    let f0_p0 = nodes.len();
    nodes.push(Node::Product2(0, p0_common));
    let f1_p0 = nodes.len();
    nodes.push(Node::Product2(1, p0_common));
    let f1_p1 = nodes.len();
    nodes.push(Node::Product2(1, p1_common));

    let access_terms = [(f(5), f0_p0), (f(5), f1_p0), (f(5), f1_p1)];
    let link_terms = [(f(7), f0_p0), (f(11), f1_p0), (f(13), f1_p1)];
    let single_terms = [(f(17), f0_p0), (f(17), f1_p0)];

    for (terms, min_skips) in [
        (&access_terms[..], 3usize),
        (&link_terms[..], 2usize),
        (&single_terms[..], 1usize),
    ] {
        let mut meta = Meta::default();
        for i in 0..tables.len() {
            let col = CompactColDesc {
                kind: CompactFactorClass::ConstLane as u32,
                data_offset: i as u32,
                ..const_one_column()
            };
            meta.extend(col.to_words());
        }
        let mut constants = vec![f(999)];
        let code =
            schedule_member_dag(&nodes, terms, &tables, &mut meta, &mut constants).expect("DAG");
        let start = code.ops_at as usize;
        let ops_words = &meta.words[start..start + 2 * code.num_ops as usize];
        let skips = ops_words
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|w| (w[0] & 0xff) == CompactOpcode::SkipIfColZero as u32)
            .count();
        assert!(
            skips >= min_skips,
            "expected >= {min_skips} skips, got {skips}"
        );
        let members_at = meta.at().expect("members");
        meta.extend(code.program(1).to_words());

        let cases = [
            [F128::one(), F128::zero(), F128::one(), F128::one()],
            [F128::zero(), F128::one(), F128::one(), F128::zero()],
            [F128::zero(), F128::one(), F128::zero(), F128::one()],
            [F128::zero(), F128::zero(), F128::one(), F128::one()],
            [f(19), f(23), f(29), f(31)],
        ];
        for gates in cases {
            let mut state: Vec<_> = (0..tables.len()).map(|i| f(40 + i as u64)).collect();
            state[..4].copy_from_slice(&gates);
            let mut vals: Vec<F128> = Vec::new();
            for node in &nodes {
                let v = match node {
                    Node::Column(i) => state[*i],
                    Node::Product2(i, j) => vals[*i] * vals[*j],
                    Node::Product(ch) => ch.iter().map(|&i| vals[i]).product(),
                    Node::Sum(ch) => ch.iter().map(|&i| vals[i]).sum(),
                };
                vals.push(v);
            }
            let expected: F128 = terms.iter().map(|&(c, i)| c * vals[i]).sum();
            let mut out = [f(1); COMPACT_PORT_STRIDE];
            let mut fault = 0u32;
            let args = CompactFamilyRoundArgs {
                num_cols: tables.len() as u32,
                pub_tables: constants.as_ptr().cast(),
                partials: out.as_mut_ptr().cast(),
                fault: &raw mut fault,
                ..test_round(&meta.words, &state, members_at)
            };
            // SAFETY: one pair, all columns backed by state.
            assert_eq!(unsafe { compact_port_family_round_host(&args) }, 0);
            assert_eq!((fault, out[0]), (0, expected));
        }
    }

    for bad_skip in [0u16, 2u16] {
        let mut meta = const_one_column().to_words().to_vec();
        let ops_at = meta.len() as u32;
        meta.extend(CompactOp::skip_if_col_zero(bad_skip, 0).to_words());
        meta.extend(CompactOp::encode(CompactOpcode::LoadOne, 0, 0, 0, 0).to_words());
        let members_at = meta.len() as u32;
        meta.extend(
            CompactMemberProg {
                ops_at,
                num_ops: 2,
                result_slot: 0,
                width: 1,
            }
            .to_words(),
        );
        let state = init_fold_state(1, 0);
        let mut out = [F128::one(); COMPACT_PORT_STRIDE];
        let mut fault = 0u32;
        let args = CompactFamilyRoundArgs {
            partials: out.as_mut_ptr().cast(),
            fault: &raw mut fault,
            ..test_round(&meta, &state, members_at)
        };
        // SAFETY: one pair, metadata and state slices stay live through the call.
        assert_eq!(unsafe { compact_port_family_round_host(&args) }, 0);
        assert_ne!(fault, 0);
        assert!(out.iter().all(Zero::is_zero));
    }
}

// keep: (c) dead-pair skip, flavour pruning and remap overflow match the host across tiles.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn compact_round_skip_and_remap_match_host_and_direct() -> Result<(), GpuError> {
    use super::launch_compact_port_family_round;

    const DICT_OFF: usize = COMPACT_STATE_SPLIT_EQ_OFFSET as usize;
    const C0_OFF: usize = DICT_OFF + 64;
    const NUM_COLS: usize = 260;
    const KEYS: [(u8, u8); 6] = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)];

    let mut meta = Vec::new();
    for flav in 0u16..2 {
        meta.extend(
            CompactColDesc {
                kind: CompactFactorClass::Flag as u32,
                lane_window: CompactColDesc::pack_lane_window(0, 0, flav),
                bank_col: u32::from(flav),
                ..const_one_column()
            }
            .to_words(),
        );
    }
    meta.extend(
        CompactColDesc {
            kind: CompactFactorClass::Tile as u32,
            ..const_one_column()
        }
        .to_words(),
    );
    meta.extend(const_one_column().to_words().repeat(127));
    for (i, &(ptr_kind, shift)) in KEYS.iter().enumerate() {
        let aux0 = u16::from(ptr_kind) | (u16::from(shift) << 8);
        meta.extend(
            CompactColDesc {
                kind: CompactFactorClass::DictPtr as u32,
                lane_window: CompactColDesc::pack_lane_window(0, 1, aux0),
                data_offset: DICT_OFF as u32,
                bank_col: (2 + i) as u32,
                aux1: 31,
                ..const_one_column()
            }
            .to_words(),
        );
    }
    meta.extend(const_one_column().to_words().repeat(119));
    let windows_at = NUM_COLS * super::meta_words::<CompactColDesc>();
    meta.extend(
        CompactColDesc {
            kind: CompactFactorClass::RankWeight as u32,
            data_offset: windows_at as u32,
            bank_col: 9,
            aux1: 2,
            ..const_one_column()
        }
        .to_words(),
    );
    meta.extend(const_one_column().to_words().repeat(2));
    meta.extend(
        CompactColDesc {
            kind: CompactFactorClass::DictPtr as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 1, 0),
            data_offset: DICT_OFF as u32,
            bank_col: 8,
            aux1: 31,
            ..const_one_column()
        }
        .to_words(),
    );
    meta.extend(const_one_column().to_words());
    assert_eq!(meta.len(), windows_at);
    meta.extend([0, 1, 0, 0, 8, 10, 1, 1]);

    let fold_jobs_at = meta.len() as u32;
    meta.extend(
        CompactFoldJob {
            state_offset: DICT_OFF as u32,
            radix: 32,
            lane_start: 0,
            lane_end: 1,
        }
        .to_words(),
    );

    let op0 = meta.len() as u32;
    for op in [
        CompactOp::encode(CompactOpcode::Add, 0, 0, 0, 0),
        CompactOp::skip_if_col_zero(4, 0),
        CompactOp::encode(CompactOpcode::LoadCol, 1, 0, 0, 0),
        CompactOp::encode(CompactOpcode::MulCol, 1, 1, 0, 130),
        CompactOp::encode(CompactOpcode::MulCol, 1, 1, 0, 131),
        CompactOp::encode(CompactOpcode::Add, 0, 0, 1, 0),
        CompactOp::skip_if_col_zero(5, 1),
        CompactOp::encode(CompactOpcode::LoadCol, 1, 0, 0, 1),
        CompactOp::encode(CompactOpcode::MulCol, 1, 1, 0, 132),
        CompactOp::encode(CompactOpcode::MulCol, 1, 1, 0, 133),
        CompactOp::encode(CompactOpcode::MulCol, 1, 1, 0, 258),
        CompactOp::encode(CompactOpcode::Add, 0, 0, 1, 0),
    ] {
        meta.extend(op.to_words());
    }
    let op1 = meta.len() as u32;
    for op in [
        CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 2),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 134),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 135),
    ] {
        meta.extend(op.to_words());
    }
    let op2 = meta.len() as u32;
    for op in [
        CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 130),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 131),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 134),
    ] {
        meta.extend(op.to_words());
    }
    let rank = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 255).to_words());
    let op_bad = meta.len() as u32;
    meta.extend(CompactOp::skip_if_col_zero(2, 0).to_words());
    meta.extend(CompactOp::encode(CompactOpcode::LoadOne, 0, 0, 0, 0).to_words());
    let members_at = meta.len();

    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(members_at + 5 * 4, 0..=0).expect("meta");
    let hd = shape.table(32 * 4, 0..=0).expect("headers");
    let sd = shape.table(C0_OFF + 4, 0..=0).expect("state");
    let pd = shape
        .table(compact_partials_fields(5, 3), 0..=0)
        .expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;

    let mut headers = vec![0u32; 32 * 4];
    for g in 0..32u32 {
        let flav = 2 + u32::from(g.is_multiple_of(3));
        headers[4 * g as usize] = (flav << 26) | g;
        headers[4 * g as usize + 1] = (g * 7 + 1) & 31;
        headers[4 * g as usize + 2] = (g * 11 + 3) & 31;
    }
    let records = DeviceTable::from_host(&ctx, hd, &headers)?;
    let mp = |ops_at, num_ops, width| CompactMemberProg {
        ops_at,
        num_ops,
        result_slot: 0,
        width,
    };
    let rank_prog = mp(rank, 1, 2);
    let lane_progs = [mp(op0, 12, 4), mp(op1, 3, 3), rank_prog];
    let full_progs = [mp(op0, 12, 5), mp(op1, 3, 4), rank_prog, mp(op2, 3, 4)];
    let short_progs = [
        mp(op0, 12, 19),
        mp(op1, 3, 4),
        rank_prog,
        mp(op2, 3, 4),
        rank_prog,
    ];
    let bad_progs = [mp(op_bad, 2, 2)];

    for (progs, max_round, expect_bad) in [
        (&lane_progs[..], 0usize, false),
        (&full_progs[..], 2usize, false),
        (&short_progs[..], 2usize, false),
        (&bad_progs[..], 0usize, true),
    ] {
        meta.truncate(members_at);
        for p in progs {
            meta.extend(p.to_words());
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let max_width = progs.iter().map(|p| p.width).max().expect("progs");
        let len = compact_partials_fields(progs.len(), 3);
        let lives: &[u32] = if expect_bad { &[0] } else { &[0, 1, 19, 32] };
        for &live in lives {
            let mut state = init_fold_state(live, 0);
            state.resize(C0_OFF + 1, F128::zero());
            for i in 0..64 {
                state[DICT_OFF + i] = f(100 + i as u64);
            }
            state[C0_OFF] = f(777);
            let [scale, weight, point] = [f(801), f(802), f(803)];
            state.extend([scale, weight, point]);
            let mut rows = vec![F128::zero(); 64];
            if live > 0 {
                rows[..2].fill(scale);
            }
            if live >= 10 {
                rows[16..18].fill(weight * (F128::one() + point));
                rows[18..20].fill(weight * point);
            }
            let mut oracle = DirectOracle::new(
                1,
                5,
                vec![rows],
                vec![DirectMember {
                    offset: 0,
                    width: 2,
                    terms: vec![(F128::one(), vec![0])],
                }],
            );
            let mut source = call_source(&headers, live, 32, 5);
            source.log_t = 5;
            source.lane_bits = 1;
            for round in 0..=max_round {
                let mut host = vec![f(1); len];
                let mut h_fault = 0u32;
                let mut args = CompactFamilyRoundArgs {
                    source,
                    round: round as u32,
                    pairs: 32u64 >> round,
                    blocks: 3,
                    num_cols: NUM_COLS as u32,
                    num_members: progs.len() as u32,
                    max_width,
                    pub_tables: state[C0_OFF + 1..].as_ptr().cast(),
                    record_c0: state[C0_OFF..].as_ptr().cast(),
                    partials: host.as_mut_ptr().cast(),
                    fault: &raw mut h_fault,
                    ..test_round(&meta, &state, members_at as u32)
                };
                // SAFETY: all slices remain live across the host mirror call.
                assert_eq!(unsafe { compact_port_family_round_host(&args) }, 0);
                assert_eq!(h_fault, u32::from(expect_bad));

                let data = DeviceTable::from_host(&ctx, sd, &state)?;
                let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
                let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
                args.source.headers_or_keys = records.device();
                args.meta = metadata.device();
                args.fold_state = data.device();
                let c0 = data.device().cast::<F128>().wrapping_add(C0_OFF);
                args.record_c0 = c0.cast();
                args.pub_tables = c0.wrapping_add(1).cast();
                args.partials = out.device_mut();
                args.fault = latch.device_mut().cast();
                let leases = [
                    &records.lease,
                    &metadata.lease,
                    &data.lease,
                    &out.lease,
                    &latch.lease,
                ];
                ctx.launch_leases("skip remap round", leases.into_iter(), |stream| {
                    // SAFETY: all device pointers refer to leased tables.
                    unsafe { launch_compact_port_family_round(&args, stream) }
                })?;
                assert_eq!(latch.to_host()?, [h_fault]);
                let gpu = out.to_host()?;
                if expect_bad {
                    assert!(gpu.iter().all(Zero::is_zero));
                    continue;
                }
                let blocks = gpu.as_chunks::<COMPACT_PORT_STRIDE>().0;
                for (i, &value) in oracle.round_samples(round)[0].1.iter().enumerate() {
                    assert_eq!(blocks[6][i] + blocks[7][i] + blocks[8][i], value);
                }
                if round == 0 && progs.len() <= 4 && max_width <= 4 {
                    assert_eq!(gpu, host);
                } else {
                    let reference = host.as_chunks::<COMPACT_PORT_STRIDE>().0;
                    for (mi, prog) in progs.iter().enumerate() {
                        let gpu_rows = &blocks[3 * mi..3 * mi + 3];
                        let host_rows = &reference[3 * mi..3 * mi + 3];
                        for s in 0..COMPACT_PORT_STRIDE {
                            let gs = gpu_rows[0][s] + gpu_rows[1][s] + gpu_rows[2][s];
                            let hs = host_rows[0][s] + host_rows[1][s] + host_rows[2][s];
                            assert_eq!(gs, hs);
                            if s >= prog.width as usize {
                                assert!(gs.is_zero());
                            }
                        }
                    }
                }
                if round < max_round {
                    let c = if round == 0 { f(555) } else { state[C0_OFF] };
                    oracle.bind(c);
                    let mut f_fault = 0u32;
                    let fold = CompactDictFoldArgs {
                        pub_tables: null(),
                        meta: meta.as_ptr().cast(),
                        fold_state: state.as_mut_ptr().cast(),
                        challenge: (&raw const c).cast(),
                        fault: &raw mut f_fault,
                        round: round as u32,
                        lane_bits: 1,
                        record_bits: 5,
                        fold_jobs_at,
                        fold_job_count: 1,
                        split_eq_at: 0,
                        split_eq_count: 0,
                        has_tile: 1,
                    };
                    // SAFETY: fold metadata and state stay live across the host fold call.
                    assert_eq!(unsafe { compact_port_dict_fold_host(&fold) }, 0);
                    assert_eq!(f_fault, 0);
                }
            }
        }
    }
    Ok(())
}

// keep: (c) dynamic SMEM sub-warp tiles (4/8/16/32), 9-member acc, and dead-linear tail match host.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn dynamic_subwarp_tiles_and_dead_linear_tail_match_host() -> Result<(), GpuError> {
    use super::launch_compact_port_family_round;

    let u: [F128; 5] = [f(11), f(13), f(17), f(19), f(23)];
    let mut pub_tables = u.to_vec();
    let lo_pyr_off = pub_tables.len() as u32;
    for k in 0..=2 {
        pub_tables.extend(eq_table(&u[k..2], None));
    }
    let hi_pyr_off = pub_tables.len() as u32;
    for k in 0..=3 {
        pub_tables.extend(eq_table(&u[2 + k..5], None));
    }
    let const_off = pub_tables.len() as u32;
    pub_tables.push(f(29));

    let mut meta = Vec::new();
    meta.extend(
        CompactColDesc {
            kind: CompactFactorClass::SplitEq as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 0, 2u16 << 8),
            data_offset: 1,
            aux1: lo_pyr_off,
            aux2: hi_pyr_off,
            aux3: COMPACT_NONE,
            ..const_one_column()
        }
        .to_words(),
    );
    meta.extend(
        CompactColDesc {
            kind: CompactFactorClass::Flag as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 0, 0),
            ..const_one_column()
        }
        .to_words(),
    );
    meta.extend(
        CompactColDesc {
            kind: CompactFactorClass::ConstLane as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 1, 0),
            data_offset: 40,
            ..const_one_column()
        }
        .to_words(),
    );
    let op0 = meta.len() as u32;
    for op in [
        CompactOp::encode(CompactOpcode::LoadOne, 0, 0, 0, 0),
        CompactOp::encode(CompactOpcode::AddCol, 0, 0, 0, 1),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 0),
        CompactOp::encode(CompactOpcode::MulConst, 0, 0, 0, const_off),
    ] {
        meta.extend(op.to_words());
    }
    let op1 = meta.len() as u32;
    for op in [
        CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 1),
        CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 2),
    ] {
        meta.extend(op.to_words());
    }
    let members_base = meta.len();

    let mut headers = vec![0u32; 32 * 4];
    for g in 0..32u32 {
        headers[4 * g as usize] = g | ((2 + (g & 1)) << 26);
    }
    let mut state = vec![F128::zero(); 42];
    state[COMPACT_STATE_EQ_LANE_OFFSET as usize] = F128::one();
    state[COMPACT_STATE_SPLIT_EQ_OFFSET as usize] = F128::one();
    state[40] = f(37);
    state[41] = f(41);

    let max_len = compact_partials_fields(9, 3);
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(members_base + 9 * 4, 0..=0).expect("meta");
    let hd = shape.table(headers.len(), 0..=0).expect("headers");
    let pub_id = shape.table(pub_tables.len(), 0..=0).expect("pub");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let pd = shape.table(max_len, 0..=0).expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let records = DeviceTable::from_host(&ctx, hd, &headers)?;
    let pub_dev = DeviceTable::from_host(&ctx, pub_id, &pub_tables)?;
    let state_dev = DeviceTable::from_host(&ctx, sd, &state)?;

    for (num_members, max_width, max_slots) in [
        (2usize, 2u32, 4u32),
        (4, 4, 10),
        (2, 6, 4),
        (2, 12, 4),
        (4, 12, 10),
        (2, 18, 10),
        (5, 18, 8),
        (8, 18, 10),
        (9, 12, 4),
        (9, 12, 10),
        (9, 18, 4),
    ] {
        meta.truncate(members_base);
        for mi in 0..num_members {
            let (ops_at, num_ops) = if mi.is_multiple_of(2) {
                (op0, 4)
            } else {
                (op1, 2)
            };
            let width = if mi == 0 { max_width } else { 2 };
            meta.extend(
                CompactMemberProg {
                    ops_at,
                    num_ops,
                    result_slot: 0,
                    width,
                }
                .to_words(),
            );
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let len = compact_partials_fields(num_members, 3);
        for live in [0u32, 1, 7, 13, 32] {
            let mut source = call_source(&headers, live, 32, 5);
            source.log_t = 5;
            source.lane_bits = 1;
            let rounds: &[(u32, u64)] = if num_members <= 4 && max_width <= 4 {
                &[(0, 32), (1, 16)]
            } else {
                &[(1, 16)]
            };
            for &(round, pairs) in rounds {
                let mut host = vec![f(1); len];
                let mut h_fault = 0u32;
                let mut args = CompactFamilyRoundArgs {
                    source,
                    pub_tables: pub_tables.as_ptr().cast(),
                    round,
                    pairs,
                    blocks: 3,
                    num_cols: 3,
                    num_members: num_members as u32,
                    max_width,
                    max_slots,
                    max_active_cols: 3,
                    partials: host.as_mut_ptr().cast(),
                    fault: &raw mut h_fault,
                    ..test_round(&meta, &state, members_base as u32)
                };
                // SAFETY: all slices stay live across the host mirror call.
                assert_eq!(unsafe { compact_port_family_round_host(&args) }, 0);
                assert_eq!(h_fault, 0);

                let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
                let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
                args.source.headers_or_keys = records.device();
                args.meta = metadata.device();
                args.pub_tables = pub_dev.device();
                args.fold_state = state_dev.device();
                args.partials = out.device_mut();
                args.fault = latch.device_mut().cast();
                let leases = [
                    &records.lease,
                    &metadata.lease,
                    &pub_dev.lease,
                    &state_dev.lease,
                    &out.lease,
                    &latch.lease,
                ];
                ctx.launch_leases("dyn subwarp dead tail", leases.into_iter(), |stream| {
                    // SAFETY: all pointers reference leased device tables.
                    unsafe { launch_compact_port_family_round(&args, stream) }
                })?;
                assert_eq!(latch.to_host()?, [0]);
                let gpu = out.to_host()?;
                if round == 1 && max_width > 8 {
                    use super::super::projection::launch_record_groups;

                    let slots: Vec<_> = (0..num_members)
                        .map(|i| Some((i, if i == 0 { max_width } else { 2 })))
                        .collect();
                    let mut batches = Vec::new();
                    let status = launch_record_groups(&args, &slots, |batch| {
                        batches.push(*batch);
                        0
                    })
                    .expect("record groups");
                    assert_eq!((status, batches.len()), (0, 2));
                    ctx.write_host(&out, &vec![f(1); len])?;
                    for batch in batches {
                        ctx.launch_leases("split round", leases.into_iter(), |stream| {
                            // SAFETY: each batch writes disjoint rows of the leased output.
                            unsafe { launch_compact_port_family_round(&batch, stream) }
                        })?;
                    }
                    assert_eq!(latch.to_host()?, [0]);
                    assert_eq!(out.to_host()?, gpu);
                }
                if round == 0 {
                    assert_eq!(gpu, host);
                } else {
                    let g_rows = gpu.as_chunks::<COMPACT_PORT_STRIDE>().0;
                    let h_rows = host.as_chunks::<COMPACT_PORT_STRIDE>().0;
                    for mi in 0..num_members {
                        let w = if mi == 0 { max_width as usize } else { 2 };
                        for s in 0..COMPACT_PORT_STRIDE {
                            let gs =
                                g_rows[3 * mi][s] + g_rows[3 * mi + 1][s] + g_rows[3 * mi + 2][s];
                            let hs =
                                h_rows[3 * mi][s] + h_rows[3 * mi + 1][s] + h_rows[3 * mi + 2][s];
                            assert_eq!(gs, hs);
                            if s >= w {
                                assert!(gs.is_zero());
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// keep: (c) prebanked pushed columns match direct prefix evaluation across lane, k=0/1, and fold2.
#[test]
fn pushed_prebank_matches_direct_eval() {
    let nu = 2usize;
    let m = 3usize;
    let total_bits = nu + m;
    let prefix = MockPrefix::build(0, 1, nu, m, 777);
    let mut source = call_source(&[], 0, 1 << m, m as u32);
    source.prefix = prefix.fields.as_ptr().cast();
    source.prefix_fields = prefix.fields.len() as u64;
    source.lane_bits = nu as u32;
    source.ports = 1;

    let mut meta = Vec::new();
    for (bank_col, is_out) in [(0u32, 0u16), (1u32, 1u16)] {
        meta.extend(
            CompactColDesc {
                kind: CompactFactorClass::Pushed as u32,
                lane_window: CompactColDesc::pack_lane_window(0, nu as u8, is_out << 8),
                bank_col,
                ..const_one_column()
            }
            .to_words(),
        );
    }
    let pushed_cols_at = meta.len() as u32;
    meta.extend([0u32, 1u32]);
    let ops_at = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 0).to_words());
    meta.extend(CompactOp::encode(CompactOpcode::AddCol, 0, 0, 0, 1).to_words());
    let members_at = meta.len() as u32;
    meta.extend(
        CompactMemberProg {
            ops_at,
            num_ops: 2,
            result_slot: 0,
            width: 2,
        }
        .to_words(),
    );

    let challenges = [f(101), f(103), f(107), f(109)];
    for start_r in [0usize, 1, nu] {
        let mut state = init_fold_state(0, 0);
        let mut fault = 0u32;
        for (r, ch) in challenges.iter().enumerate().take(start_r) {
            let fold = CompactDictFoldArgs {
                pub_tables: null(),
                meta: meta.as_ptr().cast(),
                fold_state: state.as_mut_ptr().cast(),
                challenge: (&raw const *ch).cast(),
                fault: &raw mut fault,
                round: r as u32,
                lane_bits: nu as u32,
                record_bits: m as u32,
                fold_jobs_at: 0,
                fold_job_count: 0,
                split_eq_at: 0,
                split_eq_count: 0,
                has_tile: 0,
            };
            // SAFETY: all slices stay live across the host mirror call.
            assert_eq!(unsafe { compact_port_dict_fold_host(&fold) }, 0);
            assert_eq!(fault, 0);
        }
        let mut bank_a = vec![F128::zero(); 1usize << (total_bits + 1 - start_r)];
        let mut bank_b = vec![F128::zero(); 1usize << (total_bits - start_r)];
        let init = CompactPushedPrebankArgs {
            source,
            meta: meta.as_ptr().cast(),
            fold_state: state.as_ptr().cast(),
            src_bank: null(),
            dst_bank: bank_a.as_mut_ptr().cast(),
            challenge: null(),
            fault: &raw mut fault,
            src_stride: 0,
            dst_stride: 1u64 << (total_bits - start_r),
            cols_at: 0,
            num_cols: 2,
            pushed_cols_at,
            num_pushed_cols: 2,
            round: start_r as u32,
            is_fold: 0,
        };
        // SAFETY: all slices stay live across the host mirror call.
        assert_eq!(unsafe { compact_port_pushed_prebank_host(&init) }, 0);
        assert_eq!(fault, 0);

        for (r, ch) in challenges.iter().enumerate().skip(start_r) {
            let pairs = 1u64 << (total_bits - 1 - r);
            let cur_bank = if (r - start_r).is_multiple_of(2) {
                bank_a.as_ptr()
            } else {
                bank_b.as_ptr()
            };
            let mut out_pre = vec![F128::zero(); COMPACT_PORT_STRIDE];
            let mut out_ref = vec![F128::zero(); COMPACT_PORT_STRIDE];
            let base = CompactFamilyRoundArgs {
                source,
                round: r as u32,
                pairs,
                num_cols: 2,
                record_c0: if r == nu + 1 {
                    (&raw const challenges[nu]).cast()
                } else {
                    null()
                },
                fault: &raw mut fault,
                ..test_round(&meta, &state, members_at)
            };
            let pre_args = CompactFamilyRoundArgs {
                active_bank: cur_bank.cast(),
                bank_pushed_stride: pairs << 1,
                partials: out_pre.as_mut_ptr().cast(),
                ..base
            };
            let ref_args = CompactFamilyRoundArgs {
                partials: out_ref.as_mut_ptr().cast(),
                ..base
            };
            // SAFETY: all slices stay live across both host mirror calls.
            assert_eq!(unsafe { compact_port_family_round_host(&pre_args) }, 0);
            // SAFETY: all slices stay live across both host mirror calls.
            assert_eq!(unsafe { compact_port_family_round_host(&ref_args) }, 0);
            assert_eq!((fault, out_pre), (0, out_ref));

            if r <= nu {
                let fold = CompactDictFoldArgs {
                    pub_tables: null(),
                    meta: meta.as_ptr().cast(),
                    fold_state: state.as_mut_ptr().cast(),
                    challenge: (&raw const *ch).cast(),
                    fault: &raw mut fault,
                    round: r as u32,
                    lane_bits: nu as u32,
                    record_bits: m as u32,
                    fold_jobs_at: 0,
                    fold_job_count: 0,
                    split_eq_at: 0,
                    split_eq_count: 0,
                    has_tile: 0,
                };
                // SAFETY: all slices stay live across the host mirror call.
                assert_eq!(unsafe { compact_port_dict_fold_host(&fold) }, 0);
                let (src_p, dst_p) = if (r - start_r).is_multiple_of(2) {
                    (bank_a.as_ptr(), bank_b.as_mut_ptr())
                } else {
                    (bank_b.as_ptr(), bank_a.as_mut_ptr())
                };
                let dst_stride = 1u64 << (total_bits - 1 - r);
                let step_args = CompactPushedPrebankArgs {
                    source,
                    meta: meta.as_ptr().cast(),
                    fold_state: null(),
                    src_bank: src_p.cast(),
                    dst_bank: dst_p.cast(),
                    challenge: (&raw const *ch).cast(),
                    fault: &raw mut fault,
                    src_stride: dst_stride << 1,
                    dst_stride,
                    cols_at: 0,
                    num_cols: 2,
                    pushed_cols_at,
                    num_pushed_cols: 2,
                    round: r as u32,
                    is_fold: 1,
                };
                // SAFETY: src and dst banks are disjoint slices.
                assert_eq!(unsafe { compact_port_pushed_prebank_host(&step_args) }, 0);
                assert_eq!(fault, 0);
            }
        }

        let (src_stride, src_steps) = if (nu + 1 - start_r).is_multiple_of(2) {
            (1u64 << m, 2u32)
        } else {
            (1u64 << (m - 1), 1u32)
        };
        let mut mat_pre = vec![F128::zero(); 1usize << (m - 1)];
        let mut mat_ref = vec![F128::zero(); 1usize << (m - 1)];
        let mut st_pre = state.clone();
        let mut st_ref = state.clone();
        let mk_mat = |dst: &mut [F128],
                      st: &mut [F128],
                      src: *const F128,
                      ss: u64,
                      steps: u32,
                      flt: &mut u32| {
            CompactMaterializeFold2Args {
                source,
                pub_tables: null(),
                meta: meta.as_ptr().cast(),
                fold_state: st.as_mut_ptr().cast(),
                dst_bank: dst.as_mut_ptr().cast(),
                c0: (&raw const challenges[nu]).cast(),
                c1: (&raw const challenges[nu + 1]).cast(),
                src_pushed_bank: src.cast(),
                fault: flt,
                dst_witness_stride: 0,
                dst_pushed_base: 0,
                dst_pushed_stride: 1u64 << (m - 2),
                src_pushed_stride: ss,
                fold_steps: 2,
                cols_at: 0,
                num_cols: 2,
                witness_cols_at: 0,
                num_witness_cols: 0,
                pushed_cols_at,
                num_pushed_cols: 2,
                split_eq_at: 0,
                split_eq_count: 0,
                has_tile: 0,
                word_lut_offset: COMPACT_NONE,
                src_pushed_steps: steps,
            }
        };
        let mut f1 = 0u32;
        let mut f2 = 0u32;
        let a_pre = mk_mat(
            &mut mat_pre,
            &mut st_pre,
            bank_b.as_ptr(),
            src_stride,
            src_steps,
            &mut f1,
        );
        let a_ref = mk_mat(&mut mat_ref, &mut st_ref, null(), 0, 0, &mut f2);
        // SAFETY: all slices stay live across both host mirror calls.
        assert_eq!(unsafe { compact_port_materialize_fold2_host(&a_pre) }, 0);
        // SAFETY: all slices stay live across both host mirror calls.
        assert_eq!(unsafe { compact_port_materialize_fold2_host(&a_ref) }, 0);
        assert_eq!((f1, f2, mat_pre), (0, 0, mat_ref));
    }
}

// keep: (b) only pushed columns may read B when fold2 overwrites A with mixed columns.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn pushed_prebank_mixed_fold_matches_direct() -> Result<(), GpuError> {
    check_mixed_fold(2)
}

// keep: (c) check every shuffled pair at the vector threshold and across two warps.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn pushed_prebank_vector_fold_matches_direct() -> Result<(), GpuError> {
    check_mixed_fold(6)?;
    check_mixed_fold(7)
}

#[cfg(feature = "cuda")]
fn check_mixed_fold(record_bits: usize) -> Result<(), GpuError> {
    use super::{launch_compact_port_materialize_fold2, launch_compact_port_pushed_prebank};

    let rows = 1usize << record_bits;
    let prefix = MockPrefix::build(0, 1, 0, record_bits, 777);
    let mut meta = vec![0u32; 4];
    for kind in [CompactFactorClass::Flag, CompactFactorClass::Pushed] {
        meta.extend(
            CompactColDesc {
                kind: kind as u32,
                bank_col: 0,
                ..const_one_column()
            }
            .to_words(),
        );
    }
    let witness_cols_at = meta.len() as u32;
    let pushed_cols_at = witness_cols_at + 1;
    meta.extend([0u32, 1]);
    let mut state = init_fold_state(1, 0);
    let (r, s) = (f(11), f(13));
    state.extend([r, s]);
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(meta.len(), 0..=0).expect("metadata");
    let pd = shape.table(prefix.fields.len(), 0..=0).expect("prefix");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let ad = shape.table(rows, 0..=0).expect("bank A");
    let bd = shape.table(rows / 2, 0..=0).expect("bank B");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
    let weights = DeviceTable::from_host(&ctx, pd, &prefix.fields)?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    let a = DeviceTable::from_host(&ctx, ad, &vec![F128::zero(); rows])?;
    let b = DeviceTable::from_host(&ctx, bd, &vec![F128::zero(); rows / 2])?;
    assert_eq!((a.device().addr() | b.device().addr()) & 15, 0);
    let fault = DeviceTable::from_host(&ctx, fd, &[0u32])?;
    let leases = [
        &metadata.lease,
        &weights.lease,
        &data.lease,
        &a.lease,
        &b.lease,
        &fault.lease,
    ];
    let mut source = call_source(&[], 1, rows as u32, record_bits as u32);
    source.headers_or_keys = metadata.device();
    source.flavour_base = 0;
    source.ports = 1;
    source.prefix = weights.device();
    source.prefix_fields = prefix.fields.len() as u64;
    let c0 = data.device().cast::<F128>().wrapping_add(state.len() - 2);
    let init = CompactPushedPrebankArgs {
        source,
        meta: metadata.device(),
        fold_state: data.device(),
        src_bank: null(),
        dst_bank: a.device_mut(),
        challenge: null(),
        fault: fault.device_mut().cast(),
        src_stride: 0,
        dst_stride: rows as u64,
        cols_at: 4,
        num_cols: 2,
        pushed_cols_at,
        num_pushed_cols: 1,
        round: 0,
        is_fold: 0,
    };
    let fold = CompactPushedPrebankArgs {
        src_bank: a.device(),
        dst_bank: b.device_mut(),
        challenge: c0.cast(),
        src_stride: rows as u64,
        dst_stride: (rows / 2) as u64,
        is_fold: 1,
        ..init
    };
    for args in [init, fold] {
        ctx.launch_leases("pushed prebank", leases.into_iter(), |stream| {
            // SAFETY: all buffers are leased and the banks are disjoint.
            unsafe { launch_compact_port_pushed_prebank(&args, stream) }
        })?;
    }
    let mat = CompactMaterializeFold2Args {
        source,
        pub_tables: null(),
        meta: metadata.device(),
        fold_state: data.device_mut(),
        dst_bank: a.device_mut(),
        c0: c0.cast(),
        c1: c0.wrapping_add(1).cast(),
        src_pushed_bank: b.device(),
        fault: fault.device_mut().cast(),
        dst_witness_stride: 1,
        dst_pushed_base: 1,
        dst_pushed_stride: (rows / 4) as u64,
        src_pushed_stride: (rows / 2) as u64,
        fold_steps: 2,
        cols_at: 4,
        num_cols: 2,
        witness_cols_at,
        num_witness_cols: 1,
        pushed_cols_at,
        num_pushed_cols: 1,
        split_eq_at: 0,
        split_eq_count: 0,
        has_tile: 0,
        word_lut_offset: COMPACT_NONE,
        src_pushed_steps: 1,
    };
    ctx.launch_leases("mixed fold", leases.into_iter(), |stream| {
        // SAFETY: the last two leased state fields hold the immutable challenges.
        unsafe { launch_compact_port_materialize_fold2(&mat, stream) }
    })?;
    assert_eq!(fault.to_host()?, [0]);
    let bind = |x: F128, y: F128, c: F128| x + c * (x + y);
    let v = |g| prefix.eval(0, false, 0, g);
    let folded = |j: usize| bind(v(2 * j), v(2 * j + 1), r);
    for (j, value) in b.to_host()?.into_iter().enumerate() {
        assert_eq!(value, folded(j), "prebank row {j} of {}", rows / 2);
    }
    let result = a.to_host()?;
    assert_eq!(result[0], (F128::one() + r) * (F128::one() + s));
    for j in 0..rows / 4 {
        assert_eq!(result[1 + j], bind(folded(2 * j), folded(2 * j + 1), s));
    }
    Ok(())
}

// keep: (c) a full pushed column selects vector bind while odd witnesses need distinct tails.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn pingpong_vector_bind_tails_match_host() -> Result<(), GpuError> {
    use super::launch_compact_port_pingpong_bind;

    // 509 live source rows give seven full warps, 31 scalar rows and one untouched slot.
    const SRC_LIVE: u32 = 509;
    let mut meta = Vec::new();
    for (bank_col, kind) in [
        (0, CompactFactorClass::DictPtr),
        (1, CompactFactorClass::Flag),
        (0, CompactFactorClass::Pushed),
    ] {
        meta.extend(
            CompactColDesc {
                kind: kind as u32,
                bank_col,
                data_offset: 1,
                ..const_one_column()
            }
            .to_words(),
        );
    }
    let witness_cols_at = meta.len() as u32;
    meta.extend([0, 1]);
    let tables = [f(11), f(13)];
    let mut state = init_fold_state(SRC_LIVE, 0);
    let src: Vec<_> = (0..3 * 512).map(f).collect();
    let mut expected = vec![f(9999); 3 * 256];
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(meta.len(), 0..=0).expect("metadata");
    let td = shape
        .table(tables.len(), 0..=0)
        .expect("challenge and dictionary tail");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let ad = shape.table(src.len(), 0..=0).expect("bank A");
    let bd = shape.table(expected.len(), 0..=0).expect("bank B");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
    let weights = DeviceTable::from_host(&ctx, td, &tables)?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    let a = DeviceTable::from_host(&ctx, ad, &src)?;
    let b = DeviceTable::from_host(&ctx, bd, &expected)?;
    let fault = DeviceTable::from_host(&ctx, fd, &[0u32])?;
    assert_eq!((a.device().addr() | b.device().addr()) & 15, 0);

    let mut host_fault = 0u32;
    let host = CompactPingPongBindArgs {
        pub_tables: tables.as_ptr().cast(),
        meta: meta.as_ptr().cast(),
        fold_state: state.as_mut_ptr().cast(),
        src_bank: src.as_ptr().cast(),
        dst_bank: expected.as_mut_ptr().cast(),
        challenge: tables.as_ptr().cast(),
        fault: &raw mut host_fault,
        src_witness_stride: 512,
        dst_witness_stride: 256,
        src_pushed_base: 2 * 512,
        src_pushed_stride: 512,
        dst_pushed_base: 2 * 256,
        dst_pushed_stride: 256,
        record_round: 2,
        record_bits: 11,
        live: SRC_LIVE * 4,
        cols_at: 0,
        num_cols: 3,
        witness_cols_at,
        num_witness_cols: 2,
        num_pushed_cols: 1,
        split_eq_at: 0,
        split_eq_count: 0,
        has_tile: 1,
        reserved: 0,
    };
    // SAFETY: the disjoint banks each hold two padded witnesses and a full pushed column.
    assert_eq!(unsafe { compact_port_pingpong_bind_host(&host) }, 0);
    assert_eq!(host_fault, 0);
    let args = CompactPingPongBindArgs {
        pub_tables: weights.device(),
        meta: metadata.device(),
        fold_state: data.device_mut(),
        src_bank: a.device(),
        dst_bank: b.device_mut(),
        challenge: weights.device(),
        fault: fault.device_mut().cast(),
        ..host
    };
    let leases = [
        &metadata.lease,
        &weights.lease,
        &data.lease,
        &a.lease,
        &b.lease,
        &fault.lease,
    ];
    ctx.launch_leases("vector bind", leases.into_iter(), |stream| {
        // SAFETY: the leased buffers have the same layout as the host mirror.
        unsafe { launch_compact_port_pingpong_bind(&args, stream) }
    })?;
    assert_eq!(fault.to_host()?, [0]);
    assert_eq!(b.to_host()?, expected);
    assert_eq!(data.to_host()?, state);
    Ok(())
}
