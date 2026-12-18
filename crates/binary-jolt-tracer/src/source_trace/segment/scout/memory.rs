use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_isa::{PortCall, PortWords, SourceTraceError};
use jolt_riscv::{RamAccess, RamWrite};

use super::super::step::StepMemory;
use super::super::{Census, PortRecord, StepObserver, TerminalEffect};
use super::{CallCounts, Capture, StepPrefix};

pub(super) struct ScoutMemory<'a, C, P, F, const TRACK: bool> {
    pub(super) tape: &'a mut Vec<u64>,
    pub(super) ports: &'a mut Vec<PortRecord>,
    pub(super) post_words: &'a mut Vec<u64>,
    pub(super) census: &'a mut Census,
    pub(super) counts: &'a mut [u64],
    pub(super) starts: &'a [Option<u8>],
    pub(super) straddles: [u8; RecordType::STRADDLE_CLASSES],
    pub(super) lowest_address: u64,
    pub(super) capture: &'a mut C,
    pub(super) first_row: u64,
    pub(super) first_word: u64,
    pub(super) domain: Option<u8>,
    pub(super) call: Option<PortCall>,
    pub(super) port_extent: u64,
    pub(super) trigger: P,
    pub(super) observe: F,
    pub(super) call_counts: &'a mut CallCounts,
}

impl<C: Capture, P, F, const TRACK: bool> ScoutMemory<'_, C, P, F, TRACK> {
    #[inline]
    fn word(&mut self, address: u64, before: u64, after: Option<u64>) {
        let word = (address - self.lowest_address) / 8;
        self.census.highest_word = self.census.highest_word.max(word);
        if let Some(after) = after {
            self.capture.store(word, self.tape.len());
            if (before != 0) != (after != 0) {
                let bucket = word.bit_width() as usize;
                let delta = if after != 0 { 1 } else { -1 };
                self.census.nonzero_delta[bucket] += delta;
                if TRACK {
                    self.capture
                        .change(bucket, self.census.nonzero_delta[bucket]);
                }
            }
        }
        if !self.capture.tape_full(self.tape.len()) {
            self.tape.push(before);
        }
    }
}

impl<
        C: Capture,
        P: FnMut(Option<u8>, u64) -> bool,
        F: FnMut(StepPrefix<'_>),
        const TRACK: bool,
    > StepObserver for ScoutMemory<'_, C, P, F, TRACK>
{
    #[inline(always)]
    fn row_end(&mut self, next_pc: u64) {
        if !TRACK
            || !(self.trigger)(self.domain, self.census.highest_word)
            || self.capture.exhausted()
        {
            self.call = None;
            return;
        }
        self.census.tape_words = self.tape.len() as u64 - self.first_word;
        (self.observe)(StepPrefix {
            row: self.first_row + self.census.rows,
            next_pc,
            domain: self.domain,
            call: self.call.take(),
            port_extent: self.port_extent,
            census: self.census,
            counts: self.counts,
        });
    }

    fn terminal(&mut self, effect: TerminalEffect, panicked: bool) {
        self.capture.terminal(effect, panicked);
    }
}

impl<C: Capture, P, F, const TRACK: bool> StepMemory for ScoutMemory<'_, C, P, F, TRACK> {
    type Error = SourceTraceError;
    const ALIGN_STOP: bool = true;

    #[inline(always)]
    fn row(&mut self, index: u32, access: RamAccess, second: Option<(RamWrite, usize)>) {
        self.census.rows += 1;
        if TRACK && second.is_none() && !matches!(access, RamAccess::NoOp) {
            self.capture.single();
        }
        let store = match access {
            RamAccess::Read(read) => {
                self.word(read.address, read.value, None);
                false
            }
            RamAccess::Write(write) => {
                self.word(write.address, write.pre_value, Some(write.post_value));
                true
            }
            RamAccess::NoOp => false,
        };
        let domain = if let Some((second, class)) = second {
            self.word(
                second.address,
                second.pre_value,
                store.then_some(second.post_value),
            );
            self.census.straddles += 1;
            Some(self.straddles[class])
        } else {
            self.starts[index as usize]
        };
        if TRACK {
            self.domain = domain;
        }
        if let Some(domain) = domain {
            self.counts[usize::from(domain)] += 1;
            if TRACK {
                self.capture.record();
            }
        }
    }

    fn port(
        &mut self,
        cycle: u64,
        call: PortCall,
        ports: &[PortWords],
        writer: usize,
        post: &[u64],
    ) {
        if self
            .capture
            .ports_full(self.ports.len(), self.post_words.len() + post.len())
        {
            return;
        }
        self.census.ports += 1;
        if TRACK {
            self.call = Some(call);
        }
        match call {
            PortCall::Keccak(call) => self.call_counts.keccak[call as usize] += 1,
            PortCall::Bigint(_) => self.call_counts.bigint += 1,
        }
        self.ports.push(PortRecord {
            cycle,
            post_start: self.post_words.len() as u64,
            post_count: post.len() as u64,
        });
        self.post_words.extend_from_slice(post);
        for (index, port) in ports.iter().enumerate() {
            if TRACK {
                let end =
                    (port.first_address - self.lowest_address) / 8 + port.pre_words.len() as u64;
                self.port_extent = self.port_extent.max(end);
            }
            for (lane, &before) in port.pre_words.iter().enumerate() {
                self.word(
                    port.first_address + 8 * lane as u64,
                    before,
                    if index == writer {
                        post.get(lane).copied()
                    } else {
                        None
                    },
                );
            }
        }
    }
}
