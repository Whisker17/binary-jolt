#[cfg(test)]
use std::{mem::MaybeUninit, ops::Range, ptr};

const COPY_WORD_BYTES: usize = size_of::<u64>();

/// # Safety
///
/// Both pointers must be aligned and valid for one object of type `T`.
// Volatile accesses prevent LLVM from lowering these loops to the same calls.
// MaybeUninit preserves the padding in aggregate copies.
#[inline(always)]
unsafe fn volatile_copy<T>(dest: *mut MaybeUninit<T>, source: *const MaybeUninit<T>) {
    ptr::write_volatile(dest, ptr::read_volatile(source));
}

/// # Safety
///
/// The range must be valid at both pointers and any overlap must be forward.
#[inline(always)]
unsafe fn copy_bytes(dest: *mut u8, source: *const u8, range: Range<usize>) {
    for offset in range {
        volatile_copy(
            dest.add(offset).cast::<MaybeUninit<u8>>(),
            source.add(offset).cast(),
        );
    }
}

/// # Safety
///
/// `dest` and `source` are word aligned, and each is valid for `words` words.
#[inline(always)]
unsafe fn copy_words(
    mut dest: *mut MaybeUninit<u64>,
    mut source: *const MaybeUninit<u64>,
    mut words: usize,
) {
    // Literal offsets keep the bulk copy straight-line on RV64.
    macro_rules! copy_at {
        ($($offset:expr),+ $(,)?) => {
            $(volatile_copy(dest.add($offset), source.add($offset));)+
        };
    }
    while words >= 32 {
        copy_at!(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31,
        );
        dest = dest.add(32);
        source = source.add(32);
        words -= 32;
    }
    if words & 16 != 0 {
        copy_at!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        dest = dest.add(16);
        source = source.add(16);
    }
    if words & 8 != 0 {
        copy_at!(0, 1, 2, 3, 4, 5, 6, 7);
        dest = dest.add(8);
        source = source.add(8);
    }
    if words & 4 != 0 {
        copy_at!(0, 1, 2, 3);
        dest = dest.add(4);
        source = source.add(4);
    }
    if words & 2 != 0 {
        copy_at!(0, 1);
        dest = dest.add(2);
        source = source.add(2);
    }
    if words & 1 != 0 {
        volatile_copy(dest, source);
    }
}

/// # Safety
///
/// Both byte ranges must be valid for the copy. If they overlap, the
/// destination must start before the source.
#[inline(always)]
unsafe fn copy_forward(dest: *mut u8, source: *const u8, size: usize) {
    let mask = COPY_WORD_BYTES - 1;
    // After the head aligns `dest`, `source` is aligned only if both started at
    // the same offset in a word, as `copy_words` requires.
    if (dest.addr() ^ source.addr()) & mask != 0 {
        let mut head = dest.addr().wrapping_neg() & mask;
        let s_off = source.addr().wrapping_add(head) & mask;
        if head < s_off {
            head += COPY_WORD_BYTES;
        }
        // Only enter the aligned shift-and-combine loop when every aligned load
        // stays strictly inside `[source, source + size)`.
        if size >= head + 2 * COPY_WORD_BYTES - s_off {
            copy_bytes(dest, source, 0..head);
            let rem = size - head;
            let words = (rem - (COPY_WORD_BYTES - s_off)) / COPY_WORD_BYTES;
            let src = source.add(head - s_off);
            let dst = dest.add(head);
            let right = s_off * 8;
            let left = (COPY_WORD_BYTES - s_off) * 8;
            // SAFETY: both addresses are aligned. The head covers the lookbehind
            // and the reserved tail covers the final load. Load the next word
            // before storing for forward memmove. Keep padding in machine
            // registers so Rust never observes an uninitialized integer.
            #[cfg(not(test))]
            asm!(
                "ld {prev}, 0({src})",
                "2:",
                "ld {next}, 8({src})",
                "srl {prev}, {prev}, {right}",
                "sll {high}, {next}, {left}",
                "or {prev}, {prev}, {high}",
                "sd {prev}, 0({dst})",
                "mv {prev}, {next}",
                "addi {src}, {src}, 8",
                "addi {dst}, {dst}, 8",
                "addi {count}, {count}, -1",
                "bnez {count}, 2b",
                src = inout(reg) src => _,
                dst = inout(reg) dst => _,
                count = inout(reg) words => _,
                right = in(reg) right,
                left = in(reg) left,
                prev = out(reg) _,
                next = out(reg) _,
                high = out(reg) _,
                options(nostack),
            );
            // Host tests use initialized bytes and the same RV64 loop operands.
            #[cfg(test)]
            {
                assert!(src.addr() >= source.addr());
                assert!(src.addr() + (words + 1) * COPY_WORD_BYTES <= source.addr() + size);
                let src = src.cast::<u64>();
                let dst = dst.cast::<u64>();
                let mut prev = u64::from_le(src.read());
                for i in 0..words {
                    let next = u64::from_le(src.add(i + 1).read());
                    dst.add(i).write(((prev >> right) | (next << left)).to_le());
                    prev = next;
                }
            }
            copy_bytes(dest, source, head + words * COPY_WORD_BYTES..size);
            return;
        }
        // Keep byte copies inside the original ranges, including for overlapping memmove.
        let bulk = size & !7;
        for offset in (0..bulk).step_by(8) {
            copy_bytes(dest.add(offset), source.add(offset), 0..8);
        }
        copy_bytes(dest, source, bulk..size);
        return;
    }
    let head = (dest.addr().wrapping_neg() & mask).min(size);
    copy_bytes(dest, source, 0..head);
    let words = (size - head) / COPY_WORD_BYTES;
    copy_words(dest.add(head).cast(), source.add(head).cast(), words);
    copy_bytes(dest, source, head + words * COPY_WORD_BYTES..size);
}

// keep: (b) Misaligned forward copies must preserve overlapping input and both guards.
#[test]
fn forward_copy_matches_memmove_for_all_alignments() {
    #[repr(align(8))]
    struct Buffer([u8; 608]);

    let initial = std::array::from_fn(|i| (37 * i + i / 8) as u8);
    for dst in 8..16 {
        for src in (dst + 1..=dst + 8).chain(320..328) {
            // The first combined word needs 16 to 23 bytes, depending on alignment.
            for size in (0..=64).chain([255, 256, 257]) {
                let mut expected = initial;
                expected.copy_within(src..src + size, dst);
                let mut actual = Buffer(initial);
                let base = actual.0.as_mut_ptr();
                // SAFETY: both ranges are inside the initialized buffer and dst < src.
                unsafe { copy_forward(base.add(dst), base.add(src), size) };
                assert_eq!(actual.0, expected, "dst={dst} src={src} size={size}");
            }
        }
    }
}
