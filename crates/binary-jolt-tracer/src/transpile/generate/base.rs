use std::fmt::Write;

use common::constants::RAM_START_ADDRESS;

use super::literal;
use crate::{segment::PAGE_WORDS, transpile::base_packets::WRITE};

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn write_base_preamble(output: &mut String, allow_misaligned: bool, segment: bool) {
    writeln!(
        output,
        "#define BASE_RAM_START {}\n#define BASE_WRITE {}\n#define SCOUT_PAGE_BYTES {}\n#define BASE_MISALIGNED {}",
        literal(RAM_START_ADDRESS),
        literal(WRITE),
        PAGE_WORDS * size_of::<u64>() as u64,
        u8::from(allow_misaligned),
    )
    .unwrap();
    output.push_str(
        "typedef struct { uint64_t source_row, old; uint8_t added_rows; } SecondWord;\n\
         typedef struct { uint64_t address, reserved_first_post, second_post, reserved_source; } CutStraddle;\n\
         typedef struct { const uint8_t *bytes; uint64_t start,len; } AdviceView;\n\
         typedef struct BaseLog BaseLog;\n\
         typedef struct CaptureDelegate CaptureDelegate;\n\
         typedef struct { uint64_t pc; size_t source_row; uint64_t ports[3]; uint32_t *indices; } CallSite;\n\
         struct CaptureDelegate { int (*call)(void*,CaptureDelegate*,BaseLog*,CallSite*); void *state; };\n\
         struct BaseLog { NodeLog common; SecondWord *next_second; uint64_t source_row; struct SegmentLog *segment; uint32_t *next_index; uint64_t *next_ram; CutStraddle *next_straddle; uint64_t lowest; void *reserved; AdviceView advice; CaptureDelegate *capture; };\n\
         _Static_assert(sizeof(SecondWord)==24,\"native base second word ABI\");\n\
         _Static_assert(sizeof(CutStraddle)==32,\"native cut straddle ABI\");\n\
         _Static_assert(sizeof(BaseLog)==sizeof(NodeLog)+96,\"native base log ABI\");\n\
         _Static_assert(sizeof(CaptureDelegate)==16,\"native capture delegate ABI\");\n\
         _Static_assert(sizeof(CallSite)==48,\"native capture site ABI\");\n\
         typedef struct { BaseLog *log; void *ctx; Memory callback; } BaseMemory;\n",
    );
    if segment {
        output.push_str(include_str!("segment/access.h"));
    }
    output.push_str(include_str!("base_access.h"));
}
