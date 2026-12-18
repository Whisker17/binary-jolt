# The input-loop recurrence with a signed division in its accumulator update.
# DIV recovers the index from 8 * index. The bare input-loop ABI checks the sum.
.option norvc
.option norelax
.text
.globl _start
_start:
    auipc sp, 0x1
    addi sp, sp, 0x60
    lui a0, 0x80000
    addiw a0, a0, -0x20
    ld a1, 0(a0)
    sd zero, 8(sp)
    beqz a1, finish
    li a2, 0
    li t2, 8
loop:
    ld a3, 8(sp)
    slli t0, a2, 3
    div t1, t0, t2
    add a3, a3, t1
    sd a3, 8(sp)
    addi a2, a2, 1
    bne a2, a1, loop
finish:
    ld a3, 8(sp)
    sd a3, 8(a0)
    .insn i 0x5B, 3, x0, x0, 0 # jolt.success
