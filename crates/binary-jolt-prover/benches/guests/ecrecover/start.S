.section .text.start,"ax",@progbits
.option norvc
.option norelax
.globl _start
.type _start,@function
_start:
    lla sp, __stack_top
    andi sp, sp, -16
    lla gp, __global_pointer$
    call guest_main
    ebreak
.size _start, .-_start
