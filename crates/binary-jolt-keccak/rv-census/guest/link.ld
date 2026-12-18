OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS {
  . = 0x80000000;
  .text : ALIGN(4) { KEEP(*(.text.entry)) *(.text .text.*) }
  .rodata : ALIGN(16) { *(.rodata .rodata.* .srodata .srodata.*) }
  .data : ALIGN(16) {
    __global_pointer$ = . + 0x800;
    *(.data .data.* .sdata .sdata.*)
  }
  .bss (NOLOAD) : ALIGN(16) { *(.bss .bss.* .sbss .sbss.* COMMON) }
  __program_end = ALIGN(., 16);
  /* Symbols reserve address ranges without materializing zero-filled ELF data. */
  __stack_top = __program_end + (DEFINED(__census_stack_bytes) ? __census_stack_bytes : 0x200000);
  __heap_start = __stack_top + 0x1000;
  __heap_end = DEFINED(__census_ram_end)
    ? MIN(__heap_start + __census_heap_bytes, __census_ram_end)
    : __heap_start + __census_heap_bytes;
  ASSERT(__heap_end >= __heap_start, "census image and stack exceed the RAM domain")
  /DISCARD/ : { *(.eh_frame .eh_frame.*) }
}
