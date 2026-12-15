/* q35blob.ld -- upstream's qwen35/bm_qwen35.ld for TIE's GPU engine: the same
 * layout at the same base, with the code alone in its pages (__tie_text_end,
 * page aligned) so that gpu/bm/engine.asm can map [base, __tie_text_end)
 * read/execute and the rest read/write, no execute. Linked with -q: the
 * relocations stay, and upstream's m3/m3_blob.py turns them into fixups. */
ENTRY(bm_qwen35_entry)
SECTIONS
{
    . = 0x400000;
    .text : {
        *(.text.entry)
        *(.text .text.*)
    }
    . = ALIGN(4096);
    __tie_text_end = .;
    .rodata : {
        *(.rodata .rodata.*)
    }
    . = ALIGN(64);
    .data : {
        *(.data .data.*)
    }
    . = ALIGN(64);
    __bss_start = .;
    .bss : {
        *(.bss .bss.*)
        *(COMMON)
    }
    . = ALIGN(4096);
    __bss_end = .;
    /DISCARD/ : {
        *(.comment)
        *(.note.*)
        *(.eh_frame*)
    }
}
