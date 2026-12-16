/* blob.ld -- the op runtime's model engine blob (the runtime, the graph
 * programs, the NVIDIA encoder, the kernel pack and upstream's GGUF reader
 * and tokenizers),
 * laid out as q35blob.ld: a fixed base, code alone in its pages up to
 * __tie_text_end, relocations kept (-q) for upstream's m3/m3_blob.py. */
ENTRY(tie_ops_entry)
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
