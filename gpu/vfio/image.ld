/* gpu/vfio/image.ld -- the linux-vfio platform's image: TIE's GPU image as
 * a flat position-independent file, the layout of x86/baremetal/platform/
 * link.ld without the PE header (gpu/vfio/loader.asm places it, applies the
 * R_X86_64_RELATIVE entries and calls lv_entry).
 *
 * The loader puts [0, _erodata) (header, code, constants, relocations) in
 * ordinary pages just below a 1 GiB hugepage, and [_erodata, _end) (data and
 * bss) at the start of the hugepage, which it has moved to VA == PA: the
 * driver's data and bss hold what the GPU reads and writes by address
 * (GMMU tables, instance blocks, push buffers, the booter's images), and the
 * GPU sees physical memory (noiommu) or VA == IOVA (an IOMMU, type1).
 * The header gives the loader the offsets it needs.
 */
OUTPUT_FORMAT("elf64-x86-64")
ENTRY(lv_entry)
PHDRS
{
        text PT_LOAD FLAGS(5);
        data PT_LOAD FLAGS(6);
}
SECTIONS
{
        . = 0;
        .lvhdr : {
                _image_base = .;
                QUAD(0x31474D4956454954)        /* "TIEVIMG1" */
                QUAD(lv_entry)
                QUAD(_etext)
                QUAD(_erodata)
                QUAD(_edata)
                QUAD(_end)
                QUAD(_rela)
                QUAD(_erela)
        } :text
        . = ALIGN(0x1000);
        _text = .;
        .text : { *(.text .text.*) } :text
        . = ALIGN(0x1000);
        _etext = .;
        _data = .;
        .rodata : { *(.wconst) *(.rodata .rodata.*) } :data
        .dynamic : { *(.dynamic) }
        .dynsym : { *(.dynsym) }
        .dynstr : { *(.dynstr) }
        .hash : { *(.hash) }
        .gnu.hash : { *(.gnu.hash) }
        .rela.dyn : { _rela = .; *(.rela .rela.*) _erela = .; }
        . = ALIGN(0x1000);
        _erodata = .;
        .data : { *(.data .data.*) *(.got .got.plt) }
        . = ALIGN(0x1000);
        _edata = .;
        .bss : { *(.bss .bss.*) *(COMMON) }
        . = ALIGN(0x1000);
        _end = .;
        /DISCARD/ : { *(.note .note.*) *(.comment) *(.eh_frame) *(.interp) }
}
