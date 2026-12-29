//! Memory for rustls and HACL*: every connection has a pool of its own, a list of blocks one after the
//! other. When a connection ends, or a call for it in tls_abort, its pool starts over as a whole.

use core::ptr::{addr_of_mut, null_mut};

use crate::image::k_memset;

/// In front of each block.
#[repr(C)]
struct Block {
    size: usize, // with this; 0: the pool's end
    taken: usize,
}

const HEAD: usize = size_of::<Block>();

/// Where tls_alloc takes memory from.
static mut POOL: *mut u8 = null_mut();

/// # Safety
/// p has been through empty.
pub unsafe fn choose(p: *mut u8) {
    unsafe { POOL = p }
}

/// Nothing of what was there stays, and memory comes from there from now on.
/// # Safety
/// p has size bytes, at a multiple of 16, and nobody uses them any more.
pub unsafe fn empty(p: *mut u8, size: usize) {
    unsafe {
        k_memset(p, 0, size);
        p.cast::<Block>().write(Block { size: size - HEAD, taken: 0 });
        p.add(size - HEAD).cast::<Block>().write(Block { size: 0, taken: 1 });
        choose(p);
    }
}

/// size bytes at a multiple of align, or 0: the first free block that is long enough. Free ones that follow each
/// other become one on the way.
/// # Safety
/// A pool has been chosen.
#[no_mangle]
pub unsafe extern "C" fn tls_alloc(size: usize, align: usize) -> *mut u8 {
    if align > HEAD || size > isize::MAX as usize {
        return null_mut();
    }
    let need = (size + HEAD).next_multiple_of(HEAD);
    unsafe {
        let mut b = addr_of_mut!(POOL).read().cast::<Block>();
        while (*b).size != 0 {
            let after = |b: *mut Block| b.byte_add((*b).size);
            if (*b).taken == 0 {
                while (*after(b)).taken == 0 {
                    (*b).size += (*after(b)).size;
                }
                if (*b).size >= need {
                    let rest = (*b).size - need;
                    if rest >= 2 * HEAD {
                        // the rest is a block of its own, if it is worth one
                        (*b).size = need;
                        after(b).write(Block { size: rest, taken: 0 });
                    }
                    (*b).taken = 1;
                    return b.add(1).cast();
                }
            }
            b = after(b);
        }
    }
    unsafe { crate::CAUSE = 0 };
    null_mut()
}

/// # Safety
/// p is tls_alloc's, and isn't used again, or 0.
#[no_mangle]
pub unsafe extern "C" fn tls_free(p: *mut u8) {
    if !p.is_null() {
        unsafe { (*p.cast::<Block>().sub(1)).taken = 0 }
    }
}
