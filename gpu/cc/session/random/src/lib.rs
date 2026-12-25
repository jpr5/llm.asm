//! ring asks the crate getrandom for random numbers, and that one would ask Linux. The image
//! has no Linux, but `cc_random`. This has the one function that ring calls, and hands it on.
#![no_std]

extern "C" {
    /// 32 bytes from the CPU's random numbers. 0, or less if it has none.
    fn cc_random(out: *mut u8) -> isize;
}

pub struct Error;

pub fn getrandom(dest: &mut [u8]) -> Result<(), Error> {
    for part in dest.chunks_mut(32) {
        let mut b = [0u8; 32];
        if unsafe { cc_random(b.as_mut_ptr()) } != 0 {
            return Err(Error);
        }
        part.copy_from_slice(&b[..part.len()]);
        for x in b.iter_mut() {
            unsafe { core::ptr::write_volatile(x, 0) }
        }
    }
    Ok(())
}
