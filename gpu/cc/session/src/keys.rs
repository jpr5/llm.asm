//! What comes after the session: the keys of all channels, made from its secret, the encrypted
//! messages to the GPU's firmware, and a channel's own encryption and signatures.

use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use ring::{hkdf, hmac};
use zeroize::Zeroize;

use crate::{expand, spdm::Error, u32le, Cc};

type Result<T> = core::result::Result<T, Error>;

fn named(from: &[u8; 32], name: &[u8]) -> [u8; 32] {
    let mut k = [0; 32];
    expand(hkdf::HKDF_SHA256, from, &[name], &mut k);
    k
}

fn aes(key: &[u8; 32]) -> Option<LessSafeKey> {
    UnboundKey::new(&AES_256_GCM, key).ok().map(LessSafeKey::new)
}

/// A bundle of a channel's keys has the form in which NVIDIA's driver hands them out:
/// {IV, key, IV mask} for what the CPU encrypts, then the same for what it decrypts or
/// {nonce, key} for what it signs, then which of the two.
pub const BUNDLE: usize = 124;

const PAGE: usize = 4096;
const MOST_PAGES: usize = 16;
const LIMIT: u64 = 24_296_003_999; // blocks and messages, after which the driver would change a queue's keys

/// One direction of the firmware's message queue.
struct Queue {
    key: Option<LessSafeKey>,
    count: u64,
    work: u64,
    number: u32,
}

const CLOSED: Queue = Queue { key: None, count: 0, work: 0, number: 0 };

pub(crate) struct CardKeys {
    master: [u8; 32],
    seed: [u8; 32],
    opened: [u64; 3],
    to: Queue,
    from: Queue,
}

impl Drop for CardKeys {
    fn drop(&mut self) {
        self.master.zeroize();
        self.seed.zeroize();
    }
}

impl CardKeys {
    pub(crate) const fn none() -> Self {
        CardKeys { master: [0; 32], seed: [0; 32], opened: [0; 3], to: CLOSED, from: CLOSED }
    }

    /// The first 32 of the 48 bytes that the session exports.
    pub(crate) fn new(export: &[u8; 48]) -> Self {
        let mut master = [0; 32];
        master.copy_from_slice(&export[..32]);
        let queue = |name| Queue { key: aes(&named(&master, name)), ..CLOSED };
        CardKeys { master, seed: named(&master, b"ce_channel"), opened: [0; 3], to: queue(b"cpu_gsp_locked_rpc"), from: queue(b"gsp_cpu_locked_rpc") }
    }
}

impl Queue {
    fn step(&mut self, n: usize) -> Result<(&LessSafeKey, Nonce)> {
        self.count += 1;
        self.work += 1 + n as u64 / 16;
        if self.work > LIMIT {
            return Err(Error::Spent);
        }
        let mut iv = [0; 12];
        iv[..8].copy_from_slice(&self.count.to_le_bytes());
        Ok((self.key.as_ref().ok_or(Error::Call)?, Nonce::assume_unique_for_key(iv)))
    }
}

/// Where a driver version has the fields of a queue's element.
struct Layout {
    tag: usize,
    extra: usize,
    sum: usize,
    number: usize,
    body: usize,
}

const V595: Layout = Layout { tag: 0, extra: 16, sum: 32, number: 36, body: 48 };
const V610: Layout = Layout { tag: 24, extra: 40, sum: 8, number: 12, body: 56 };

fn layout(driver: u32) -> Result<&'static Layout> {
    match driver {
        595 => Ok(&V595),
        610 => Ok(&V610),
        _ => Err(Error::Call),
    }
}

fn check_sum(b: &[u8]) -> u32 {
    b.chunks_exact(4).fold(0, |x, w| x ^ u32le(w, 0))
}

fn seal(q: &mut Queue, driver: u32, b: &mut [u8], n: usize) -> Result<usize> {
    let l = layout(driver)?;
    let pages = (l.body + n).div_ceil(PAGE);
    if n < 32 || pages > MOST_PAGES || b.len() < pages * PAGE || u32le(b, l.body + 8) as usize != n {
        return Err(Error::Call);
    }
    let b = &mut b[..pages * PAGE];
    b[l.body + n..].fill(0);
    b[..l.body].fill(0);
    let mut word = |at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    word(l.number, q.number);
    word(l.extra, q.number);
    if driver == 610 {
        word(0, 0xc000_0001); // MCTP: one packet, start and end
        word(4, 0x2510_de7e); // NVIDIA's, a call to the firmware
        word(16, (pages * PAGE - l.body) as u32);
    } else {
        word(40, pages as u32);
    }
    let (head, body) = b.split_at_mut(l.body);
    let extra: [u8; 16] = head[l.extra..l.extra + 16].try_into().map_err(|_| Error::Call)?;
    let (key, nonce) = q.step(body.len())?;
    let tag = key.seal_in_place_separate_tag(nonce, Aad::from(extra), body).map_err(|_| Error::Call)?;
    head[l.tag..l.tag + 16].copy_from_slice(tag.as_ref());
    let sum = check_sum(b);
    b[l.sum..l.sum + 4].copy_from_slice(&sum.to_le_bytes());
    q.number = q.number.wrapping_add(1);
    Ok(pages)
}

fn pages(driver: u32, first: &[u8]) -> Result<usize> {
    let l = layout(driver)?;
    let n = match driver {
        610 => (l.body as u64 + u64::from(u32le(first, 16))).div_ceil(PAGE as u64),
        _ => u64::from(u32le(first, 40)),
    };
    if n == 0 || n > MOST_PAGES as u64 {
        return Err(Error::NotYet);
    }
    Ok(n as usize)
}

fn open(q: &mut Queue, driver: u32, b: &mut [u8]) -> Result<usize> {
    let l = layout(driver)?;
    if b.len() < PAGE || b.len() != pages(driver, b)? * PAGE || check_sum(b) != 0 || u32le(b, l.number) != q.number {
        return Err(Error::NotYet);
    }
    if driver == 610 && (b[0] & 15 != 1 || b[5..7] != [0xde, 0x10] || u32le(b, 16) as usize != b.len() - l.body) {
        return Err(Error::NotYet);
    }
    let (head, body) = b.split_at_mut(l.body);
    let extra: [u8; 16] = head[l.extra..l.extra + 16].try_into().map_err(|_| Error::Call)?;
    let tag: [u8; 16] = head[l.tag..l.tag + 16].try_into().map_err(|_| Error::Call)?;
    let (key, nonce) = q.step(body.len())?;
    key.open_in_place_separate_tag(nonce, Aad::from(extra), tag.into(), body, 0..).map_err(|_| Error::Record)?;
    q.number = q.number.wrapping_add(1);
    let n = u32le(body, 8) as usize;
    if n < 32 || n > body.len() {
        return Err(Error::Record);
    }
    Ok(n)
}

/// A channel's keys in use.
pub struct Channel {
    out: Way,
    back: Way,
    sign: Option<hmac::Key>,
    nonce: [u8; 32],
}

/// One direction of a channel: the first 4 bytes of the IV count the messages.
struct Way {
    key: Option<LessSafeKey>,
    iv: [u8; 12],
    mask: [u8; 12],
}

impl Way {
    fn new(b: &[u8]) -> Self {
        let (mut iv, mut key, mut mask) = ([0; 12], [0; 32], [0; 12]);
        iv.copy_from_slice(&b[..12]);
        key.copy_from_slice(&b[12..44]);
        mask.copy_from_slice(&b[44..56]);
        let w = Way { key: if key == [0; 32] { None } else { aes(&key) }, iv, mask };
        key.zeroize();
        w
    }
    fn step(&mut self) -> Result<(&LessSafeKey, Nonce)> {
        let n = u32le(&self.iv, 0).checked_add(1).ok_or(Error::Spent)?;
        self.iv[..4].copy_from_slice(&n.to_le_bytes());
        let mut iv = self.iv;
        iv.iter_mut().zip(self.mask).for_each(|(b, m)| *b ^= m);
        Ok((self.key.as_ref().ok_or(Error::Call)?, Nonce::assume_unique_for_key(iv)))
    }
}

fn code(r: Result<usize>) -> isize {
    match r {
        Ok(n) => n as isize,
        Err(e) => e as i32 as isize,
    }
}

/// Encrypts a message of `n` bytes to the firmware. It stands in `b` behind the head (48 bytes
/// for driver 595, 56 for 610), and becomes whole pages. Returns how many.
///
/// # Safety
/// `b` has `room` bytes of private memory. What is sent is a copy of it.
#[no_mangle]
pub unsafe extern "C" fn cc_queue_seal(s: &mut Cc, driver: u32, b: *mut u8, room: usize, n: usize) -> isize {
    if room < PAGE || n > MOST_PAGES * PAGE {
        return Error::Call as i32 as isize;
    }
    code(seal(&mut s.keys.to, driver, core::slice::from_raw_parts_mut(b, room), n))
}

/// How many pages a message from the firmware has, from its first page.
#[no_mangle]
pub extern "C" fn cc_queue_pages(driver: u32, first: &[u8; PAGE]) -> isize {
    code(pages(driver, first))
}

/// Decrypts a message from the firmware, copied out of shared memory: `len` bytes, whole pages.
/// Returns the message's length; it stands behind the head. `NotYet` counts nothing.
///
/// # Safety
/// `b` has `len` bytes of private memory.
#[no_mangle]
pub unsafe extern "C" fn cc_queue_open(s: &mut Cc, driver: u32, b: *mut u8, len: usize) -> isize {
    code(open(&mut s.keys.from, driver, core::slice::from_raw_parts_mut(b, len)))
}

/// The keys of the next copy channel, or new ones for one that is there. The firmware moves its
/// seed at the same moment: once for each, in the order in which it got the requests.
#[no_mangle]
pub extern "C" fn cc_copy_keys(s: &mut Cc, out: &mut [u8; BUNDLE]) {
    let k = &mut s.keys;
    out.fill(0);
    out[12..44].copy_from_slice(&named(&k.seed, b"update_key1"));
    out[68..100].copy_from_slice(&named(&k.seed, b"update_key2"));
    k.seed = named(&k.seed, b"update_keyseeed"); // so spelled
}

/// The keys for what the firmware writes to the GPU's memory for the CPU, or reads there (its
/// command 0x20800afa), which is how page tables get there. Once in a session: it is one count.
#[no_mangle]
pub extern "C" fn cc_memory_keys(s: &mut Cc, out: &mut [u8; BUNDLE]) {
    out.fill(0);
    out[12..44].copy_from_slice(&named(&s.keys.master, b"cpu_gsp_dma"));
    out[68..100].copy_from_slice(&named(&s.keys.master, b"gsp_cpu_dma"));
}

/// The keys of the next security-engine channel. `user`: 0 a program's, 1 the driver's, 2 the
/// memory scrubber's. `mask` is the firmware's for that one.
#[no_mangle]
pub extern "C" fn cc_security_keys(s: &mut Cc, user: u32, mask: &[u8; 12], out: &mut [u8; BUNDLE]) -> isize {
    let (data, sign): (&[u8], &[u8]) = match user {
        0 => (b"cpu_sec2_data_user", b"cpu_sec2_hmac_user"),
        1 => (b"cpu_sec2_data_kernel", b"cpu_sec2_hmac_kernel"),
        2 => (b"cpu_sec2_data_scrubber", b"cpu_sec2_hmac_scrubber"),
        _ => return Error::Call as i32 as isize,
    };
    let k = &mut s.keys;
    k.opened[user as usize] += 1;
    let n = k.opened[user as usize].to_le_bytes();
    out.fill(0);
    out[4..12].copy_from_slice(&n);
    out[12..44].copy_from_slice(&named(&k.master, data));
    out[44..56].copy_from_slice(mask);
    out[80..88].copy_from_slice(&n);
    out[88..120].copy_from_slice(&named(&k.master, sign));
    out[120] = 1;
    0
}

#[no_mangle]
pub extern "C" fn cc_channel_size() -> usize {
    core::mem::size_of::<Channel>()
}

/// Makes a channel from its bundle, and wipes the bundle.
///
/// # Safety
/// `c` has `cc_channel_size` bytes, 16 aligned and private.
#[no_mangle]
pub unsafe extern "C" fn cc_channel(c: *mut Channel, bundle: &mut [u8; BUNDLE]) {
    let signs = bundle[120] != 0;
    let mut nonce = [0; 32];
    nonce.copy_from_slice(&bundle[56..88]);
    c.write(Channel {
        out: Way::new(&bundle[..56]),
        back: if signs { Way { key: None, iv: [0; 12], mask: [0; 12] } } else { Way::new(&bundle[56..112]) },
        sign: signs.then(|| hmac::Key::new(hmac::HMAC_SHA256, &bundle[88..120])),
        nonce,
    });
    bundle.zeroize();
}

/// Encrypts the channel's next message in place, private memory, and gives its tag.
///
/// # Safety
/// `b` has `n` bytes.
#[no_mangle]
pub unsafe extern "C" fn cc_channel_seal(c: &mut Channel, b: *mut u8, n: usize, tag: &mut [u8; 16]) -> isize {
    code(c.out.step().and_then(|(key, nonce)| {
        let t = key.seal_in_place_separate_tag(nonce, Aad::empty(), core::slice::from_raw_parts_mut(b, n)).map_err(|_| Error::Call)?;
        tag.copy_from_slice(t.as_ref());
        Ok(0)
    }))
}

/// Decrypts the GPU's next message in place. `b` and `tag` are copies out of shared memory.
///
/// # Safety
/// `b` has `n` bytes.
#[no_mangle]
pub unsafe extern "C" fn cc_channel_open(c: &mut Channel, b: *mut u8, n: usize, tag: &[u8; 16]) -> isize {
    code(c.back.step().and_then(|(key, nonce)| {
        key.open_in_place_separate_tag(nonce, Aad::empty(), (*tag).into(), core::slice::from_raw_parts_mut(b, n), 0..).map_err(|_| Error::Record)?;
        Ok(0)
    }))
}

/// Signs an operation of the security engine: HMAC-SHA-256 over its methods and the next nonce,
/// whose first 192 bits count.
///
/// # Safety
/// `methods` has `n` bytes.
#[no_mangle]
pub unsafe extern "C" fn cc_channel_sign(c: &mut Channel, methods: *const u8, n: usize, out: &mut [u8; 32]) -> isize {
    let Some(key) = &c.sign else { return Error::Call as i32 as isize };
    let mut carry = true;
    for b in &mut c.nonce[..24] {
        if carry {
            *b = b.wrapping_add(1);
            carry = *b == 0;
        }
    }
    if carry {
        return Error::Spent as i32 as isize;
    }
    let mut m = hmac::Context::with_key(key);
    m.update(core::slice::from_raw_parts(methods, n));
    m.update(&c.nonce);
    out.copy_from_slice(m.sign().as_ref());
    0
}
