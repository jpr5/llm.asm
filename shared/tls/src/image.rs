//! HTTPS in the image, between its TCP (tcp.asm, tcp.s) and its HTTP (http.asm, http.s), which call what is
//! `extern "C"` here:
//!
//!   Tcb.rx, what TCP received, encrypted  -> tls_pump -> Link.text, the request, which HTTP reads (tls_text)
//!   tcp_write(text)                       -> tls_tx   -> Tcb.tx, for TCP to send
//!
//! Every connection has a pool of memory of its own (pool.rs). Rust can't go on after a fault or without
//! memory: such a call ends in tls_abort, which goes back to where `guarded` was called (the platform's
//! tls.asm or tls.s). The connection is reset, and its pool starts over. Nothing else is touched: the server's
//! settings, which all connections read, are in another pool and don't change.
//!
//! All of it runs on the boot core, between two steps of the engine. So no more than TURNS handshakes go
//! on in each round (tls_turn): a signature for each of 32 connections in one round would hold up everybody's
//! answers. One alone would be too few: a step can take seconds, and 32 clients who come together would wait
//! for 64 of them.

use alloc::boxed::Box;
use core::ffi::{c_char, c_void, CStr};
use core::ptr::{addr_of, addr_of_mut, null, null_mut};
use core::{mem::offset_of, slice};

use crate::{hacl, pool, random, Conn, Next, Server, CAUSE, MORE};

// The platform's tls.asm and tls.s compare their own numbers with these.
const CONNS: usize = 32; // TCP_MAX_CONN
const RAW: usize = 131_072; // TCP_RAW_SIZE: Tcb.rx has room for a window and a record
const TX: usize = 65_536; // TCP_TX_SIZE
const TEXT: usize = 1_114_112; // TCP_RX_SIZE: one request
const _: () = assert!(size_of::<Tcb>() == 128 && offset_of!(Tcb, rx) == 64 && offset_of!(Tcb, tx_len) == 88 && offset_of!(Tcb, start) == 104);

const TURNS: usize = 4; // handshakes in one round, each under 1 ms
const ANSWER: usize = 8192; // room for all that one step can say: a handshake's answer, under 2 kB, or an alert
const WINDOW: usize = 4096; // less room than this in Tcb.rx, and the client may have stopped sending
const LAST: usize = 2048; // of Tcb.tx, kept free for the last word (tls_bye) and an alert
/// A connection takes 19 kB; an upload one record of 16 kB more. tls_pool_size says how much of it is used.
const POOL: usize = 98_304;

/// A TCP connection.
#[repr(C)]
pub struct Tcb {
    state: u32,
    flags: u32,
    _tcp: [u64; 7],
    rx: *mut u8,
    rx_len: usize,
    tx: *mut u8, // up to tx_len it is to be sent
    tx_len: usize,
    _http: u64,
    start: u64, // H_START: from when HTTP's READ_TIMEOUT_S counts
    _more: [u64; 2],
}
const NS_TLS: usize = 23; // NS_TLS_MEMORY, and as CAUSE goes on
const WHY_TLS: u32 = 5; // the same, for a connection in its handshake; 3 more after it
const TS_OPEN: u32 = 2;
const TF_FIN_RCVD: u32 = 1; // the other side has closed its half
const TF_ACK_NOW: u32 = 8;
const TF_DEAD: u32 = 16; // reset, or given up

/// What we know of it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Link {
    conn: *mut Conn,
    state: u64,
    text: *mut u8, // room bytes: the request, text_len of it so far
    text_len: usize,
    pool: *mut u8,
    turns: u64,  // the turns its handshake has had, up to 2
    seen: usize, // rx_len after its last turn: only more is a reason for another
    room: usize, // TEXT, or that of a large buffer (tls_room)
}
const HELLO: u64 = 1; // in its handshake
const OPEN: u64 = 2;
const OVER: u64 = 3; // and 0: nobody has looked at it

extern "C" {
    static mut g_tcbs: [Tcb; CONNS];
    static g_net_ip: u32;
    static mut g_net_stat: [u64; 26]; // the counters in /v1/internal/boot,
    static mut g_tcp_why: u32; // and why the next reset is sent, for the console
    static g_md_public: u32; // the address that the cloud gives the machine on the outside, or 0
    static tls_pool_size: usize;
    static tls_cpu_name: [c_char; 0];
    /// Calls f(a), and comes back when it does or when it ends in tls_abort. Clears the stack that was used.
    fn tls_guard(f: extern "C" fn(*mut c_void), a: *mut c_void);
    pub fn k_memset(p: *mut u8, byte: i32, n: usize); // not one that the compiler knows, and may leave out
    fn plat_alloc(n: usize) -> *mut u8;
    fn plat_client_ns() -> u64; // the clock of H_START and every other time that a client has; the plain one runs on in an engine's step
    fn plat_fatal(why: *const c_char) -> !;
    fn kputs(s: *const c_char);
    fn kputu(n: u64);
    fn kputx(n: u64);
    fn tcp_flush(t: *mut Tcb);
    fn tcp_reset(t: *mut Tcb);
}

#[no_mangle] // (for tests/tls_image.c)
static mut g_tls: [Link; CONNS] =
    [Link { conn: null_mut(), state: 0, text: null_mut(), text_len: 0, pool: null_mut(), turns: 0, seen: 0, room: 0 }; CONNS];
static mut OWN: [*mut u8; CONNS] = [null_mut(); CONNS]; // each Link.text as tls_init made it
/// The public half of the server's key, as a SubjectPublicKeyInfo: what the image measures.
#[no_mangle]
static mut g_tls_info: [u8; 91] = [0; 91];
static mut SERVER: *mut Server = null_mut();
/// The key and the server's settings, for good. In the image itself: there is no plat_alloc yet when they are made.
static mut KEEP: [u128; POOL / 16] = [0; POOL / 16];
static mut TURN: u32 = 0; // a bit for each connection whose handshake goes on in this round,
static mut WHO: usize = 0; // and the number of the last one

const NO_KEY: &CStr = c"tls: the key or the certificate could not be made\n";

/// What f returns, or None if it ended in tls_abort. The stack that it has used is cleared: HACL* leaves expanded
/// keys there, and a signature its nonce.
fn guarded<R, F: FnOnce() -> R>(f: F) -> Option<R> {
    extern "C" fn run<R, F: FnOnce() -> R>(a: *mut c_void) {
        let a = unsafe { &mut *a.cast::<(Option<F>, Option<R>)>() };
        a.1 = a.0.take().map(|f| f());
    }
    let mut a = (Some(f), None);
    unsafe { CAUSE = 2 };
    unsafe { tls_guard(run::<R, F>, addr_of_mut!(a).cast()) };
    a.1
}

/// Which connection this is, and what there is of it.
fn at<'a>(t: *mut Tcb) -> (usize, &'a mut Tcb, &'a mut Link) {
    unsafe {
        let i = t.offset_from(addr_of!(g_tcbs).cast()) as usize % CONNS;
        (i, &mut *t, &mut *addr_of_mut!(g_tls).cast::<Link>().add(i))
    }
}

/// The server's key: new at every start, nowhere but in this machine's memory. 0, or why there can't be any HTTPS, a
/// text for the console. Before ExitBootServices: its public half is measured next, and the firmware's random numbers end there.
#[no_mangle]
extern "C" fn tls_key() -> *const c_char {
    unsafe { pool::empty(addr_of_mut!(KEEP).cast(), POOL) };
    let made = guarded(|| {
        random::start()?;
        let (server, info) = Server::new();
        unsafe { g_tls_info = info };
        Some(Box::into_raw(Box::new(server)))
    });
    match made {
        Some(Some(server)) => {
            unsafe { SERVER = server };
            null()
        }
        Some(None) => c"tls: neither this CPU nor its firmware has random numbers (RDSEED, RDRAND, RNDR; EFI_RNG_PROTOCOL), and HTTPS needs them\n".as_ptr(),
        None => NO_KEY.as_ptr(),
    }
}

/// The certificate, now that the address is known, and every connection's buffers. Stops the machine if it can't: it would
/// be open to everybody on the way.
#[no_mangle]
extern "C" fn tls_init() {
    unsafe {
        for (i, l) in slice::from_raw_parts_mut(addr_of_mut!(g_tls).cast::<Link>(), CONNS).iter_mut().enumerate() {
            (l.text, l.pool, l.room) = (plat_alloc(TEXT), plat_alloc(tls_pool_size), TEXT);
            *addr_of_mut!(OWN).cast::<*mut u8>().add(i) = l.text;
            if l.text.is_null() || l.pool.is_null() {
                plat_fatal(c"tls: not enough memory\n".as_ptr());
            }
        }
        pool::choose(addr_of_mut!(KEEP).cast());
        let ips = [g_net_ip.to_ne_bytes(), g_md_public.to_ne_bytes()];
        let n = if g_md_public == 0 || g_md_public == g_net_ip { 1 } else { 2 };
        let info = addr_of!(g_tls_info).read();
        let made = guarded(|| ((*SERVER).certificate(&ips[..n]).len(), hacl::sha256(&info)));
        let Some((len, sha)) = made else { plat_fatal(NO_KEY.as_ptr()) };
        kputs(c"tls: HTTPS only, TLS 1.3. The certificate, made at this start: ".as_ptr());
        kputu(len as u64);
        kputs(c" bytes\ntls: random numbers: ".as_ptr());
        kputs(if random::cpu() != 0 {
            addr_of!(tls_cpu_name).cast()
        } else {
            c"the firmware's at this start (EFI_RNG_PROTOCOL), and HMAC_DRBG from them\n".as_ptr()
        });
        // what the evidence has. The console is the cloud's: where nobody signs evidence, it still shows whose machine answers
        kputs(c"tls: the key's SHA-256: ".as_ptr());
        for w in sha.chunks_exact(8) {
            kputx(u64::from_be_bytes(w.try_into().unwrap()));
        }
        kputs(c"\n".as_ptr());
    }
}

/// The first look at a connection. 0, or 1: no.
#[no_mangle]
extern "C" fn tls_new(t: *mut Tcb) -> usize {
    let (_, _, l) = at(t);
    (l.state, l.text_len, l.turns, l.seen) = (0, 0, 0, 0);
    unsafe { pool::empty(l.pool, tls_pool_size) };
    let Some(c) = guarded(|| Box::into_raw(Box::new(Conn::new(unsafe { &*SERVER })))) else {
        count();
        return 1;
    };
    (l.conn, l.state) = (c, HELLO);
    0
}

/// At the start of a round: the next TURNS connections after the last one whose handshakes have something new to read.
#[no_mangle]
extern "C" fn tls_turn() {
    let (mut turn, mut who) = (0u32, unsafe { WHO });
    for _ in 0..CONNS {
        who = (who + 1) % CONNS;
        let (_, t, l) = at(unsafe { addr_of_mut!(g_tcbs).cast::<Tcb>().add(who) });
        if l.state == HELLO && t.state == TS_OPEN && t.rx_len != l.seen {
            turn |= 1 << who;
            unsafe { WHO = who };
            if turn.count_ones() as usize == TURNS {
                break;
            }
        }
    }
    unsafe { TURN = turn };
}

/// What TCP has, as far as it goes. 1: there may be more of the request (tls_text); 0: not yet; 2: not yet, and not
/// for want of the client: its handshake waits for a turn, or the rest of what it sent does; -1: the connection is over.
#[no_mangle]
extern "C" fn tls_pump(t: *mut Tcb) -> isize {
    let (i, tcb, l) = at(t);
    if l.state != HELLO && l.state != OPEN {
        return -1;
    }
    let idle = isize::from(l.state == OPEN);
    if tcb.rx_len == 0 {
        return idle;
    }
    if l.state == HELLO {
        if tcb.rx_len == l.seen {
            return idle; // nothing new: it's the client that keeps us waiting
        }
        if unsafe { TURN } >> i & 1 == 0 {
            // The client's time begins when it is its turn again. Twice, as a handshake takes: not for one
            // that comes byte by byte
            if l.turns >= 2 {
                return idle;
            }
            tcb.start = unsafe { plat_client_ns() };
            return 2;
        }
        l.turns = (l.turns + 1).min(2);
    }
    if tcb.tx_len > TX - ANSWER {
        return idle;
    }
    unsafe { pool::choose(l.pool) };
    let step = guarded(|| unsafe {
        let received = slice::from_raw_parts_mut(tcb.rx, tcb.rx_len);
        let out = slice::from_raw_parts_mut(tcb.tx.add(tcb.tx_len), ANSWER);
        (*l.conn).step(received, out, slice::from_raw_parts_mut(l.text.add(l.text_len), l.room - l.text_len))
    });
    let Some(step) = step else { return reset(t) };
    // what it took leaves the front of the buffer
    let full = tcb.rx_len > RAW - WINDOW;
    tcb.rx_len -= step.used;
    l.seen = tcb.rx_len;
    if step.used != 0 {
        unsafe { tcb.rx.copy_from(tcb.rx.add(step.used), tcb.rx_len) };
    }
    l.text_len += step.text;
    if full && tcb.rx_len <= RAW - WINDOW {
        tcb.flags |= TF_ACK_NOW; // TCP has told the client to wait, and doesn't say by itself that there is room again
    }
    if step.out != 0 || tcb.flags & TF_ACK_NOW != 0 {
        tcb.tx_len += step.out;
        unsafe { tcp_flush(t) };
    }
    match step.next {
        Next::Failed => {
            l.state = OVER; // the alert is on its way
            return -1;
        }
        Next::Wait if tcb.rx_len >= RAW => return reset(t), // full, and no record in it: can't be
        Next::Wait => return 0,
        Next::Ended => tcb.flags |= TF_FIN_RCVD, // as when TCP's other end has closed its half
        Next::Open | Next::Full => {}
    }
    l.state = OPEN;
    // The client has closed its half, and not all that it sent has been read: HTTP would take the request for cut off
    if step.more && tcb.flags & TF_FIN_RCVD != 0 { 2 } else { 1 }
}

/// One more that was given up, by its cause.
fn count() {
    unsafe {
        let n = addr_of_mut!(g_net_stat).cast::<u64>().add(NS_TLS + CAUSE);
        *n = (*n).wrapping_add(1);
    }
}

fn reset(t: *mut Tcb) -> isize {
    let (_, _, l) = at(t);
    count();
    unsafe { g_tcp_why = WHY_TLS + CAUSE as u32 + if l.state == HELLO { 0 } else { 3 } };
    l.state = OVER;
    unsafe { tcp_reset(t) };
    -1
}

#[repr(C)]
struct Text(*const u8, usize);

/// The request as far as it came, and its length.
#[no_mangle]
extern "C" fn tls_text(t: *mut Tcb) -> Text {
    let (_, _, l) = at(t);
    Text(l.text, l.text_len)
}

/// What tcp_write is in these images: how many of the n bytes were taken. Less than all only when Tcb.tx is full.
#[no_mangle]
extern "C" fn tls_tx(t: *mut Tcb, text: *const u8, n: usize) -> usize {
    let (_, tcb, l) = at(t);
    if n == 0 || tcb.flags & TF_DEAD != 0 {
        return 0;
    }
    unsafe { CAUSE = 2 }; // of a reset for a connection that isn't open
    let mut left = unsafe { slice::from_raw_parts(text, n) };
    while !left.is_empty() {
        // as much as fits, with room kept for the last word and an alert
        let room = (TX - LAST).saturating_sub(tcb.tx_len);
        let k = room.saturating_sub(2 * MORE).min(16384).min(left.len());
        if k == 0 {
            break;
        }
        if l.state != OPEN || !say(tcb, l, &left[..k], false, room) {
            reset(t); // nobody to say it to: never in the clear
            return 0;
        }
        left = &left[k..];
    }
    if left.len() < n {
        unsafe { tcp_flush(t) };
    }
    n - left.len()
}

/// Encrypts text behind what Tcb.tx has. end: and no more comes. false: it failed.
fn say(t: &mut Tcb, l: &mut Link, text: &[u8], end: bool, room: usize) -> bool {
    unsafe { pool::choose(l.pool) };
    let out = unsafe { slice::from_raw_parts_mut(t.tx.add(t.tx_len), room) };
    let len = guarded(|| unsafe { (*l.conn).write(text, end, out) }).unwrap_or(0);
    t.tx_len += len;
    len != 0
}

/// tcp_close is about to end the connection. Without this word the other side can't tell the end of an answer from
/// one that was cut off. Then tls_forget.
#[no_mangle]
extern "C" fn tls_bye(t: *mut Tcb) {
    let (_, tcb, l) = at(t);
    if l.state == OPEN && tcb.flags & TF_DEAD == 0 {
        let room = TX - tcb.tx_len;
        if !say(tcb, l, &[], true, room) {
            count();
        }
    }
    tls_forget(t);
}

/// The connection's request goes on in this buffer, which has more room (tcp.asm's big_take): until tls_forget.
#[no_mangle]
extern "C" fn tls_room(t: *mut Tcb, text: *mut u8, room: usize) {
    let (_, _, l) = at(t);
    if room < l.text_len || l.state == OVER {
        return;
    }
    unsafe {
        text.copy_from_nonoverlapping(l.text, l.text_len);
        k_memset(l.text, 0, (l.text_len + RAW).min(l.room));
    }
    (l.text, l.room) = (text, room);
}

/// The connection is over, and HTTP is done with it (tls_bye, tcp_abort). Its keys and its request go now, not when
/// somebody else takes the place. The request is in Link.text, and in Tcb.rx too, where it was decrypted in place.
#[no_mangle]
extern "C" fn tls_forget(t: *mut Tcb) {
    let (i, tcb, l) = at(t);
    if l.state == 0 {
        return;
    }
    (l.conn, l.state) = (null_mut(), OVER);
    unsafe {
        pool::empty(l.pool, tls_pool_size);
        k_memset(tcb.rx, 0, RAW);
        // a call that ended in tls_abort may have written more than was counted, but no more than Tcb.rx holds
        k_memset(l.text, 0, (l.text_len + RAW).min(l.room));
        (l.text, l.room) = (*addr_of!(OWN).cast::<*mut u8>().add(i), TEXT); // (a large buffer is somebody else's now)
    }
    l.text_len = 0;
}
