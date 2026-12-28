//! The server's certificate: one fixed form, signed with its own key. Nobody else
//! vouches for it. A client knows the key from the evidence (docs/ATTESTATION.md, "The
//! TLS key"), or trusts this very certificate as a file.

use alloc::{format, string::String, vec, vec::Vec};

use crate::hacl::Key;

/// One DER element: its tag, its length, its content.
fn tlv(tag: u8, content: &[u8]) -> Vec<u8> {
    let n = content.len();
    let mut out = vec![tag];
    match n {
        0..=0x7f => out.push(n as u8),
        0x80..=0xff => out.extend_from_slice(&[0x81, n as u8]),
        _ => {
            out.push(0x82);
            out.extend_from_slice(&u16::try_from(n).unwrap().to_be_bytes());
        }
    }
    out.extend_from_slice(content);
    out
}

fn seq(parts: &[&[u8]]) -> Vec<u8> {
    tlv(0x30, &parts.concat())
}

const ECDSA_WITH_SHA256: &[u8] = &[0x30, 10, 6, 8, 0x2a, 0x86, 0x48, 0xce, 0x3d, 4, 3, 2];
/// SubjectPublicKeyInfo of an uncompressed point on P-256, up to the point.
const P256_POINT: &[u8] = &[
    0x30, 89, 0x30, 19, 6, 7, 0x2a, 0x86, 0x48, 0xce, 0x3d, 2, 1, 6, 8, 0x2a, 0x86, 0x48, 0xce, 0x3d, 3, 1, 7, 3, 66, 0, 4,
];
const SUBJECT_KEY_ID: &[u8] = &[6, 3, 0x55, 0x1d, 14];
const KEY_USAGE: &[u8] = &[6, 3, 0x55, 0x1d, 15];
const SUBJECT_ALT_NAME: &[u8] = &[6, 3, 0x55, 0x1d, 17];
const BASIC_CONSTRAINTS: &[u8] = &[6, 3, 0x55, 0x1d, 19];
const EXT_KEY_USAGE: &[u8] = &[6, 3, 0x55, 0x1d, 37];
const SERVER_AUTH: &[u8] = &[6, 8, 0x2b, 6, 1, 5, 5, 7, 3, 1];
const COMMON_NAME: &[u8] = &[6, 3, 0x55, 4, 3];
const CRITICAL: &[u8] = &[1, 1, 0xff];

/// Apple's clients take no certificate that lasts longer.
const DAYS: u64 = 825;

pub fn public_key_info(point: &[u8; 64]) -> Vec<u8> {
    [P256_POINT, point].concat()
}

/// Seconds since 1970 as YYYYMMDDHHMMSSZ (days to a date: Howard Hinnant's civil_from_days).
pub fn date(t: u64) -> String {
    let z = t / 86400 + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + u64::from(m <= 2);
    format!("{y:04}{m:02}{d:02}{:02}{:02}{:02}Z", t / 3600 % 24, t / 60 % 60, t % 60)
}

/// RFC 5280: two digits of the year up to 2049, four from 2050 on.
fn time(t: u64) -> Vec<u8> {
    let d = date(t);
    if d.as_str() < "2050" {
        tlv(0x17, &d.as_bytes()[2..])
    } else {
        tlv(0x18, d.as_bytes())
    }
}

/// ips: the addresses a client may reach the machine at (IPv4). now: seconds since 1970.
pub fn make(key: &Key, info: &[u8], serial: [u8; 16], ips: &[[u8; 4]], now: u64) -> Vec<u8> {
    let mut serial = serial;
    serial[0] = serial[0] & 0x3f | 0x40; // positive, and always as long
    let name = seq(&[&tlv(0x31, &seq(&[COMMON_NAME, &tlv(0x0c, b"TIE")]))]);
    let id = &crate::hacl::sha256(info)[..20];
    let mut names = tlv(0x82, b"localhost"); // through a tunnel
    for ip in ips {
        names.extend_from_slice(&tlv(0x87, ip));
    }
    let extensions = seq(&[
        // no authority: whoever trusts this file trusts this server, and nothing else its key may sign
        &seq(&[BASIC_CONSTRAINTS, CRITICAL, &tlv(4, &seq(&[]))]),
        &seq(&[KEY_USAGE, CRITICAL, &tlv(4, &[3, 2, 7, 0x80])]), // digitalSignature
        &seq(&[EXT_KEY_USAGE, &tlv(4, &seq(&[SERVER_AUTH]))]),
        &seq(&[SUBJECT_KEY_ID, &tlv(4, &tlv(4, id))]),
        &seq(&[SUBJECT_ALT_NAME, &tlv(4, &tlv(0x30, &names))]),
    ]);
    let tbs = seq(&[
        &tlv(0xa0, &[2, 1, 2]), // version 3
        &tlv(2, &serial),
        ECDSA_WITH_SHA256,
        &name,
        // an hour back: the client's clock may be behind this one
        &seq(&[&time(now.saturating_sub(3600)), &time(now + DAYS * 86400 - 3600)]),
        &name,
        info,
        &tlv(0xa3, &extensions),
    ]);
    let signature = [&[0], &key.sign_der(&tbs)[..]].concat();
    seq(&[&tbs, ECDSA_WITH_SHA256, &tlv(3, &signature)])
}
