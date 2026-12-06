//! Ogg Opus muxing (RFC 7845): rewrap the Opus packets of a CAF file, as CoreAudio writes
//! them, into an Ogg stream (OpusHead, OpusTags, audio pages). CoreAudio encodes Opus but
//! will not write it into an Ogg container, which is what Discord voice messages use.

use anyhow::{bail, ensure, Context, Result};

/// Ogg's CRC-32: polynomial 0x04C11DB7, not reflected, zero initial value and final XOR.
fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut r = (i as u32) << 24;
            for _ in 0..8 {
                r = if r & 0x8000_0000 != 0 { (r << 1) ^ 0x04c1_1db7 } else { r << 1 };
            }
            *e = r;
        }
        t
    });
    data.iter().fold(0u32, |crc, &b| (crc << 8) ^ t[((crc >> 24) as u8 ^ b) as usize])
}

struct Caf {
    channels: u8,
    frames_per_packet: u64,
    priming: u32,
    valid_frames: u64,
    packets: Vec<Vec<u8>>,
}

fn varint(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    loop {
        let byte = *b.get(*pos).context("truncated packet table")?;
        *pos += 1;
        v = (v << 7) | (byte & 0x7f) as u64;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
}

fn parse_caf(b: &[u8]) -> Result<Caf> {
    ensure!(b.len() > 8 && &b[..4] == b"caff", "not a CAF file");
    let (mut desc, mut pakt, mut data) = (None, None, None);
    let mut o = 8;
    while o + 12 <= b.len() {
        let kind = &b[o..o + 4];
        let size = i64::from_be_bytes(b[o + 4..o + 12].try_into().unwrap());
        let start = o + 12;
        let end = if size < 0 { b.len() } else { (start + size as usize).min(b.len()) };
        match kind {
            b"desc" => desc = Some(&b[start..end]),
            b"pakt" => pakt = Some(&b[start..end]),
            b"data" => data = Some(&b[start..end]),
            _ => {}
        }
        if size < 0 {
            break;
        }
        o = end;
    }
    let desc = desc.context("CAF without desc")?;
    ensure!(desc.len() >= 32 && &desc[8..12] == b"opus", "CAF does not hold Opus");
    let fpp = u32::from_be_bytes(desc[20..24].try_into().unwrap()) as u64;
    let channels = u32::from_be_bytes(desc[24..28].try_into().unwrap());
    ensure!((1..=2).contains(&channels), "only mono or stereo Opus is supported");
    let pakt = pakt.context("CAF without packet table")?;
    ensure!(pakt.len() >= 24, "short packet table");
    let n = i64::from_be_bytes(pakt[0..8].try_into().unwrap()) as usize;
    let valid_frames = i64::from_be_bytes(pakt[8..16].try_into().unwrap()) as u64;
    let priming = i32::from_be_bytes(pakt[16..20].try_into().unwrap()).max(0) as u32;
    let data = data.context("CAF without data")?;
    ensure!(data.len() >= 4, "short data chunk");
    let audio = &data[4..]; // edit count first
    let mut pos = 24;
    let mut off = 0usize;
    let mut packets = Vec::with_capacity(n);
    for _ in 0..n {
        let size = varint(pakt, &mut pos)? as usize;
        if fpp == 0 {
            varint(pakt, &mut pos)?; // variable frames per packet: not produced by CoreAudio's Opus encoder
            bail!("variable-duration Opus packets are not supported");
        }
        ensure!(off + size <= audio.len(), "packet table points past the audio data");
        packets.push(audio[off..off + size].to_vec());
        off += size;
    }
    Ok(Caf { channels: channels as u8, frames_per_packet: fpp, priming, valid_frames, packets })
}

fn page(out: &mut Vec<u8>, flags: u8, granule: u64, serial: u32, seq: u32, packets: &[&[u8]]) {
    let mut lacing = vec![];
    for p in packets {
        let mut left = p.len();
        loop {
            let seg = left.min(255);
            lacing.push(seg as u8);
            left -= seg;
            if seg < 255 {
                break;
            }
        }
    }
    let start = out.len();
    out.extend(b"OggS");
    out.push(0);
    out.push(flags);
    out.extend(granule.to_le_bytes());
    out.extend(serial.to_le_bytes());
    out.extend(seq.to_le_bytes());
    out.extend([0u8; 4]);
    out.push(lacing.len() as u8);
    out.extend(&lacing);
    for p in packets {
        out.extend(*p);
    }
    let crc = crc32(&out[start..]);
    out[start + 22..start + 26].copy_from_slice(&crc.to_le_bytes());
}

/// Convert a CoreAudio Opus CAF into an Ogg Opus file.
pub fn caf_opus_to_ogg(caf: &[u8]) -> Result<Vec<u8>> {
    let c = parse_caf(caf)?;
    let serial = 0x4275_6572; // "Buer"
    let mut out = Vec::new();
    let mut head = b"OpusHead".to_vec();
    head.push(1);
    head.push(c.channels);
    head.extend((c.priming as u16).to_le_bytes());
    head.extend(48_000u32.to_le_bytes());
    head.extend(0i16.to_le_bytes());
    head.push(0);
    page(&mut out, 0x02, 0, serial, 0, &[&head]);
    let vendor = b"buer";
    let mut tags = b"OpusTags".to_vec();
    tags.extend((vendor.len() as u32).to_le_bytes());
    tags.extend(vendor);
    tags.extend(0u32.to_le_bytes());
    page(&mut out, 0, 0, serial, 1, &[&tags]);
    // Audio pages of up to ~50 packets (1 s) each; a page may hold at most 255 lacing values.
    let end_granule = c.priming as u64 + c.valid_frames;
    let mut seq = 2;
    let mut granule = 0u64;
    let total = c.packets.len();
    let mut i = 0;
    while i < total {
        let mut group: Vec<&[u8]> = vec![];
        let mut segs = 0;
        while i < total && group.len() < 50 {
            let need = c.packets[i].len() / 255 + 1;
            if segs + need > 255 {
                break;
            }
            segs += need;
            group.push(&c.packets[i]);
            i += 1;
        }
        ensure!(!group.is_empty(), "Opus packet too large for one Ogg page");
        granule += group.len() as u64 * c.frames_per_packet;
        let last = i == total;
        let g = if last { end_granule.min(granule) } else { granule };
        page(&mut out, if last { 0x04 } else { 0 }, g, serial, seq, &group);
        seq += 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_ogg_reference() {
        // CRC of "OggS" with Ogg's polynomial (independently computed).
        assert_eq!(crc32(b"OggS"), 0x5fb0_a94f);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn varints() {
        let b = [0x24, 0x81, 0x00, 0x7f];
        let mut p = 0;
        assert_eq!(varint(&b, &mut p).unwrap(), 0x24);
        assert_eq!(varint(&b, &mut p).unwrap(), 128);
        assert_eq!(varint(&b, &mut p).unwrap(), 127);
    }
}
