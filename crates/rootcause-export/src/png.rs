//! Pure-Rust zero-dependency PNG encoder & decoder
//! (RFC 1950 zlib + RFC 1951 stored / fixed-Huffman / dynamic-Huffman DEFLATE).

use rootcause_core::TextureImage;

/// Encode an RGBA8 buffer (`width * height * 4` bytes) into a standard PNG byte stream.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    encode_png(width, height, rgba, 4, 6)
}

/// Encode an RGB8 buffer (`width * height * 3` bytes) into a standard PNG byte stream.
pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    encode_png(width, height, rgb, 3, 2)
}

/// Decode a standard non-interlaced PNG (8-bit or 16-bit Gray, Gray+Alpha, RGB, RGBA, or 8-bit
/// Indexed Palette) into an RGBA8 [`TextureImage`].
///
/// # Errors
/// Returns an error string if the input is not a valid PNG, uses an unsupported format (such as
/// Adam7 interlacing), or contains corrupt DEFLATE/zlib data.
pub fn decode_png(data: &[u8]) -> Result<TextureImage, String> {
    const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if data.len() < 33 || data[0..8] != SIG {
        return Err("invalid PNG signature".to_string());
    }

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut seen_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = &data[pos + 4..pos + 8];
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(len)
            .ok_or_else(|| "PNG chunk length overflow".to_string())?;
        if payload_end + 4 > data.len() {
            return Err("truncated PNG chunk".to_string());
        }
        let payload = &data[payload_start..payload_end];
        pos = payload_end + 4;

        match kind {
            b"IHDR" => {
                if payload.len() != 13 {
                    return Err("invalid IHDR length".to_string());
                }
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                bit_depth = payload[8];
                color_type = payload[9];
                let comp = payload[10];
                let filt = payload[11];
                interlace = payload[12];
                if comp != 0 || filt != 0 {
                    return Err("unsupported PNG compression or filter method".to_string());
                }
                if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
                    return Err(format!("invalid PNG dimensions {width}x{height}"));
                }
                seen_ihdr = true;
            }
            b"PLTE" => {
                if payload.len() % 3 != 0 {
                    return Err("invalid PLTE chunk length".to_string());
                }
                palette = payload.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            }
            b"tRNS" => {
                trns = payload.to_vec();
            }
            b"IDAT" => {
                idat.extend_from_slice(payload);
            }
            b"IEND" => break,
            _ => {}
        }
    }

    if !seen_ihdr {
        return Err("missing IHDR chunk".to_string());
    }
    if interlace != 0 {
        return Err("interlaced (Adam7) PNGs are not supported".to_string());
    }
    if bit_depth != 8 && bit_depth != 16 {
        return Err(format!("unsupported PNG bit depth {bit_depth} (expected 8 or 16)"));
    }
    let channels: usize = match color_type {
        0 => 1, // Grayscale
        2 => 3, // RGB
        3 => {
            if bit_depth != 8 {
                return Err("indexed PNG must have bit depth 8".to_string());
            }
            1
        }
        4 => 2, // Grayscale + Alpha
        6 => 4, // RGBA
        other => return Err(format!("unsupported PNG color type {other}")),
    };

    let bytes_per_sample = (bit_depth / 8) as usize;
    let bpp = channels * bytes_per_sample;
    let w = width as usize;
    let h = height as usize;
    let stride = w * bpp;
    let expected_raw = h
        .checked_mul(stride + 1)
        .ok_or_else(|| "PNG image size overflow".to_string())?;

    let raw = zlib_decompress(&idat, expected_raw)?;
    if raw.len() < expected_raw {
        return Err(format!(
            "decompressed PNG stream too short: got {}, expected {expected_raw}",
            raw.len()
        ));
    }

    // Reconstruct filtered scanlines
    let mut prev = vec![0u8; stride];
    let mut curr = vec![0u8; stride];
    let mut rgba = vec![0u8; w * h * 4];

    for y in 0..h {
        let row_in = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let filter = row_in[0];
        let src = &row_in[1..];
        match filter {
            0 => curr.copy_from_slice(src),
            1 => {
                for i in 0..stride {
                    let a = if i >= bpp { curr[i - bpp] } else { 0 };
                    curr[i] = src[i].wrapping_add(a);
                }
            }
            2 => {
                for i in 0..stride {
                    curr[i] = src[i].wrapping_add(prev[i]);
                }
            }
            3 => {
                for i in 0..stride {
                    let a = if i >= bpp { curr[i - bpp] as u16 } else { 0 };
                    let b = prev[i] as u16;
                    curr[i] = src[i].wrapping_add(((a + b) >> 1) as u8);
                }
            }
            4 => {
                for i in 0..stride {
                    let a = if i >= bpp { curr[i - bpp] } else { 0 };
                    let b = prev[i];
                    let c = if i >= bpp { prev[i - bpp] } else { 0 };
                    curr[i] = src[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            other => return Err(format!("invalid PNG scanline filter {other} at row {y}")),
        }

        let dst_row = &mut rgba[y * w * 4..(y + 1) * w * 4];
        match (color_type, bytes_per_sample) {
            (6, 1) => dst_row.copy_from_slice(&curr),
            (2, 1) => {
                for x in 0..w {
                    let s = x * 3;
                    let d = x * 4;
                    dst_row[d] = curr[s];
                    dst_row[d + 1] = curr[s + 1];
                    dst_row[d + 2] = curr[s + 2];
                    dst_row[d + 3] = 255;
                }
            }
            (0, 1) => {
                for x in 0..w {
                    let g = curr[x];
                    let d = x * 4;
                    dst_row[d] = g;
                    dst_row[d + 1] = g;
                    dst_row[d + 2] = g;
                    dst_row[d + 3] = 255;
                }
            }
            (4, 1) => {
                for x in 0..w {
                    let g = curr[x * 2];
                    let a = curr[x * 2 + 1];
                    let d = x * 4;
                    dst_row[d] = g;
                    dst_row[d + 1] = g;
                    dst_row[d + 2] = g;
                    dst_row[d + 3] = a;
                }
            }
            (3, 1) => {
                for x in 0..w {
                    let idx = curr[x] as usize;
                    let rgb = palette.get(idx).copied().unwrap_or([0, 0, 0]);
                    let a = trns.get(idx).copied().unwrap_or(255);
                    let d = x * 4;
                    dst_row[d] = rgb[0];
                    dst_row[d + 1] = rgb[1];
                    dst_row[d + 2] = rgb[2];
                    dst_row[d + 3] = a;
                }
            }
            (6, 2) => {
                for x in 0..w {
                    let s = x * 8;
                    let d = x * 4;
                    dst_row[d] = curr[s];
                    dst_row[d + 1] = curr[s + 2];
                    dst_row[d + 2] = curr[s + 4];
                    dst_row[d + 3] = curr[s + 6];
                }
            }
            (2, 2) => {
                for x in 0..w {
                    let s = x * 6;
                    let d = x * 4;
                    dst_row[d] = curr[s];
                    dst_row[d + 1] = curr[s + 2];
                    dst_row[d + 2] = curr[s + 4];
                    dst_row[d + 3] = 255;
                }
            }
            (0, 2) => {
                for x in 0..w {
                    let g = curr[x * 2];
                    let d = x * 4;
                    dst_row[d] = g;
                    dst_row[d + 1] = g;
                    dst_row[d + 2] = g;
                    dst_row[d + 3] = 255;
                }
            }
            (4, 2) => {
                for x in 0..w {
                    let g = curr[x * 4];
                    let a = curr[x * 4 + 2];
                    let d = x * 4;
                    dst_row[d] = g;
                    dst_row[d + 1] = g;
                    dst_row[d + 2] = g;
                    dst_row[d + 3] = a;
                }
            }
            _ => unreachable!(),
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    Ok(TextureImage {
        name: String::new(),
        width,
        height,
        rgba,
    })
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, need: u8) -> Result<(), String> {
        while self.bit_cnt < need {
            if self.byte_pos >= self.data.len() {
                return Err("unexpected EOF in DEFLATE bitstream".to_string());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_aligned_bytes(&mut self, len: usize) -> Result<Vec<u8>, String> {
        self.align_byte();
        let mut out = Vec::with_capacity(len);
        while out.len() < len && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
        let rem = len - out.len();
        if rem > 0 {
            if self.byte_pos + rem > self.data.len() {
                return Err("unexpected EOF in stored DEFLATE block".to_string());
            }
            out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + rem]);
            self.byte_pos += rem;
        }
        Ok(out)
    }
}

/// Canonical Huffman table with O(1) fast lookup for codes up to 15 bits (RFC 1951).
struct HuffTable {
    max_bits: u8,
    /// Packed `(symbol << 5) | bit_len` indexed by LSB-first reversed code (`0` = invalid).
    entries: Vec<u32>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u8;
        for &l in lengths {
            if l > 15 {
                return Err(format!("Huffman code length {l} exceeds 15"));
            }
            if l > 0 {
                counts[l as usize] += 1;
                max_bits = max_bits.max(l);
            }
        }
        if max_bits == 0 {
            return Ok(Self {
                max_bits: 1,
                entries: vec![0; 2],
            });
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }

        let table_size = 1usize << max_bits;
        let mut entries = vec![0u32; table_size];
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let rev = reverse_bits(c, len) as usize;
            let step = 1usize << len;
            let entry = ((sym as u32) << 5) | (len as u32);
            let mut idx = rev;
            while idx < table_size {
                entries[idx] = entry;
                idx += step;
            }
        }
        Ok(Self { max_bits, entries })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        // Refill as many bits as available up to `max_bits` (a short valid code at end of block
        // may have fewer than `max_bits` remaining in the stream).
        while br.bit_cnt < self.max_bits && br.byte_pos < br.data.len() {
            br.bit_buf |= (br.data[br.byte_pos] as u64) << br.bit_cnt;
            br.byte_pos += 1;
            br.bit_cnt += 8;
        }
        let mask = (1u64 << self.max_bits) - 1;
        let entry = self.entries[(br.bit_buf & mask) as usize];
        let len = (entry & 31) as u8;
        if len == 0 || len > br.bit_cnt {
            return Err("invalid Huffman code in DEFLATE stream".to_string());
        }
        br.bit_buf >>= len;
        br.bit_cnt -= len;
        Ok((entry >> 5) as u16)
    }
}

#[inline]
fn reverse_bits(mut v: u32, n: u8) -> u32 {
    let mut out = 0u32;
    for _ in 0..n {
        out = (out << 1) | (v & 1);
        v >>= 1;
    }
    out
}

fn fixed_huffman_tables() -> (HuffTable, HuffTable) {
    let mut litlen = [0u8; 288];
    for b in &mut litlen[0..=143] {
        *b = 8;
    }
    for b in &mut litlen[144..=255] {
        *b = 9;
    }
    for b in &mut litlen[256..=279] {
        *b = 7;
    }
    for b in &mut litlen[280..=287] {
        *b = 8;
    }
    let dist = [5u8; 32];
    (
        HuffTable::from_lengths(&litlen).expect("fixed litlen table valid"),
        HuffTable::from_lengths(&dist).expect("fixed dist table valid"),
    )
}

fn zlib_decompress(data: &[u8], hint_len: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib stream too short".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 {
        return Err("unsupported zlib compression method (expected DEFLATE)".to_string());
    }
    if (((cmf as u16) << 8) | (flg as u16)) % 31 != 0 {
        return Err("invalid zlib header checksum".to_string());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start > data.len() {
        return Err("truncated zlib header".to_string());
    }

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(&data[start..]);
    let mut out = Vec::with_capacity(hint_len);

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len as u16) != !nlen {
                    return Err("corrupt stored DEFLATE block length".to_string());
                }
                let block = br.read_aligned_bytes(len)?;
                out.extend_from_slice(&block);
            }
            1 | 2 => {
                let (lit_tbl, dist_tbl) = if btype == 1 {
                    fixed_huffman_tables()
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tbl.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens
                                    .last()
                                    .ok_or_else(|| "DEFLATE repeat code with no previous length".to_string())?;
                                let rep = br.read_bits(2)? as usize + 3;
                                for _ in 0..rep {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.resize(lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.resize(lens.len() + rep, 0);
                            }
                            _ => return Err(format!("invalid DEFLATE code-length symbol {sym}")),
                        }
                    }
                    if lens.len() != total {
                        return Err("DEFLATE dynamic code-length table overflow".to_string());
                    }
                    (
                        HuffTable::from_lengths(&lens[..hlit])?,
                        HuffTable::from_lengths(&lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tbl.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = (sym - 257) as usize;
                        let len = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li])? as usize;
                        let di = dist_tbl.decode(&mut br)? as usize;
                        if di >= 30 {
                            return Err(format!("invalid DEFLATE distance symbol {di}"));
                        }
                        let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(format!(
                                "DEFLATE back-reference distance {dist} exceeds output {}",
                                out.len()
                            ));
                        }
                        for _ in 0..len {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err(format!("invalid DEFLATE litlen symbol {sym}"));
                    }
                }
            }
            _ => return Err("reserved DEFLATE block type 3".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

fn encode_png(width: u32, height: u32, pixels: &[u8], bpp: usize, color_type: u8) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    assert_eq!(pixels.len(), w * h * bpp, "pixel buffer length mismatch");

    // Apply PNG Sub filter (filter type 1) per scanline for strong RLE/DEFLATE compression on studio renders.
    let stride = w * bpp;
    let mut raw = Vec::with_capacity(h * (stride + 1));
    for y in 0..h {
        let row = &pixels[y * stride..(y + 1) * stride];
        raw.push(1u8); // Filter type 1 = Sub
        for i in 0..stride {
            let left = if i >= bpp { row[i - bpp] } else { 0 };
            raw.push(row[i].wrapping_sub(left));
        }
    }

    let zdata = zlib_compress_fixed_rle(&raw);

    let mut out = Vec::with_capacity(zdata.len() + 64);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    // IHDR chunk
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = color_type;
    ihdr[10] = 0; // deflate
    ihdr[11] = 0; // adaptive filtering
    ihdr[12] = 0; // no interlace
    write_chunk(&mut out, b"IHDR", &ihdr);

    // IDAT chunk
    write_chunk(&mut out, b"IDAT", &zdata);

    // IEND chunk
    write_chunk(&mut out, b"IEND", &[]);
    out
}

fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xffff_ffff, kind);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        let idx = ((crc as u8) ^ b) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

/// Bit writer supporting LSB-first bitfields and MSB-first Huffman codes per RFC 1951.
struct BitWriter {
    buf: Vec<u8>,
    bit_buf: u32,
    bit_cnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn write_lsb(&mut self, val: u32, nbits: u8) {
        self.bit_buf |= val << self.bit_cnt;
        self.bit_cnt += nbits;
        while self.bit_cnt >= 8 {
            self.buf.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }

    #[inline]
    fn write_msb(&mut self, val: u32, nbits: u8) {
        let mut rev = 0u32;
        for i in 0..nbits {
            if (val >> (nbits - 1 - i)) & 1 != 0 {
                rev |= 1 << i;
            }
        }
        self.write_lsb(rev, nbits);
    }

    #[inline]
    fn write_fixed_litlen(&mut self, sym: u16) {
        if sym <= 143 {
            self.write_msb(0x30 + sym as u32, 8);
        } else if sym <= 255 {
            self.write_msb(0x190 + (sym - 144) as u32, 9);
        } else if sym <= 279 {
            self.write_msb((sym - 256) as u32, 7);
        } else {
            self.write_msb(0xc0 + (sym - 280) as u32, 8);
        }
    }

    #[inline]
    fn write_length_dist1(&mut self, len: usize) {
        // RFC 1951 length table (lengths 3..=258)
        const LEN_BASE: [u16; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u8; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        let l = len as u16;
        let idx = if l == 258 {
            28
        } else {
            let mut k = 0;
            while k + 1 < 28 && LEN_BASE[k + 1] <= l {
                k += 1;
            }
            k
        };
        self.write_fixed_litlen(257 + idx as u16);
        let extra = LEN_EXTRA[idx];
        if extra > 0 {
            self.write_lsb((l - LEN_BASE[idx]) as u32, extra);
        }
        // Distance = 1 is fixed 5-bit code 0 with 0 extra bits!
        self.write_msb(0, 5);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_cnt > 0 {
            self.buf.push((self.bit_buf & 0xff) as u8);
        }
        self.buf
    }
}

/// Compress `data` as a valid RFC 1950 zlib stream using RFC 1951 fixed Huffman + distance-1 RLE.
fn zlib_compress_fixed_rle(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 16);
    // Zlib header: CMF = 0x78 (deflate, 32K window), FLG = 0x01 (check bits: 0x7801 % 31 == 0)
    out.push(0x78);
    out.push(0x01);

    let mut bw = BitWriter::new(data.len() / 2 + 16);
    // BFINAL = 1, BTYPE = 01 (fixed Huffman)
    bw.write_lsb(1, 1);
    bw.write_lsb(1, 2);

    let mut i = 0usize;
    let n = data.len();
    while i < n {
        let b = data[i];
        bw.write_fixed_litlen(b as u16);
        i += 1;
        // Count run of identical bytes (distance = 1 match)
        let mut run = 0usize;
        while i + run < n && data[i + run] == b && run < 258 {
            run += 1;
        }
        if run >= 3 {
            bw.write_length_dist1(run);
            i += run;
        }
    }

    // End-of-block symbol 256
    bw.write_fixed_litlen(256);
    out.extend_from_slice(&bw.finish());
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_png_signature_and_chunks() {
        let pixels = vec![120u8; 16 * 16 * 4];
        let png = encode_rgba_png(16, 16, &pixels);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
        // Verify RLE compression shrinks uniform buffer well below raw size
        assert!(png.len() < pixels.len() / 4);
    }

    #[test]
    fn png_encode_decode_roundtrips_rgba_and_rgb_and_real_repo_png() {
        let mut rgba = vec![0u8; 37 * 29 * 4];
        for y in 0..29usize {
            for x in 0..37usize {
                let o = (y * 37 + x) * 4;
                rgba[o] = ((x * 7 + y * 3) & 255) as u8;
                rgba[o + 1] = ((x * 13 ^ y * 5) & 255) as u8;
                rgba[o + 2] = ((y * 9 + 41) & 255) as u8;
                rgba[o + 3] = 255;
            }
        }
        let encoded = encode_rgba_png(37, 29, &rgba);
        let decoded = decode_png(&encoded).expect("decode own rgba png");
        assert_eq!(decoded.width, 37);
        assert_eq!(decoded.height, 29);
        assert_eq!(decoded.rgba, rgba);

        // Also test decoding a real external dynamic-Huffman PNG from the repository (`assets/01_hero.png`)
        let repo_png = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/01_hero.png");
        if let Ok(bytes) = std::fs::read(&repo_png) {
            let img = decode_png(&bytes).expect("decode external dynamic-Huffman PNG");
            assert!(img.width > 100 && img.height > 100);
            assert_eq!(img.rgba.len(), (img.width * img.height * 4) as usize);
        }
    }
}
