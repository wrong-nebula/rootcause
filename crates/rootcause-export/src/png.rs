//! Pure-Rust zero-dependency PNG encoder (RFC 1950 zlib + RFC 1951 fixed-Huffman DEFLATE + RLE).

/// Encode an RGBA8 buffer (`width * height * 4` bytes) into a standard PNG byte stream.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    encode_png(width, height, rgba, 4, 6)
}

/// Encode an RGB8 buffer (`width * height * 3` bytes) into a standard PNG byte stream.
pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    encode_png(width, height, rgb, 3, 2)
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
}
