use core::arch::aarch64::{
    uint16x8_t, uint32x4_t, uint8x16_t, uint8x16x2_t, vcgtq_u8, vdupq_n_u8, vget_high_u8,
    vget_low_u16, vget_low_u8, vld1q_u16, vld1q_u8, vmaxvq_u8, vmovl_u8, vmull_high_u16, vmull_u16,
    vmulq_u16, vpaddq_u32, vqaddq_u16, vqtbl1q_u8, vqtbl2q_u8, vst1q_u16, vst1q_u32, vsubq_u8,
    vuzp1q_u16, vuzp2q_u16,
};

use crate::TimestampError;

#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_seconds(ascii: &mut &[u8]) -> Result<i64, TimestampError> {
    const LOWER_BOUND: [u8; 16] = *b"00000000000000::";

    const UPPER_BOUND: [u8; 16] = [
        9, 9, 9, 9, // Year
        1, 9, // Month
        3, 9, // Day
        2, 9, // Hour
        5, 9, // Minute
        5, 9, // Second
        0, 0,
    ];

    const MULT_10: [u8; 16] = [10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 0, 0];

    // Gather table for `vqtbl2q_u8`. Indices 0..=15 select from `vec0` (bytes
    // 0..16 of input); indices 16..=31 select from `vec1` (bytes 3..19 of
    // input, loaded at offset 3 so that the high indices stay in-range).
    //   source byte 17 -> vec1[14] -> index 16+14 = 30
    //   source byte 18 -> vec1[15] -> index 16+15 = 31
    //   source byte 16 -> vec1[13] -> index 16+13 = 29
    const SHUFFLE: [u8; 16] = [
        0, 1, 2, 3, // Year
        5, 6, // Month
        8, 9, // Day
        11, 12, // Hour
        14, 15, // Minute
        30, 31, // Second  (source bytes 17,18)
        13, // first colon
        29, // last colon (source byte 16)
    ];

    unsafe {
        // YYYY-MM-DDTHH:MM:SS
        if ascii.len() < 20 || !matches!(ascii[10], b'T' | b't') {
            return Err(TimestampError::InvalidFormat);
        }
        let vec0 = vld1q_u8(ascii.as_ptr());
        let vec1 = vld1q_u8(ascii.as_ptr().add(3));
        let table = uint8x16x2_t(vec0, vec1);
        let shuffle = vld1q_u8(SHUFFLE.as_ptr());
        let mut tmp = vqtbl2q_u8(table, shuffle);

        let lower_bound = vld1q_u8(LOWER_BOUND.as_ptr());
        let upper_bound = vld1q_u8(UPPER_BOUND.as_ptr());

        // value sanity check
        tmp = vsubq_u8(tmp, lower_bound);
        let higher = vcgtq_u8(tmp, upper_bound);

        if vmaxvq_u8(higher) != 0 {
            return Err(TimestampError::InvalidFormat);
        }

        let mult_10 = vld1q_u8(MULT_10.as_ptr());

        let tmp = maddubs_neon(tmp, mult_10);

        let mut res: [u8; 16] = [0u8; 16];
        vst1q_u16(res.as_mut_ptr().cast(), tmp);

        let year = res[0] as i32 * 100 + res[2] as i32;

        *ascii = &ascii[19..];

        Ok(crate::jsondec_unixtime(
            year,
            res[4] as i32,
            res[6] as i32,
            res[8] as i32,
            res[10] as i32,
            res[12] as i32,
        ))
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn decode_nanos(padded: &[u8; 16]) -> Result<u32, TimestampError> {
    const SPREAD: [u8; 16] = [255, 0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 255, 255, 255];
    const MULT_100_10: [u8; 16] = [0, 100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1];
    const MULT_1000: [u16; 8] = [1000, 1000, 1000, 1000, 1, 1, 0, 0];

    unsafe {
        let digits = vsubq_u8(vld1q_u8(padded.as_ptr()), vdupq_n_u8(b'0'));
        if vmaxvq_u8(digits) > 9 {
            return Err(TimestampError::InvalidFormat);
        }

        let tmp = vqtbl1q_u8(digits, vld1q_u8(SPREAD.as_ptr()));
        let tmp = maddubs_neon(tmp, vld1q_u8(MULT_100_10.as_ptr()));
        let tmp = madd_neon(tmp, vld1q_u16(MULT_1000.as_ptr()));

        let mut out: [u32; 4] = [0; 4];
        vst1q_u32(out.as_mut_ptr(), tmp);

        Ok(out[0] * 1000 + out[1] + out[2])
    }
}

/// Multiplies corresponding pairs of packed 8-bit unsigned integer
/// values contained in the first source operand and packed 8-bit unsigned
/// integer values contained in the second source operand, add pairs of
/// contiguous products with unsigned saturation, and writes the 16-bit sums to
/// the corresponding bits in the destination.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn maddubs_neon(a: uint8x16_t, b: uint8x16_t) -> uint16x8_t {
    #[allow(unused_unsafe)]
    unsafe {
        let tl = vmulq_u16(vmovl_u8(vget_low_u8(a)), vmovl_u8(vget_low_u8(b)));
        let th = vmulq_u16(vmovl_u8(vget_high_u8(a)), vmovl_u8(vget_high_u8(b)));
        vqaddq_u16(vuzp1q_u16(tl, th), vuzp2q_u16(tl, th))
    }
}

/// Multiplies and then horizontally add signed 16 bit integers in `a` and `b`.
///
/// Multiplies packed signed 16-bit integers in `a` and `b`, producing
/// intermediate signed 32-bit integers. Horizontally add adjacent pairs of
/// intermediate 32-bit integers.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn madd_neon(a: uint16x8_t, b: uint16x8_t) -> uint32x4_t {
    #[allow(unused_unsafe)]
    unsafe {
        let low = vmull_u16(vget_low_u16(a), vget_low_u16(b));
        let high = vmull_high_u16(a, b);

        vpaddq_u32(low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_seconds() {
        let s = "2026-02-25T14:30:00Z";
        let input = &mut s.as_bytes();
        assert_eq!(unsafe { decode_seconds(input).unwrap() }, 1772029800);
        assert_eq!(input, b"Z");
    }

    #[test]
    fn test_decode_seconds_invalid_chars() {
        let s = "20/6-02-25T14:30:00Z";
        let input = &mut s.as_bytes();
        assert!(unsafe { decode_seconds(input).is_err() });

        let s = "20:6-02-25T14:30:00Z";
        let input = &mut s.as_bytes();
        assert!(unsafe { decode_seconds(input).is_err() });
    }
}
