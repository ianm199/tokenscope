//! Exact Mersenne-61 prime field F_{2^61 - 1} arithmetic and TS01 SHA-256 Fiat-Shamir Transcript.

use crate::sha256::Sha256;

pub const P: u64 = (1u64 << 61) - 1;
pub const INV2: u64 = (P + 1) / 2; // 2^60

#[inline]
pub fn add_m61(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P { s - P } else { s }
}

#[inline]
pub fn sub_m61(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + P - b }
}

#[inline]
pub fn mul_m61(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let lo = (prod as u64) & P;
    let hi = (prod >> 61) as u64;
    let s = lo + (hi & P) + (hi >> 61);
    let s = if s >= P { s - P } else { s };
    if s >= P { s - P } else { s }
}

#[inline]
pub fn pow_m61(mut base: u64, mut exp: u64) -> u64 {
    let mut res = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = mul_m61(res, base);
        }
        base = mul_m61(base, base);
        exp >>= 1;
    }
    res
}

#[inline]
pub fn inv_m61(a: u64) -> u64 {
    pow_m61(a, P - 2)
}

#[inline]
pub fn i32_m61(v: i32) -> u64 {
    if v >= 0 { v as u64 } else { P - (-(v as i64)) as u64 }
}

pub struct FiatShamirTranscript {
    h: Sha256,
    ctr: u32,
}

impl FiatShamirTranscript {
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(&(domain.len() as u32).to_le_bytes());
        h.update(domain);
        Self { h, ctr: 0 }
    }

    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        self.h.update(b"B");
        self.h.update(&(label.len() as u32).to_le_bytes());
        self.h.update(&(data.len() as u32).to_le_bytes());
        self.h.update(label);
        self.h.update(data);
        self.ctr = 0;
    }

    pub fn absorb_u64s(&mut self, label: &[u8], vals: &[u64]) {
        let mut buf = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            buf.extend_from_slice(&(v % P).to_le_bytes());
        }
        self.absorb_bytes(label, &buf);
    }

    pub fn absorb_i32s(&mut self, label: &[u8], vals: &[i32]) {
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.absorb_bytes(label, &buf);
    }

    pub fn squeeze_m61(&mut self, label: &[u8]) -> u64 {
        loop {
            let mut h = self.h.clone();
            h.update(b"S");
            h.update(&(label.len() as u32).to_le_bytes());
            h.update(&self.ctr.to_le_bytes());
            h.update(label);
            self.ctr += 1;
            let digest = h.finalize();
            let val = u64::from_le_bytes(digest[0..8].try_into().unwrap()) & P;
            if val >= 1 && val < P {
                return val;
            }
        }
    }

    pub fn squeeze_vec(&mut self, label: &[u8], n: usize) -> Vec<u64> {
        (0..n).map(|_| self.squeeze_m61(label)).collect()
    }
}

pub fn build_eq_table(r_bits: &[u64]) -> Vec<u64> {
    let mut eq = vec![1u64];
    for &rb in r_bits {
        let one_m_rb = sub_m61(1, rb);
        let half = eq.len();
        let mut next = vec![0u64; half * 2];
        for i in 0..half {
            next[i] = mul_m61(eq[i], one_m_rb);
            next[i + half] = mul_m61(eq[i], rb);
        }
        eq = next;
    }
    eq
}
