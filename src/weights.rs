//! (De)serialisation of a layer's float arrays (weights, biases, constants).
//!
//! In the model JSON each array is a string holding the base64 encoding
//! (standard alphabet, `=` padding) of the floats as little-endian `f32`
//! bytes: about 5.3 bytes per value instead of the ~20 of a decimal float,
//! and much faster to decode than parsing text. Plain number lists are not
//! accepted.
//!
//! Fields opt in with `#[serde(with = "crate::weights::f32_vec")]` (or
//! `f32_vecs` for a list of arrays, `f32_vec_opt` for an optional one).

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::ser::{SerializeSeq, Serializer};
use std::fmt;

/// `#[serde(with = ...)]` module for a `Vec<f32>` stored as a base64 string.
pub(crate) mod f32_vec {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(values: &[f32], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&encode_base64(values))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f32>, D::Error> {
        deserializer.deserialize_str(F32VecVisitor)
    }
}

/// `#[serde(with = ...)]` module for an optional `Vec<f32>` stored as a
/// base64 string. Use it with `#[serde(default)]` (absent field = `None`)
/// and `skip_serializing_if = "Option::is_none"`.
pub(crate) mod f32_vec_opt {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(values: &Option<Vec<f32>>, serializer: S) -> Result<S::Ok, S::Error> {
        match values {
            Some(values) => f32_vec::serialize(values, serializer),
            None => serializer.serialize_none(),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Vec<f32>>, D::Error> {
        f32_vec::deserialize(deserializer).map(Some)
    }
}

/// `#[serde(with = ...)]` module for a `Vec<Vec<f32>>` stored as a list of
/// base64 strings.
pub(crate) mod f32_vecs {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(lists: &[Vec<f32>], serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(lists.len()))?;
        for values in lists {
            seq.serialize_element(&encode_base64(values))?;
        }
        seq.end()
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Vec<f32>>, D::Error> {
        super::deserialize_lists(deserializer)
    }
}

/// Deserialises a list of base64 float arrays.
fn deserialize_lists<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Vec<f32>>, D::Error> {
    struct Item(Vec<f32>);
    impl<'de> de::Deserialize<'de> for Item {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            f32_vec::deserialize(deserializer).map(Item)
        }
    }

    struct ItemsVisitor;
    impl<'de> Visitor<'de> for ItemsVisitor {
        type Value = Vec<Vec<f32>>;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a list of base64 float arrays")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
            while let Some(Item(values)) = seq.next_element()? {
                items.push(values);
            }
            Ok(items)
        }
    }

    deserializer.deserialize_seq(ItemsVisitor)
}

struct F32VecVisitor;

impl<'de> Visitor<'de> for F32VecVisitor {
    type Value = Vec<f32>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a base64 string of little-endian f32 values")
    }

    fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
        let bytes = decode_base64(s.as_bytes()).map_err(E::custom)?;
        if bytes.len() % 4 != 0 {
            return Err(E::custom(format!(
                "base64 float array decodes to {} bytes, not a whole number of f32 values",
                bytes.len()
            )));
        }
        Ok(bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
    }
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 (with `=` padding) of the values' little-endian bytes.
pub(crate) fn encode_base64(values: &[f32]) -> String {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |acc, (i, &b)| acc | (b as u32) << (16 - 8 * i));
        for i in 0..=chunk.len() {
            out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
        for _ in chunk.len()..3 {
            out.push('=');
        }
    }
    out
}

/// The value of one base64 digit, or `None` for anything else.
fn digit(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a') as u32 + 26),
        b'0'..=b'9' => Some((c - b'0') as u32 + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decodes standard base64. Padding (`=`) is optional; anything else
/// outside the alphabet is an error.
fn decode_base64(input: &[u8]) -> Result<Vec<u8>, String> {
    let trimmed = match input.iter().rposition(|&c| c != b'=') {
        Some(last) => &input[..=last],
        None => &input[..0],
    };
    if input.len() - trimmed.len() > 2 || trimmed.len() % 4 == 1 {
        return Err("malformed base64 float array (bad length or padding)".to_string());
    }

    let mut out = Vec::with_capacity(trimmed.len() / 4 * 3 + 2);
    for chunk in trimmed.chunks(4) {
        let mut acc = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            let d = digit(c).ok_or_else(|| format!("invalid character {:?} in base64 float array", c as char))?;
            acc |= d << (18 - 6 * i);
        }
        let bytes = acc.to_be_bytes();
        // 4 digits carry 3 bytes; a final group of 2 or 3 digits carries 1 or 2.
        out.extend_from_slice(&bytes[1..chunk.len()]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Serialize, Deserialize, Debug, PartialEq)]
    struct Holder {
        #[serde(with = "f32_vec")]
        values: Vec<f32>,
        #[serde(default, with = "f32_vecs")]
        lists: Vec<Vec<f32>>,
    }

    #[test]
    fn round_trips_through_json() {
        // Lengths 1-3 cover every padding case (4, 8 and 12 bytes).
        for values in [vec![1.5f32], vec![-0.25, 3.0e-7], vec![0.0, f32::MAX, -1.0e10]] {
            let holder = Holder { values: values.clone(), lists: vec![values.clone(), vec![]] };
            let json = serde_json::to_string(&holder).unwrap();
            assert!(json.starts_with(r#"{"values":""#), "not serialised as a base64 string: {json}");
            assert_eq!(serde_json::from_str::<Holder>(&json).unwrap(), holder);
        }
    }

    #[test]
    fn known_encoding() {
        // 1.0f32 is 00 00 80 3f little-endian, which is "AACAPw==".
        assert_eq!(encode_base64(&[1.0]), "AACAPw==");
        let holder: Holder = serde_json::from_str(r#"{"values": "AACAPw=="}"#).unwrap();
        assert_eq!(holder.values, vec![1.0]);
        let unpadded: Holder = serde_json::from_str(r#"{"values": "AACAPw"}"#).unwrap();
        assert_eq!(unpadded.values, vec![1.0]);
    }

    #[test]
    fn rejects_number_lists_and_bad_base64() {
        for bad in ["[1.0, 2.0]", r#""AACA""#, r#""AACAP!==""#, r#""A""#, r#""AACAPw===""#] {
            let json = format!(r#"{{"values": {bad}}}"#);
            assert!(serde_json::from_str::<Holder>(&json).is_err(), "accepted {bad}");
        }
    }
}
