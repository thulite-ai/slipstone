//! The vision tower without a GPU: `data:` URLs and canonical base64 (and
//! the schemes and sizes refused), the PNG reader against llama.cpp's own
//! `stb_image` on every colour type, depth, filter and Adam7, its CRC,
//! Adler-32, chunk-order and bomb refusals, the inflater's, the
//! preprocessor's grid, padding and normalisation and its Pillow resize
//! against llama.cpp's `resize_pillow`, the `mmproj` loader on a synthetic
//! tower and its refusals, the forward pass against an independent `f64`
//! reference of `mtmd_graph_inkling2v`, and (with `SLIPSTONE_TEST_MMPROJ_GGUF`) the
//! real Inkling 2 Mini `mmproj` loaded and run.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::similar_names,
    clippy::trivially_copy_pass_by_ref,
    clippy::type_complexity,
    clippy::excessive_precision,
    reason = "test fixtures"
)]

use std::io::Cursor;

use super::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fnv(bytes: &[u8]) -> u64 {
    let mut f = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        f ^= u64::from(b);
        f = f.wrapping_mul(0x0100_0000_01b3);
    }
    f
}

fn base64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for k in 0..4 {
            if k <= c.len() {
                out.push(char::from(A[((n >> (18 - 6 * k)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn chunk(ty: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = (body.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(ty);
    out.extend_from_slice(body);
    out.extend_from_slice(&crc32(&[ty, body]).to_be_bytes());
    out
}

/// A zlib stream of stored blocks.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(65_535).collect()
    };
    for (i, b) in blocks.iter().enumerate() {
        out.push(u8::from(i + 1 == blocks.len()));
        let len = b.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(b);
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn ihdr_body(w: u32, h: u32, depth: u8, colour: u8, interlace: u8) -> Vec<u8> {
    let mut v = w.to_be_bytes().to_vec();
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&[depth, colour, 0, 0, interlace]);
    v
}

/// An 8-bit RGB PNG of `pixels`, every row filter 0, one IDAT.
fn rgb_png(w: u32, h: u32, pixels: &[u8]) -> Vec<u8> {
    let mut raw = Vec::new();
    for row in pixels.chunks(w as usize * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut png = PNG_SIG.to_vec();
    png.extend(chunk(b"IHDR", &ihdr_body(w, h, 8, 2, 0)));
    png.extend(chunk(b"IDAT", &zlib_stored(&raw)));
    png.extend(chunk(b"IEND", &[]));
    png
}

/// A 2 x 2 RGB PNG built from chunks the caller may change.
fn small_png(edit: impl FnOnce(&mut Vec<(Vec<u8>, Vec<u8>)>)) -> Vec<u8> {
    let raw = [0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12];
    let mut chunks = vec![
        (b"IHDR".to_vec(), ihdr_body(2, 2, 8, 2, 0)),
        (b"IDAT".to_vec(), zlib_stored(&raw)),
        (b"IEND".to_vec(), Vec::new()),
    ];
    edit(&mut chunks);
    let mut png = PNG_SIG.to_vec();
    for (ty, body) in &chunks {
        png.extend(chunk(&ty.as_slice().try_into().unwrap(), body));
    }
    png
}

/// A 40 x 40 baseline 4:2:0 JPEG (PIL 13.0.0, quality 90; 1155 bytes,
/// sha256 5a9174fe…947af47): a gradient with a dark blue disc.
const JPEG_40: &str = concat!(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4R",
    "DgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU",
    "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAoACgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAA",
    "AAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAk",
    "M2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT",
    "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QA",
    "HwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdh",
    "cRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hp",
    "anN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk",
    "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4G03w50+T9K6nTfDnT5a6nTfDnT5a0tUe18MWST3CGR3JWOJS",
    "AWOM9+3TJ5xkV+5SxlXFVVRormlLZHm5FnVkm2Z2m+HOny11Wm+HOnyfpXDQfEfUIPu2tkfqj/8AxVetfC3xHaeN",
    "43gEX2fUbeNWmiyNrgkjcnOSBgZyONwGT1rkznKs0y7DvFVoe4t2ne3qfvPDvFWHqVo0Oa0ntfqWNN8OdPlor1LT",
    "fDnT5f0or8qq5p725/ReBzn9ytTyrTvDnT5f0rzT40WX2DxPZx4xmyRv/Ikn+FfTum+HOnyfpWV8SfgSnxH0uE2s",
    "kNjq9vnyrmSMkSLhsRMQeFLEHdhtvOByc/W8OcSYXLc1hWxkrQaab3tfr6H+SHDOdU+dKq9GfHFejfs8232v4w+H",
    "4sZ3faP/AEnkNXo/2XvidN9zwyT/ANv1t/8AHK+mP2bv2YJPh4Rr3iAQXXiC4hURQKm7+z87t6h9xDMylQWAGMMA",
    "WDEn9W4u4yyTC5NiYU8VCpOpGUIxhJSd5Jq7s3ZK923bayu2k/23LqsHiadSEk7NP7nc9F03w50+SivUtN8OdPko",
    "r+IKuae9uf0dgc5/crU8q03w50+Suq03w50+Q0UV04rEVNdT/JjIcVV01Op03w50+T9K6rTfDnT5KKK+QxWIqdz+",
    "jMhxVXTU6rTfDnT5P0ooor5eriKnNufvGBxVX2K1P//Z",
);

fn pattern(w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                v.push(((x * 37 + y * 91 + c * 53 + (x * y) % 17 + (x ^ y) * 5) & 255) as u8);
            }
        }
    }
    v
}

/// PNGs generated with Python's zlib (stored, fixed and dynamic blocks; every
/// colour type and depth; Adam7; a filter cycle and one filter a file), each
/// with the size and FNV-1a 64 of the RGB that llama.cpp's vendored
/// `stb_image` returns for it at three channels.
const STB_FIXTURES: &[(&str, u32, u32, u64, &str)] = &[
    (
        "big",
        96,
        40,
        0x085b9300abe85eb4,
        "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",
    ),
    (
        "f0",
        17,
        6,
        0xf916d19860dde58b,
        "iVBORw0KGgoAAAANSUhEUgAAABEAAAAGCAYAAAAlvnXZAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAALpJREFUeNpjYDDNmq8VP+VkSOe+z3WbX8iuuCvkfondpvCPYdpstegJRwNad72vWv9EcslNPudzzBa5P3STpiuF9xz0adz2umz1A9EFV7nsGRKmnvoP5CsAUeh1HscyIFoNVHcGiBibd7xVAqJwoP4KIFqrnzLzHBAxA81VAaLI2wKuVUC0nuHAV634N4ph3SyWeYsNUmedL1h6i3/ORTbrLS/lgh+IetUrhHbttwYKBnfs/VQPFNz/RTMOaF8XAa5PGQAAALtJREFU0FGLQIbmA53IAFIEtORR2uwLrEAfaVzhtCv+rpM4DUitAFKny9c8FJt1nsVy7yf1GJChUv4tO22Llt8B+QDkUpAXGRq2vpJf91jC946gWzWXfclKkPNA3gEGxy+QofdFPOtA4QMKt4jeQ9/jJp/4W73hqdTKe8IeIO+D1DKATGe1yl8CtPhu8oyzTCAMdLn6wW/aCcAwKzHLXnAVZOCUk/+MQYG+851yBFB/LRvQj9pA5/QAFQIAFVPIlQZsl3oAAAAASUVORK5CYII=",
    ),
    (
        "f1",
        17,
        6,
        0xf916d19860dde58b,
        "iVBORw0KGgoAAAANSUhEUgAAABEAAAAGCAYAAAAlvnXZAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAD9JREFUeNpjZDDNmq9FIWBMmHrqvyIQmAIBuTTjga9a8TpAIAEEINoBCND50kCAT55RIbRrvzIS8AYCEC0EBMh8GLACyVqO/wAAAD9JREFUAnT1jA1bX8nrIQE2IJAFAhg/DAiQ+djkGR+IetWrAoElEIBoBiCA8UWAIBEIkPmCQADiawABiAbJAwAT00wTRrTG6gAAAABJRU5ErkJggg==",
    ),
    (
        "f2",
        17,
        6,
        0xf916d19860dde58b,
        "iVBORw0KGgoAAAANSUhEUgAAABEAAAAGCAYAAAAlvnXZAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAGxJREFUeNpjYjDNmq8VP+VkSOe+z3WbX8iuuCvkfondpvCPYdpstegJRwNad72vWv9EcslNPudzzBa5P3STpiuF9xz0adz2umz1A9EFV7nsmRKAIBwIkoAgEghSgCAaCNKAIBYIMoAgHgiygCARCHKA/56DfAAAAGxJREFUIBkI8oAgFQgKgABsSDYQ+AEBzJB8IAgCApghIAtcgSAACGAWeAJBCBCALMDpklAg8AECkByyS0ByMAtQDAG5pAwIGoHABgjMgADdJblAUAEELkBgBwR4XRIMBDAno7sE5h1QmCC7BADfm5zLbB9XBAAAAABJRU5ErkJggg==",
    ),
    (
        "f3",
        17,
        6,
        0xf916d19860dde58b,
        "iVBORw0KGgoAAAANSUhEUgAAABEAAAAGCAYAAAAlvnXZAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAALtJREFUeNo9kFtLAlEUhYP5JT70ImHepgybm0ctcWYcRwvpgkZEVEQSFVEREUWEREZEFFEWFVEvdiUoddREojS7gdBLP6XlS9/rPt8+a22qjh4+0LvCM1zXxHpwbPV4aGm/ZX7HIm8a2vvPSO80ExpfU0dXjgYX95rntk3iRoO771TonrJ3RmPKyHJiYGGXpiKzW8lWIIriK8OkGKkkSWmWZcuyLHMcl/H5fG88r/FKRVGygiC8+/1+h8ORU1X1g+TPCjUAAAC8SURBVJA8CXwGAlT8ovALX7RcWyx5QgiGKvwyTd/SLlfBFfwKBjPY1giwm8VM9niePaZLk0njeV4BlPYzGU8xDAOf4E06BDhY1hur9d5ms+FjPwJk29qKRQRweF+83ge73Q6frzXoAFQ0dqJJklRCOjVUrYYOdTrduV6vrz1ygzBAG15GPyQP1AMDgP+I3UI3oBIP31E2/X8DDv45fA0pK0Zj0tgDcjhCrabZbL5qarq7czqfnDgHqTWIgD8V0ZvdQiXAKQAAAABJRU5ErkJggg==",
    ),
    (
        "f4",
        17,
        6,
        0xf916d19860dde58b,
        "iVBORw0KGgoAAAANSUhEUgAAABEAAAAGCAYAAAAlvnXZAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAHFJREFUeNqljLFqhEAQhq847BMsFsRChgEJg90UyhVbJEXwSCGyi4jsrWfgME2qkDfIY+RVM+4e+AD5ih2+/1/+44HX36d/crwIhcCCnIF54WKMPu25Y1658NGve/7O/MlhhIg+lHpTNBAtWmtxUkp129X6prNdi+cjAAAAcUlEQVQ5y14kiK7H2L8q6omcBGEELMAMkbZtF4ARHgU4A1gJYMc3zdhABzDt/10YqSJf2/NzOiW50N1DY8wtz+c8yHdVPSdJ6O91b5wzYQTRYj3X9YCIB0EO1kKapmfrvd18jZ4+CKLXspxK7BG9c+4PT2lTNIlMnSAAAAAASUVORK5CYII=",
    ),
    (
        "fast",
        13,
        7,
        0x2f3339416fa416ff,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHCAYAAADTcMcaAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAIZJREFUeAFjYDDNmq8VP+VkSOe+z3WbX8iuuCvkfondpvCPYdpstegJRwNad72vWv9EcslNPudzzBa5P3STpjMmTD31XxEITIGAWJopAQiygcAPCCKBIAUI8oEgCAhigSADCJKAwBUIAoAgGgiYD9wunbDX1tbWGQjs7Oz2RQCB/X57e5MtJiY7LCy/3s2LAAAAh0lEQVQsAoHA0dHxoLv78eNOToecvE97e7OAbNKDgDIQ1W5jwyYLBEFQwbCwsAxZ2SRZMLdCT8+FjY2N4YGoVz2rVf4Su+IVd5NnnGUC4Y69n9QPftNOuMplX2KWveAqMDx+TTn5zxgUSDvfKUcwOpSuum8ABDJAIA8EIBrE5wYCEJ0DBOjiANi2ejyRf4b9AAAAAElFTkSuQmCC",
    ),
    (
        "g16",
        13,
        7,
        0x0173468e3436cddd,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHEAAAAACmi0SFAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAFJJREFUeNpFi78KwVEAhb9zL5NXIFkMhttvwOi/DEpIIilhUJTdYOUBPILBIzAoXsCg7B7DYHBl0Ol0vtPpAKTosObAnbeSamqlvW56iREJMiSU+eWfjbfrte0AAABTSURBVJ/maqjPlCVthpppTJUmA6uLzpTJ0SOvtI60KFKjpHrIvxxOjg0x/3J0ifnmqKCnCZucmXhtzdU8bNYO7M4e7EmmQECUuHegiOfFlxUQ+QAIuh7IC+FZdwAAAABJRU5ErkJggg==",
    ),
    (
        "g1",
        13,
        7,
        0x5b0971fa3cddd404,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHAQAAAAD7C/q3AAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAA5JREFUeNpjYGBgDP3NtFqDOcyGn9MwAAAAD0lEQVSSZaMWQ7QHo0wIADFUBKymyje9AAAAAElFTkSuQmCC",
    ),
    (
        "g2",
        13,
        7,
        0xad593ce5f53f7e2c,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHAgAAAAC8q4BnAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAABZJREFUeNpjUFJSYmCUZmB4yvT0qcoBZkuJ1cm3RGwAAAAWSURBVOtYXv5+wsAgfXSDAyPz99nZALeaDGKtcOZFAAAAAElFTkSuQmCC",
    ),
    (
        "g4i",
        13,
        11,
        0xb31dc620e146d0bc,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAALBAAAAAEzLoUqAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAADdJREFUeNoBYwCc/wAAAQ0CiAMvBAD+AExAAcvVAn9gAwQCAe8ECGZ3UAAD4c+QAa54iAISmhEDigT8BHgiOSgAAAA3SURBVCFnZwAli+EBR93OAgFnzSOJ70ADAzSsZ+gcGAQCelV5VnhIAAfksY9cKQABCVVFVVVFTo9vHjKfeV2WAAAAAElFTkSuQmCC",
    ),
    (
        "g4",
        13,
        7,
        0x58e5ca7f6a8d1218,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHBAAAAAAz63XHAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAACBJREFUeNpj4PJrOsbl18DImJYWlpYWyMR90162KWAD818P3kjJeJwHAAAAIUlEQVT1kgMs3InORQlrHBhYH1uIZntMYGQ4vWb16TXLAfWIE7FqvI7eAAAAAElFTkSuQmCC",
    ),
    (
        "g8",
        13,
        7,
        0xc66d04c413cde7b8,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHCAAAAAD2G5jGAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAADBJREFUeNpjYNAKqVtx6Y9aQNWScz8YExRNEZApIdsvMiU/KDYjyTUgmvnAXme7CHuTHYGOt6BtfQAAADFJREFU7k7eLAl6enrtskF6YbJ6ei4MD1jtkpM7Dl41i56yYiejg4GMvIwBt0EOiAQAPgwekyKl5I0AAAAASUVORK5CYII=",
    ),
    (
        "ga16",
        13,
        7,
        0x0173468e3436cddd,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHEAQAAAAp6dPSAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAIVJREFUeNptzb8rxHEcBvDneb/9KDfbTrrFoOirnCQOhwxK59J117fLdQzqlEFKBpuOzUD5Awy3GRgYLoxSBmWQrvwFRhkMnu/3sunVu6fnqU8fAEhjEGtYxTEOcIUGWnhhN344wgGGzPGQ+7zkBd/4bM5vGyIqOENK0pJiinH+9f9306MKaqxxWUumysAAAACGSURBVEooYUO2JS9llrkpVVSxIDkJETrv+c4mpjAnGSmyiGnecZTXvME4VmRWFiXLLJf41BH/NByhKOuYRJ/k2ysKLESd7baHeXSBH9ZrnTZhGduxdTuP78ia9mBf9uo9PuY1D/3ET/3RG97yW/+kzdguAklKv0QZMGACiXjfknhnklHX/gtXLD2PjzCD/AAAAABJRU5ErkJggg==",
    ),
    (
        "ga8",
        13,
        7,
        0xc66d04c413cde7b8,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHCAQAAAB5eQ+RAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAFVJREFUeNpjYDDVig/prNu84u4l9j+GatEBrVXrl9w8x/xDlzFhqqKiqSk2zJSQkJ3t5xcZmZKSnx8UFBubkZGU5OoaEBAdzXzg9l5bZ2c7u4gI+/0mW3ZYBFQBvTMAAABVSURBVAY6Orq7Ozl5n2ZJSNADg3YbWdkgIB0WJisLpCpc2BgeiLJa2RUnz0ie0bH34LerXGbZ0ROmnFxxd+c7RodSAwMZGXl5GRkDA25uA4OcHBgbAItLPR4hJcaiAAAAAElFTkSuQmCC",
    ),
    (
        "one_i",
        1,
        1,
        0xd972ca186c2f849c,
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAAHncGNIAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAAZJREFUeNpjYDDNTxXqpwAAAAZJREFUAgAA2ACgKHJ/qwAAAABJRU5ErkJggg==",
    ),
    (
        "p1",
        13,
        7,
        0x50cdd99be8430eec,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHAQMAAADpvlVZAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAAZQTFRFAAv/QyjycICALAAAAA5JREFUeNpjYGBgDP3NtFqDOcyGn9MwAAAAD0lEQVSSZaMWQ7QHo0wIADFUBKymyje9AAAAAElFTkSuQmCC",
    ),
    (
        "p2i",
        11,
        10,
        0xcb8232d3e92f1eb3,
        "iVBORw0KGgoAAAANSUhEUgAAAAsAAAAKAgMAAAFomXyGAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAAlQTFRFAAv/QyjyhkXloPu3CAAAACBJREFUeNpjYGBUYGJgZmBhYGBgbGB6wqxpw/IyHcSZsoZpqwPoFq3jAAAAIElEQVTzv/UsBe8YuAKWMKqwyjN9ijzD/E0zkUVZ4wMAQ4oOughNDf4AAAAASUVORK5CYII=",
    ),
    (
        "p2",
        13,
        7,
        0xd37cea1cc379cdb6,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHAgMAAACuHi+JAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAAxQTFRFAAv/QyjyhkXlyWLYMQRl7QAAABZJREFUeNpjUFJSYmCUZmB4yvT0qcoBZkuJ1cm3RGwAAAAWSURBVOtYXv5+wsAgfXSDAyPz99nZALeaDGKtcOZFAAAAAElFTkSuQmCC",
    ),
    (
        "p4",
        13,
        7,
        0x6b5ce24962d61747,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHBAMAAAAhXtopAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAACFQTFRFAAv/QyjyhkXlyWLYDH/LT5y+krmx1dakGPOXWxCKni19JWjp5QAAACBJREFUeNpj4Cw1XJGiMIGx4x4QzLzOdFZQMDSqwoD5lzTX9W8bZPt6AAAAIElEQVTx3Sy1Uy51sj5RYChQy5JqNCxg9HhpP0XGywwAmBQWVOfGXOoAAAAASUVORK5CYII=",
    ),
    (
        "p8",
        13,
        7,
        0x0f2812896b210cb6,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHCAMAAADkrjcoAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAlhQTFRFAAv/QyjyhkXlyWLYDH/LT5y+krmx1dakGPOXWxCKni194UpwJGdjZ4RWqqFJ7b48MNsvc/githUV+TIIPE/7f2zuwonhBabUSMPHi+C6zv2tERqgVDeTl1SG2nF5HY5sYKtfo8hS5uVFKQI4bB8rrzwe8lkRNXYEeJP3u7Dq/s3dQerQhAfDxyS2CkGpTV6ckHuP05iCFrV1WdJonO9b3wxOIilBZUY0qGMn64AaLp0NcboAtNfz9/TmOhHZfS7MwEu/A2iyRoWliaKYzL+LD9x+UvlxlRZk2DNXG1BKXm09oYow5KcjJ8QWauEJrf788BvvMzjidlXVuXLI/I+7P6yugsmhxeaUCAOHSyB6jj1t0VpgFHdTV5RGmrE53c4sIOsfYwgSpiUF6UL4LF/rb3zespnR9bbEONO3e/Cqvg2dASqQREeDh2R2yoFpDZ5cULtPk9hC1vU1GRIoXC8bn0wO4mkBJYb0aKPnq8Da7t3NMfrAdBeztzSm+lGZPW6MgIt/w6hyBsVlSeJYjP9Lzxw+EjkxVVYkmHMX25AKHq39YcrwpOfj5wTWKiHJbT68sFuv83iiNpWVebKIvM97/+xuQglhhSZUyENHC2A6Tn0tkZog1LcTF9QGWvH5nQ7s4CvfI0jSZmXFqYK47J+rL7yectmRtfaE+BN3OzBqfk1dwWpQBIdDR6Q2isEpzd4cEPsPUxgCljX12VLoHG/bX4zOoqnB5ca0KOOnawCarh2N8TqANFdzd3RmupFZ/a5MQMs/g+gyxgUlCSIYTD8Lj1z+0nnxFZbk+FVGrQAAAMh0Uk5TAAcOFRwjKjE4P0ZNVFtiaXB3foWMk5qhqK+2vcTL0tng5+71/AMKERgfJi00O0JJUFdeZWxzeoGIj5adpKuyucDHztXc4+rx+P8GDRQbIikwNz5FTFNaYWhvdn2Ei5KZoKeutbzDytHY3+bt9PsCCRAXHiUsMzpBSE9WXWRrcnmAh46VnKOqsbi/xs3U2+Lp8Pf+BQwTGiEoLzY9REtSWWBnbnV8g4qRmJ+mrbS7wsnQ197l7PP6AQgPFh0kKzI5QEdOVVxjanECxrDnAAAAM0lEQVR42mNg0AqpW8FlEtexScQugzFB0TTSVNFUMReEmRIWt0WmLO+ampHk2hHN/MPW2W6CvYlQBeL6AAAANElEQVRF593HTt4sCWl6ejayaXoZQLyNIaB0HTe3QWatmHVJx0zGDRky8jIG3Bk58jIZ3AD6oh6gwSaQLgAAAABJRU5ErkJggg==",
    ),
    (
        "rgb16",
        13,
        7,
        0xcaf0637d69b7c881,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHEAIAAAAMgowOAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAALJJREFUeNp1zj0oxGEcB/Dv9/c7FGW4stElZSDXKSfJ23npytV1Lon+yXWki6sbdCWDTdgMlNFguCwGBtR5KwkxKIOkDAaTwSCD5Pk/XrLo0+95fn379vQAQBATqMEIltGPRexjFlt4Qg739OKaRWzBO+s5zmo6XGKMc9zjDDf5yHXeSimvRKWJb1InSSKBFZyj0goiyCAqaXZzu37zv/v/HTHPJZjAJF1RRhHlEFxjVgYZZhBHnFOUOgkAAACzSURBVHEM05ViCikm4eqxYpYDh47ykHfMMo9Wo8tqswZpoJ0HZhq4jQbuoMnos0IIMYQwwjxFJzt5zAgvEPG4vzP88PPPGPNoMSqsOPy/BmjYNMmfbNpMNwoNPkiZ9EqBNEtG2mRKcjIqq3L5fS5IXl7kSF61Vm60WNu1USd1TR1d0hNd1jP90Jzee7y6q8+eKkqHZGUDAavc8sFH3/ceoMlZAtdXJ400027HKKfp8Cu3nU/iblw9wqCjSwAAAABJRU5ErkJggg==",
    ),
    (
        "rgb8i",
        13,
        11,
        0x083c5c236ff5e66b,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAALCAIAAAFc16CgAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAANVJREFUeNpjYDDNCmjdxQikeHl5mVbcFfqhm8ScXCdxJ+YOS8PWVxMmTDh//nx9fT1DSOe+P4ZpS27yMd4RdAMKAIWZOjo61q9fb2Zmxnzgq9aS/ZF5nYtrpm889rDaOa5i2obTLA0NDR0dPtYg4DdnTh2IPhjKAFTLbJGbt/jGxmfSZxjN+F0qM+ddZtSKnxKCCpgOHTq0adOmU6dO7dq16+DBgxs3bmS2uPx29mzpW7eimJubZ82aNVtamgWoauFCax8fH2tWVhOgKh9eBqP0Oa273t/gddJOQZKwaQAAANVJREFUmKqXPKNx22vGL5pxzs7O2dnZRkZG0tLSQDZTwtRTQJltrxWu8zjyOJbpJk1Pmn6mecfbHW+VbvI58zlX6KfMTJl5jvkDt+rnz59fvcp6nZ3d1dVV/v177N27z549Y2Vt/VRUlJn5MivrVcWPHywHDhxQffr09+/ff//+vdXfr6qqusPSUkREJJGL68mTg79+Wb4+ITJf8CbDgqtcx/8YvlOOYLHMAzrQsWx1xtxL/Ud+ftWKlwlsA7o9su8wMOgZge7T1NTU0dFBI+/cuYMsAgDJGc9u5AwKrwAAAABJRU5ErkJggg==",
    ),
    (
        "rgb8",
        13,
        7,
        0x2f3339416fa416ff,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHCAIAAABcElBNAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAHZJREFUeNpjYDDN0oqfEtK5r27zixV3hS6x2/wxTFOLnhDQuqtq/ZMlN/nOMVv80E1iTJh6SlFR0dTUFD/JlJCQkJ2d7efnFxkZmZKSkp+fHxQUFBsbm5GRkZSU5OrqGhAQEB0dzXzgduleW1tnZ2c7O7uIiAj7/fYmWyaMM0YAAAB2SURBVEx2WFgEBgY6Ojq6ux93cjrkfdqbBWieHgy029jIysoGgdlhYWGyskkgVoWeCxsbwwNRL1arfLviFckzzgJRx95PB79pX+WyN8teED3h6JST/4Ce2/lOmdGhdJWBgYGMjIy8vDyQBLK5ubmBZE5ODrIIAGOVW4rnrLMPAAAAAElFTkSuQmCC",
    ),
    (
        "rgb8trns",
        9,
        5,
        0x53d3d81e6994c1df,
        "iVBORw0KGgoAAAANSUhEUgAAAAkAAAAFCAIAAAAYMVE8AAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAAZ0Uk5TAAEAAgADyUur9QAAAD1JREFUeNpjYDDN0oqfEtK5r27zixV3hS6x2/wxTFOLnhDQuosxYeopRUVFU1NTTJIpISEhOzvbz88vMjIyJSUlP90CLr8AAAA+SURBVD8/KCgoNjY2IyOD+cDt0r22ts7OznZ2dhEREfb77U22mOywsAgMDGQB6tODgXYbG1lZ2SAwOywsDAAjIizJcaWFzQAAAABJRU5ErkJggg==",
    ),
    (
        "rgba16i",
        10,
        9,
        0x0fd5b4095a846c16,
        "iVBORw0KGgoAAAANSUhEUgAAAAoAAAAJEAYAAAEsMVHGAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAO1JREFUeNpN0ktIVFEcx/Hf938HWvSAjCAX0QtcCEGRrqZNJLWYIYIeEgpGQYbIgJIiGdNEBGMudOjhIsFFEUULiSiGFo4NFPSgoE0m02Kg0MqKrIGCoM65d5riAz/uPYfzP+f+z5WkZnVpgr2c4z5fCBQ0B13BBMsjpht6Qx27g+BokI6tiW2LkeEuH2wdo55G9YKQtF9DmtI3/WIrx7gCJVtpu2yQ0wqZZXEsa5ORQNOq0EgH1yhwiBOkGOKqTXGKMbtN0h5ZmUEuxyxjGbdxRlknSVJxxYmrFZ973Nu4xkmTlhrVoYt6rLTuaJ61eskSFohFSgAAAO5JREFUttNDA23uvA85ySRvrR4tsIGDDNOiSLe6cdQSjdCmkFFUEW+2KkdODjfluHxAKLB6a+K5vVdKKfchnzXsqi91ellkUb006DpOLKzmqmq1M8s+lSmH+VNNoZ4qHdYlPdFvndE9fWR9lBzQK5axg/5q3mIzRxjjWZQGZ8nzyTZGaa28thW20wbwizlPQZv+x7/nBI4StZk6RWrzHom/q0zTRIpVM55mas0akcNItWU55ZV3p8r7xoUKngq+gXIC28JTe2dSn/qoUAkvZcFpp0RJ7fzwNMC8p+PMMadOOvnqO+byAt4q9y999/4Aw7q5IKg7oqIAAAAASUVORK5CYII=",
    ),
    (
        "rgba16",
        13,
        7,
        0xcaf0637d69b7c881,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHEAYAAACD4BtZAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAORJREFUeNqN0E9IVFEUBvDvO+dlUNBCaBE4iAQGScNEMyFiTuMYAw3IOERMDNEwiYh/GMQ/SItaibVzoRi0qIWLoU2LXFSgZSCiUovARcSgixauDAokIqpz3zzHlvLjnHfvO9/jch8AxDCApziPO5jFOm7gEZbxA/fxErsMoYwK65nCJx5nO0fwmxfZxydsZp4zXGWGU3zDb7zHF/wqZ7jAz3JKkvwoKq0yzJ9yQYoyTxQwhw38RZPDJjs2Rit/7d64tb8PxILEf/uj5MUOKtBgkMZ6N7theAtVvQ57UUKJBllkaYXbNNb7xDvFMQAAAOVJREFU2Q/DIqquBTIOM8gjTyvlO37huP2EJVzxJR0m0eFwGTka5BDnW8StR7mIKKJ8hVZfj8MeJJBggitIIcU1rqGTnXxvPc1NpJH23I3cnRBGmOFan6iuzTTaTR1CgSzChyx1k8bu5GZFhHg4nfR7l33rcEdOy3V5IMekTUqyIB0yKmWpyF15LB9Uas+HsiTf9ZysyL62aEG29ITGdUwv66A+0y3N64yu6i+d1XX9413Ssla8ei+lr3XPO+vlKFdlXJ7LNiIOI2gINKKRVrW9m7nESVRFAkMYonF5XwP9PA/mQf4f0E97N3zHAQsAAAAASUVORK5CYII=",
    ),
    (
        "rgba8",
        13,
        7,
        0x2f3339416fa416ff,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHCAYAAADTcMcaAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAIZJREFUeNpjYDDNmq8VP+VkSOe+z3WbX8iuuCvkfondpvCPYdpstegJRwNad72vWv9EcslNPudzzBa5P3STpjMmTD31XxEITIGAWJopAQiygcAPCCKBIAUI8oEgCAhigSADCJKAwBUIAoAgGgiYD9wunbDX1tbWGQjs7Oz2RQCB/X57e5MtJiY7LCxR7k50AAAAh0lEQVQsAoHA0dHxoLv78eNOToecvE97e7OAbNKDgDIQ0W5jwyYLBEFQwbCwsAxZ2SRZMKdCT8+FjY2N4YGoVz2rVf4Su+IVd5NnnGUC4Y69n9QPftNOuMplX2KWveAqMDx+TTn5zxgUSDvfKUcwOpSuum8ABDJAIA8EIBrE5wYCEJ0DBOjiANi2ejwuaToDAAAAAElFTkSuQmCC",
    ),
    (
        "stored",
        13,
        7,
        0x2f3339416fa416ff,
        "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHCAIAAABcElBNAAAAGXRFWHRDb21tZW50AHNsaXBzdG9uZSBmaXh0dXJlGRrCGgAAAJFJREFUeAEBGAHn/gAANWoqX5RUib5+s+io3RLSBzz8MWYmW5BQhbp6r+Sk2Q7OAzj4LWIBYJXKISEhNTU1ISEhNTU1ISEhNTU1ISEhNTU1ISEhNTU1ISEhNTU1AmBgYGtra05OTllZWWRkZG9vb1JSUl1dXWhoaGJiYkVFRVBQUFtbWwPA23W9PT1DQ0M+Pj5YWFg/v5sYk3QAAACSSURBVD80tDS4ODhRUVFBQUFHR8dCQsJLy0sEYGBgLi4uLi4uLi4uhzw8HR0dUi4uLi4uVlZWHR1iLi4uLnguRAYGAOAVSgU6bz5zqGOYzWOYzYi98sH2K9UKPzZroFuQxZTJ/qjdErnuIwFAdaowMDAcHBwfHx8cHBwwMDALCwswMDBsbGwfHx8cHBwwMDALCwtjlVuKIGby3QAAAABJRU5ErkJggg==",
    ),
];

// ---------------------------------------------------------------------------
// data: URLs and base64
// ---------------------------------------------------------------------------

#[test]
fn base64_is_canonical_rfc_4648() {
    for (text, bytes) in [
        ("", &b""[..]),
        ("Zg==", b"f"),
        ("Zm8=", b"fo"),
        ("Zm9v", b"foo"),
        ("Zm9vYg==", b"foob"),
        ("Zm9vYmE=", b"fooba"),
        ("Zm9vYmFy", b"foobar"),
        ("+/+/", &[0xfb, 0xff, 0xbf]),
    ] {
        assert_eq!(decode_base64(text.as_bytes()).unwrap(), bytes, "{text}");
        assert_eq!(base64(bytes), text);
    }
    for bad in [
        "Zg=", "Zg", "Zm9", "Zh==", "Zm9=", "Zg==Zg==", "Z===", "====", "Zm9v\n", " Zm9v", "Zm-v",
        "Zm_v", "Zm9v====",
    ] {
        assert_eq!(
            decode_base64(bad.as_bytes()),
            Err(VisionRefusal::Base64),
            "{bad:?}"
        );
    }
}

#[test]
fn data_urls_take_only_inline_png_and_jpeg() {
    let png = rgb_png(1, 1, &[1, 2, 3]);
    let url = format!("data:image/png;base64,{}", base64(&png));
    let got = parse_data_url(&url).unwrap();
    assert_eq!(got.media, ImageMedia::Png);
    assert_eq!(got.bytes, png);
    assert_eq!(decode_data_url(&url).unwrap().pixels(), &[1, 2, 3]);
    // A JPEG is decoded (its own decoder, stb_image's bytes): a real file
    // through its data: URL as decode_jpeg gives it, a truncated one
    // refused by the decoder's rule.
    let jpeg = [0xff, 0xd8, 0xff, 0xe0, 0, 16];
    let jurl = format!("data:image/jpeg;base64,{}", base64(&jpeg));
    let got = parse_data_url(&jurl).unwrap();
    assert_eq!(got.media, ImageMedia::Jpeg);
    assert_eq!(
        decode_image(&got),
        Err(VisionRefusal::Jpeg(JpegError::Truncated))
    );
    let real = format!("data:image/jpeg;base64,{JPEG_40}");
    let got = parse_data_url(&real).unwrap();
    let want = decode_jpeg(&got.bytes).unwrap();
    let img = decode_data_url(&real).unwrap();
    assert_eq!((img.width(), img.height()), (40, 40));
    assert_eq!(img.pixels(), want.rgb.as_slice());
    // The disc's centre is dark blue, the top-left corner the gradient's.
    let at = |x: usize, y: usize| &img.pixels()[(y * 40 + x) * 3..(y * 40 + x) * 3 + 3];
    assert!(
        at(20, 20)[2] > 150 && at(20, 20)[0] < 80,
        "{:?}",
        at(20, 20)
    );
    assert!(at(1, 1)[2] < 170 && at(1, 1)[2] > 90, "{:?}", at(1, 1));
    // Every other scheme is refused before anything is fetched or decoded.
    for url in [
        "http://127.0.0.1/a.png",
        "https://example.com/a.png",
        "file:///etc/passwd",
        "ftp://x/a.png",
        "//example.com/a.png",
        "DATA:image/png;base64,AAAA",
        " data:image/png;base64,AAAA",
        "",
    ] {
        assert_eq!(parse_data_url(url), Err(VisionRefusal::NotDataUrl), "{url}");
    }
    for url in [
        "data:image/png,AAAA",
        "data:image/gif;base64,AAAA",
        "data:image/webp;base64,AAAA",
        "data:image/PNG;base64,AAAA",
        "data:image/png;charset=utf-8;base64,AAAA",
        "data:text/html;base64,AAAA",
        "data:image/png;base64",
    ] {
        assert_eq!(parse_data_url(url), Err(VisionRefusal::MediaType), "{url}");
    }
    assert_eq!(
        parse_data_url("data:image/png;base64,Zm9v!"),
        Err(VisionRefusal::Base64)
    );
    // The media type must match the bytes.
    let swapped = format!("data:image/png;base64,{}", base64(&jpeg));
    assert_eq!(parse_data_url(&swapped), Err(VisionRefusal::Signature));
    let swapped = format!("data:image/jpeg;base64,{}", base64(&png));
    assert_eq!(parse_data_url(&swapped), Err(VisionRefusal::Signature));
}

#[test]
fn oversized_urls_and_images_are_refused_by_measure() {
    let mut url = String::from("data:image/png;base64,");
    url.push_str(&"A".repeat(DATA_URL_BYTES_MAX + 4 - url.len()));
    assert!(matches!(
        parse_data_url(&url),
        Err(VisionRefusal::TooLarge { limit, .. }) if limit == DATA_URL_BYTES_MAX as u64
    ));
    assert!(matches!(
        decode_base64(&vec![b'A'; DATA_URL_BYTES_MAX + 4]),
        Err(VisionRefusal::TooLarge { .. })
    ));
    assert!(matches!(
        RgbImage::new(IMAGE_EDGE_MAX + 1, 1, vec![0; 3 * 4097]),
        Err(VisionRefusal::TooLarge { .. })
    ));
    assert!(matches!(
        RgbImage::new(0, 1, Vec::new()),
        Err(VisionRefusal::Image(_))
    ));
    assert!(matches!(
        RgbImage::new(2, 2, vec![0; 11]),
        Err(VisionRefusal::Image(_))
    ));
    // IHDR is held to the same edges before any data is inflated.
    let wide = small_png(|c| c[0].1 = ihdr_body(IMAGE_EDGE_MAX + 1, 1, 8, 2, 0));
    assert!(matches!(
        decode_png(&wide),
        Err(VisionRefusal::TooLarge { .. })
    ));
}

// ---------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------

#[test]
fn every_fixture_decodes_to_stb_images_rgb() {
    assert_eq!(STB_FIXTURES.len(), 29);
    for &(name, w, h, digest, b64) in STB_FIXTURES {
        let png = decode_base64(b64.as_bytes()).unwrap();
        let img = decode_png(&png).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((img.width(), img.height()), (w, h), "{name}");
        assert_eq!(fnv(img.pixels()), digest, "{name}");
        let url = format!("data:image/png;base64,{b64}");
        assert_eq!(decode_data_url(&url).unwrap(), img, "{name}");
    }
}

#[test]
fn each_filter_alone_decodes_the_same_image() {
    let digests: Vec<u64> = ["f0", "f1", "f2", "f3", "f4"]
        .iter()
        .map(|n| {
            let (_, _, _, _, b64) = STB_FIXTURES.iter().find(|f| f.0 == *n).unwrap();
            fnv(decode_png(&decode_base64(b64.as_bytes()).unwrap())
                .unwrap()
                .pixels())
        })
        .collect();
    assert!(digests.iter().all(|&d| d == digests[0]));
}

#[test]
fn the_five_filters_invert_by_hand() {
    // One 3-pixel RGB row under a known row above, per filter.
    let prev = [10_u8, 20, 30, 200, 100, 50, 0, 255, 128];
    let truth = [5_u8, 250, 7, 9, 99, 1, 77, 66, 55];
    let step = 3;
    for kind in 0..5_u8 {
        let mut filtered = [0_u8; 9];
        for i in 0..9 {
            let a = if i >= step { truth[i - step] } else { 0 };
            let b = prev[i];
            let c = if i >= step { prev[i - step] } else { 0 };
            let pred = match kind {
                0 => 0,
                1 => a,
                2 => b,
                3 => u16::midpoint(u16::from(a), u16::from(b)) as u8,
                _ => paeth(a, b, c),
            };
            filtered[i] = truth[i].wrapping_sub(pred);
        }
        unfilter(kind, &mut filtered, &prev, step).unwrap();
        assert_eq!(filtered, truth, "filter {kind}");
    }
    assert_eq!(
        unfilter(5, &mut [0; 3], &[0; 3], 3),
        Err(VisionRefusal::Png("a filter type past 4"))
    );
    // Paeth's ties go to a, then b.
    // (p = a + b - c; the nearest of a, b, c to p, ties to a then b.)
    assert_eq!(paeth(10, 10, 10), 10);
    assert_eq!(paeth(3, 0, 1), 3); // pa = pc = 1 < pb
    assert_eq!(paeth(0, 3, 1), 3); // pb = pc = 1 < pa
    assert_eq!(paeth(1, 5, 3), 3); // pc = 0
    assert_eq!(paeth(100, 50, 70), 70);
    assert_eq!(paeth(200, 10, 5), 200);
    assert_eq!(paeth(10, 200, 5), 200);
}

#[test]
fn corrupt_checksums_are_refused() {
    let good = small_png(|_| {});
    assert_eq!(decode_png(&good).unwrap().pixels().len(), 12);
    // Every byte of every chunk's type, body and CRC is covered.
    for at in PNG_SIG.len() + 4..good.len() {
        let mut bad = good.clone();
        bad[at] ^= 0x01;
        assert!(decode_png(&bad).is_err(), "flip at {at}");
    }
    let mut bad = good.clone();
    let ihdr_crc = PNG_SIG.len() + 8 + 13;
    bad[ihdr_crc] ^= 0x80;
    assert_eq!(decode_png(&bad), Err(VisionRefusal::Crc(*b"IHDR")));
    // A wrong Adler-32 under a right CRC.
    let raw = [0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12];
    let mut z = zlib_stored(&raw);
    let n = z.len();
    z[n - 1] ^= 1;
    let bad = small_png(|c| c[1].1 = z);
    assert_eq!(decode_png(&bad), Err(VisionRefusal::Adler));
}

#[test]
fn chunk_order_and_shape_rules_are_enforced() {
    let ok = |png: &[u8]| decode_png(png).map(|i| i.pixels().to_vec());
    let want = ok(&small_png(|_| {})).unwrap();
    // Ancillary chunks are skipped; IDAT may be split.
    assert_eq!(
        ok(&small_png(
            |c| c.insert(1, (b"tEXt".to_vec(), b"a\0b".to_vec()))
        ))
        .unwrap(),
        want
    );
    assert_eq!(
        ok(&small_png(|c| {
            let z = c[1].1.clone();
            c[1].1 = z[..5].to_vec();
            c.insert(2, (b"IDAT".to_vec(), z[5..].to_vec()));
        }))
        .unwrap(),
        want
    );
    let png = |why: &'static str| Err(VisionRefusal::Png(why));
    assert_eq!(
        ok(&small_png(|c| c.swap(0, 1))),
        png("a first chunk other than IHDR")
    );
    assert_eq!(
        ok(&small_png(
            |c| c.insert(1, (b"IHDR".to_vec(), ihdr_body(2, 2, 8, 2, 0)))
        )),
        png("a second IHDR")
    );
    assert_eq!(
        ok(&small_png(|c| c.insert(2, (b"zzZz".to_vec(), Vec::new())))),
        Ok(want.clone())
    );
    assert_eq!(
        ok(&small_png(|c| c.insert(2, (b"ZZZZ".to_vec(), Vec::new())))),
        png("an unknown critical chunk")
    );
    assert_eq!(
        ok(&small_png(|c| c.insert(2, (b"a1bc".to_vec(), Vec::new())))),
        png("a chunk type that is not four letters")
    );
    assert_eq!(
        ok(&small_png(|c| {
            let z = c[1].1.clone();
            c[1].1 = z[..5].to_vec();
            c.insert(2, (b"tEXt".to_vec(), b"a\0b".to_vec()));
            c.insert(3, (b"IDAT".to_vec(), z[5..].to_vec()));
        })),
        png("IDAT chunks that are not consecutive")
    );
    assert_eq!(
        ok(&small_png(|c| {
            c.remove(1);
        })),
        png("no IDAT")
    );
    assert_eq!(
        ok(&small_png(|c| c[2].1 = vec![0])),
        png("an IEND with data")
    );
    let mut trailing = small_png(|_| {});
    trailing.push(0);
    assert_eq!(ok(&trailing), png("bytes after IEND"));
    let full = small_png(|_| {});
    for cut in [8, 12, 20, full.len() - 1] {
        assert!(decode_png(&full[..cut]).is_err(), "cut at {cut}");
    }
    assert_eq!(
        decode_png(b"\x89PNG\r\n\x1a\x0b"),
        Err(VisionRefusal::Signature)
    );
    // IHDR's own rules.
    for (depth, colour) in [
        (16, 3),
        (4, 2),
        (2, 6),
        (1, 4),
        (3, 0),
        (8, 1),
        (8, 5),
        (8, 7),
    ] {
        assert_eq!(
            ok(&small_png(|c| c[0].1 = ihdr_body(2, 2, depth, colour, 0))),
            png("a bit depth and colour type IHDR does not allow"),
            "{depth} {colour}"
        );
    }
    for edit in [
        |b: &mut Vec<u8>| b[10] = 1,
        |b: &mut Vec<u8>| b[11] = 1,
        |b: &mut Vec<u8>| b[12] = 2,
    ] {
        assert_eq!(
            ok(&small_png(|c| edit(&mut c[0].1))),
            png("an unknown compression, filter or interlace method")
        );
    }
    assert_eq!(
        ok(&small_png(|c| c[0].1.push(0))),
        png("an IHDR that is not 13 bytes")
    );
    assert_eq!(
        ok(&small_png(|c| c[0].1 = ihdr_body(0, 2, 8, 2, 0))),
        png("an edge of zero or past 2^31 - 1")
    );
    // A palette image: PLTE required, before IDAT, indices inside it.
    let pal = |edit: &dyn Fn(&mut Vec<(Vec<u8>, Vec<u8>)>)| {
        small_png(|c| {
            c[0].1 = ihdr_body(2, 2, 8, 3, 0);
            c[1].1 = zlib_stored(&[0, 0, 1, 0, 1, 0]);
            c.insert(1, (b"PLTE".to_vec(), vec![9, 8, 7, 6, 5, 4]));
            edit(c);
        })
    };
    assert_eq!(
        ok(&pal(&|_| {})).unwrap(),
        [9, 8, 7, 6, 5, 4, 6, 5, 4, 9, 8, 7]
    );
    assert_eq!(
        ok(&pal(&|c| {
            c.remove(1);
        })),
        png("a palette image with no PLTE")
    );
    assert_eq!(
        ok(&pal(&|c| c[2].1 = zlib_stored(&[0, 0, 2, 0, 1, 0]))),
        png("a palette index past the palette")
    );
    assert_eq!(
        ok(&pal(&|c| c.swap(1, 2))),
        png("a second PLTE, or one after IDAT")
    );
    assert_eq!(
        ok(&pal(&|c| c[1].1.push(1))),
        png("a palette of 0, past 2^depth or 256, or not whole entries")
    );
    assert_eq!(
        ok(&small_png(|c| {
            c[0].1 = ihdr_body(2, 2, 8, 0, 0);
            c.insert(1, (b"PLTE".to_vec(), vec![1, 2, 3]));
        })),
        png("a palette in a grey image")
    );
    // An RGB image may carry a suggested palette; it is not used.
    assert_eq!(
        ok(&small_png(
            |c| c.insert(1, (b"PLTE".to_vec(), vec![1, 2, 3]))
        ))
        .unwrap(),
        want
    );
}

#[test]
fn image_data_is_held_to_exactly_what_ihdr_implies() {
    let raw = [0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12];
    // 2 x 2 RGB: two rows of 1 + 6 bytes.
    assert_eq!(
        Header {
            width: 2,
            height: 2,
            depth: 8,
            colour: 2,
            interlaced: false
        }
        .inflated_bytes(),
        14
    );
    let mut more = raw.to_vec();
    more.push(0);
    assert_eq!(
        decode_png(&small_png(|c| c[1].1 = zlib_stored(&more))),
        Err(VisionRefusal::Bomb { limit: 14 })
    );
    assert_eq!(
        decode_png(&small_png(|c| c[1].1 = zlib_stored(&raw[..13]))),
        Err(VisionRefusal::Png(
            "image data shorter than its header implies"
        ))
    );
    // A real bomb: a few hundred bytes claiming megabytes stop at the cap.
    let mut bomb = vec![0x78, 0x01];
    // Fixed Huffman: literal 0, then length 258 at distance 1, many times.
    let mut bits: Vec<bool> = vec![true, true, false];
    let code = |bits: &mut Vec<bool>, c: u32, n: u32| {
        for k in (0..n).rev() {
            bits.push((c >> k) & 1 == 1);
        }
    };
    code(&mut bits, 0x30, 8); // literal 0
    for _ in 0..4000 {
        code(&mut bits, 0xc5, 8); // length symbol 285 (258)
        code(&mut bits, 0, 5); // distance 1
    }
    code(&mut bits, 0, 7); // end of block
    let mut byte = 0_u8;
    for (i, b) in bits.iter().enumerate() {
        byte |= u8::from(*b) << (i % 8);
        if i % 8 == 7 {
            bomb.push(byte);
            byte = 0;
        }
    }
    bomb.push(byte);
    let full = zlib_decompress(&[bomb.clone(), vec![0; 4]].concat(), 2_000_000);
    assert!(matches!(full, Err(VisionRefusal::Adler)), "{full:?}");
    assert_eq!(
        zlib_decompress(&[bomb, vec![0; 4]].concat(), 1000),
        Err(VisionRefusal::Bomb { limit: 1000 })
    );
}

#[test]
fn malformed_zlib_streams_are_refused_by_rule() {
    let raw = b"hello, vision";
    let good = zlib_stored(raw);
    assert_eq!(zlib_decompress(&good, 64).unwrap(), raw);
    let inflate = |why: &'static str| Err(VisionRefusal::Inflate(why));
    assert_eq!(zlib_decompress(&[], 8), inflate("no zlib header"));
    assert_eq!(
        zlib_decompress(&[0x79, 0x01, 1], 8),
        inflate("not deflate with a 32 KiB window")
    );
    assert_eq!(
        zlib_decompress(&[0x88, 0x01, 1], 8),
        inflate("not deflate with a 32 KiB window")
    );
    assert_eq!(
        zlib_decompress(&[0x78, 0x02, 1], 8),
        inflate("a zlib header check that fails")
    );
    assert_eq!(
        zlib_decompress(&[0x78, 0xbb, 1], 8),
        inflate("a preset dictionary")
    );
    let mut stored = good.clone();
    stored[5] ^= 1;
    assert_eq!(
        zlib_decompress(&stored, 64),
        inflate("a stored block's length check fails")
    );
    // Block type 3.
    assert_eq!(
        zlib_decompress(&[0x78, 0x01, 0x07], 8),
        inflate("block type 3")
    );
    // A distance before the start: fixed block, length 3 at distance 1 first.
    // bits: final 1, type 01, symbol 257 (0000001, 7 bits), distance 0 (00000).
    let mut back = vec![0x78, 0x01];
    let mut v: u32 = 0b1 | (0b01 << 1);
    let mut n = 3;
    for k in (0..7).rev() {
        v |= ((0b000_0001 >> k) & 1) << n;
        n += 1;
    }
    n += 5;
    back.push((v & 0xff) as u8);
    back.push(((v >> 8) & 0xff) as u8);
    let _ = n;
    assert_eq!(
        zlib_decompress(&back, 64),
        inflate("a distance before the output's start")
    );
    let mut extra = good.clone();
    extra.push(0);
    assert_eq!(
        zlib_decompress(&extra, 64),
        inflate("bytes after the Adler-32")
    );
    assert_eq!(
        zlib_decompress(&good[..good.len() - 2], 64),
        inflate("the stream ends inside a block")
    );
    assert_eq!(
        zlib_decompress(&good[..4], 64),
        inflate("the stream ends inside a block")
    );
}

#[test]
fn huffman_codes_follow_zlib_completeness_rules() {
    assert!(Huffman::new(&[1, 1]).is_ok());
    assert!(Huffman::new(&[2, 2, 2, 2]).is_ok());
    assert!(Huffman::new(&[1, 2, 3, 3]).is_ok());
    // One code of one bit, or none, is the incomplete code zlib allows.
    assert!(Huffman::new(&[1, 0, 0]).is_ok());
    assert!(Huffman::new(&[0, 0, 0]).is_ok());
    assert_eq!(
        Huffman::new(&[1, 1, 1]).err(),
        Some(VisionRefusal::Inflate("an over-subscribed code"))
    );
    assert_eq!(
        Huffman::new(&[2, 2, 2]).err(),
        Some(VisionRefusal::Inflate("an incomplete code"))
    );
    assert_eq!(
        Huffman::new(&[16]).err(),
        Some(VisionRefusal::Inflate("a code length past 15"))
    );
    // Canonical order: [2, 1, 3, 3] codes 10, 0, 110, 111 (MSB first).
    let h = Huffman::new(&[2, 1, 3, 3]).unwrap();
    for (msb, len, sym) in [(0b10_u32, 2, 0), (0b0, 1, 1), (0b110, 3, 2), (0b111, 3, 3)] {
        let lsb = msb.reverse_bits() >> (32 - len);
        let data = [lsb as u8, 0, 0];
        let mut bits = Bits {
            data: &data,
            loaded: 0,
            buf: 0,
            count: 0,
        };
        assert_eq!(h.decode(&mut bits).unwrap(), sym);
        assert_eq!(bits.consumed(), len as usize);
    }
    // Canonical codes past the 9-bit primary table (lengths 1..=15, Kraft = 1).
    let lengths = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15];
    let deep = Huffman::new(&lengths).unwrap();
    for (sym, &len) in lengths.iter().enumerate() {
        let msb = if sym == 15 {
            (1_u32 << 15) - 1
        } else {
            ((1_u32 << len) - 1) & !1
        };
        let lsb = msb.reverse_bits() >> (32 - u32::from(len));
        let data = lsb.to_le_bytes();
        let mut bits = Bits {
            data: &data,
            loaded: 0,
            buf: 0,
            count: 0,
        };
        assert_eq!(deep.decode(&mut bits).unwrap(), sym);
        assert_eq!(bits.consumed(), usize::from(len));
    }
    // Empty table refuses every bit pattern.
    let empty = Huffman::new(&[0, 0]).unwrap();
    let mut bits = Bits {
        data: &[0, 0],
        loaded: 0,
        buf: 0,
        count: 0,
    };
    assert_eq!(
        empty.decode(&mut bits),
        Err(VisionRefusal::Inflate("a bit pattern no code assigns"))
    );
}

#[test]
fn empty_deflate_block_floods_and_truncated_huge_caps_fail_fast() {
    let push_bits = |out: &mut Vec<u8>, acc: &mut u64, nbits: &mut u32, val: u32, n: u32| {
        *acc |= u64::from(val) << *nbits;
        *nbits += n;
        while *nbits >= 8 {
            out.push((*acc & 0xff) as u8);
            *acc >>= 8;
            *nbits -= 8;
        }
    };
    // Flood of 52,428 empty fixed-Huffman blocks (10 bits each: BFINAL=0, BTYPE=01, EOB=256).
    let mut fixed_flood = vec![0x78, 0x01];
    let (mut acc, mut nbits) = (0_u64, 0_u32);
    for _ in 0..52_428 {
        push_bits(&mut fixed_flood, &mut acc, &mut nbits, 0b010, 3);
        push_bits(&mut fixed_flood, &mut acc, &mut nbits, 0, 7);
    }
    push_bits(&mut fixed_flood, &mut acc, &mut nbits, 0b011, 3);
    push_bits(&mut fixed_flood, &mut acc, &mut nbits, 0, 7);
    if nbits > 0 {
        fixed_flood.push((acc & 0xff) as u8);
    }
    fixed_flood.extend_from_slice(&[0, 0, 0, 1]);
    let fixed_png = small_png(|c| {
        c[0].1 = ihdr_body(1, 1, 8, 2, 0);
        c[1].1 = fixed_flood;
    });
    assert_eq!(
        decode_png(&fixed_png),
        Err(VisionRefusal::Inflate("too many empty deflate blocks"))
    );

    // Flood of 6,000 minimal empty dynamic-Huffman blocks (BFINAL=0, BTYPE=10,
    // nlen=257, ndist=1, ncode=18 with symbol 1 -> 1 bit and symbol 18 -> 1 bit,
    // 256 zeros via two symbol-18 repeats, EOB(256) = 1 bit, dist(0) = 1 bit, then EOB).
    let mut dyn_flood = vec![0x78, 0x01];
    let (mut acc, mut nbits) = (0_u64, 0_u32);
    for _ in 0..6_000 {
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 0b100, 3);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 0, 5);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 0, 5);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 14, 4);
        for idx in 0..18 {
            let l = u32::from(idx == 2 || idx == 17);
            push_bits(&mut dyn_flood, &mut acc, &mut nbits, l, 3);
        }
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 1, 1);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 117, 7);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 1, 1);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 117, 7);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 0, 1);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 0, 1);
        push_bits(&mut dyn_flood, &mut acc, &mut nbits, 0, 1);
    }
    push_bits(&mut dyn_flood, &mut acc, &mut nbits, 0b011, 3);
    push_bits(&mut dyn_flood, &mut acc, &mut nbits, 0, 7);
    if nbits > 0 {
        dyn_flood.push((acc & 0xff) as u8);
    }
    dyn_flood.extend_from_slice(&[0, 0, 0, 1]);
    let dyn_png = small_png(|c| {
        c[0].1 = ihdr_body(1, 1, 8, 2, 0);
        c[1].1 = dyn_flood;
    });
    assert_eq!(
        decode_png(&dyn_png),
        Err(VisionRefusal::Inflate("too many empty deflate blocks"))
    );

    // Truncated huge-cap stream must not eagerly reserve `cap` (would OOM -> Bomb if it did).
    assert_eq!(
        zlib_decompress(&[0x78, 0x01], usize::MAX / 2),
        Err(VisionRefusal::Inflate("the stream ends inside a block"))
    );
    // 59-byte truncated 4096x4096 16-bit RGBA PNG (IHDR implies 128 MiB, IDAT is 2 bytes).
    let tiny_huge_ihdr = small_png(|c| {
        c[0].1 = ihdr_body(IMAGE_EDGE_MAX, IMAGE_EDGE_MAX, 16, 6, 0);
        c[1].1 = vec![0x78, 0x01];
    });
    assert_eq!(tiny_huge_ihdr.len(), 59);
    assert_eq!(
        decode_png(&tiny_huge_ihdr),
        Err(VisionRefusal::Inflate("the stream ends inside a block"))
    );
}

#[test]
fn checksums_match_their_standards() {
    assert_eq!(crc32(&[b"123456789"]), 0xcbf4_3926);
    assert_eq!(crc32(&[b"1234", b"56789"]), 0xcbf4_3926);
    assert_eq!(crc32(&[b"IEND"]), 0xae42_6082);
    assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);
    assert_eq!(adler32(b""), 1);
    // Past zlib's NMAX block.
    let long: Vec<u8> = (0..20_000_u32).map(|i| (i * 7 % 251) as u8).collect();
    let (mut a, mut b) = (1_u64, 0_u64);
    for &x in &long {
        a = (a + u64::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    assert_eq!(u64::from(adler32(&long)), b << 16 | a);
}

// ---------------------------------------------------------------------------
// The preprocessor
// ---------------------------------------------------------------------------

fn mini_spec() -> VisionSpec {
    VisionSpec {
        projection_dim: 2304,
        image_size: 640,
        patch_size: 20,
        // Inkling 2 Mini's tower width
        embed_dim: 1024,
        // Inkling 2 Mini's FFN width
        ffn_dim: 4096,
        blocks: 23,
        heads: 16,
        spatial_merge: 2,
        layer_norm_eps: 1e-5,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
    }
}

#[test]
fn grids_pad_to_forty_and_count_merged_tokens() {
    let spec = mini_spec();
    for (w, h) in [
        (40, 40),
        (1, 1),
        (41, 40),
        (40, 79),
        (640, 480),
        (123, 457),
        (39, 1),
        (1000, 7),
        (2560, 2560),
    ] {
        let img = RgbImage::new(w, h, vec![128; (w * h * 3) as usize]).unwrap();
        let p = preprocess_image(&spec, &img).unwrap();
        let (cw, ch) = ((w as usize).div_ceil(40), (h as usize).div_ceil(40));
        assert_eq!((p.width(), p.height()), (cw * 40, ch * 40), "{w}x{h}");
        assert_eq!((p.grid_w(), p.grid_h()), (cw * 2, ch * 2));
        assert_eq!((p.merged_w(), p.merged_h()), (cw, ch));
        assert_eq!(p.tokens(), cw * ch);
        assert_eq!(p.patch_count(), cw * ch * 4);
        assert_eq!(p.patches().len(), p.patch_count() * 1200);
    }
}

#[test]
fn values_normalise_with_negative_padding_in_patch_order() {
    let spec = mini_spec();
    // 41 x 2: one column and 38 rows of padding inside the first window row.
    let mut px = vec![0_u8; 41 * 2 * 3];
    px[0] = 255; // (0, 0) R
    px[(41 + 40) * 3 + 2] = 51; // (40, 1) B
    let img = RgbImage::new(41, 2, px).unwrap();
    let p = preprocess_image(&spec, &img).unwrap();
    let v = p.patches();
    let at = |x: usize, y: usize, c: usize| {
        let (px, py) = (x / 20, y / 20);
        (py * p.grid_w() + px) * 1200 + c * 400 + (y % 20) * 20 + x % 20
    };
    let n = |raw: f32| (raw - 127.5) / 127.5;
    assert_eq!(v[at(0, 0, 0)], n(255.0));
    assert_eq!(v[at(0, 0, 1)], n(0.0));
    assert_eq!(v[at(40, 1, 2)], n(51.0));
    assert_eq!(v[at(40, 1, 1)], n(0.0));
    // Padding is raw -1, normalised like the rest.
    assert_eq!(v[at(41, 1, 0)], n(-1.0));
    assert_eq!(v[at(0, 2, 0)], n(-1.0));
    assert_eq!(v[at(79, 39, 2)], n(-1.0));
    assert!((n(-1.0) - (-1.007_843_1)).abs() < 1e-6);
    // Other means and deviations, channel by channel, f32 as llama.cpp.
    let mut s = mini_spec();
    s.image_mean = [0.48, 0.45, 0.40];
    s.image_std = [0.27, 0.26, 0.28];
    let img = RgbImage::new(1, 1, vec![10, 20, 30]).unwrap();
    let p = preprocess_image(&s, &img).unwrap();
    for (c, raw) in [10.0_f32, 20.0, 30.0].iter().enumerate() {
        let want = (raw - s.image_mean[c] * 255.0) / (s.image_std[c] * 255.0);
        assert_eq!(p.patches()[c * 400], want);
        let pad = (-1.0 - s.image_mean[c] * 255.0) / (s.image_std[c] * 255.0);
        assert_eq!(p.patches()[c * 400 + 1], pad);
    }
}

#[test]
fn oversized_images_resize_to_llama_cpps_size() {
    let spec = mini_spec();
    // From llama.cpp's own calc_size_preserved_ratio, compiled from source.
    let edge = IMAGE_EDGE_MAX as usize;
    for (w, h, rw, rh) in [
        (edge, 1700, 3960, 1640),
        (2600, 2600, 2560, 2560),
        (edge, edge, 2560, 2560),
        (2581, 2581, 2560, 2560),
        (1, edge, 1, edge),
        (edge, 1, edge, 1),
        (3000, 2200, 2960, 2160),
        (2561, 2560, 2560, 2560),
        (4000, 1641, 3960, 1600),
        (1023, 4095, 1023, 4095),
    ] {
        assert_eq!(resized_size(&spec, w, h), (rw, rh), "{w}x{h}");
        let (pw, ph) = (rw.div_ceil(40), rh.div_ceil(40));
        assert!(pw * ph <= INKLING2V_TOKENS_MAX as usize);
    }
    let img = RgbImage::new(2600, 2600, pattern(2600, 2600)).unwrap();
    let p = preprocess_image(&spec, &img).unwrap();
    assert_eq!(
        (p.width(), p.height(), p.tokens()),
        (2560, 2560, INKLING2V_TOKENS_MAX as usize)
    );
}

#[test]
fn bicubic_resize_matches_llama_cpps_resize_pillow() {
    // FNV-1a 64 of llama.cpp's img_tool::resize_pillow (RESIZE_ALGO_BICUBIC),
    // compiled from its source, on the same pattern.
    for (w, h, tw, th, digest) in [
        (37, 23, 20, 11, 0x1101_a295_9690_1e7f_u64),
        (7, 5, 16, 9, 0x8cbb_776d_bf22_5ef7),
        (50, 9, 40, 9, 0x5bd4_074c_0589_d5b7),
        (9, 50, 9, 40, 0xf67b_dccd_a24c_3594),
        (300, 200, 160, 120, 0x774c_ebde_5519_7af4),
    ] {
        let out = resize_bicubic(&pattern(w, h), w as usize, h as usize, tw, th);
        assert_eq!(out.len(), tw * th * 3);
        assert_eq!(fnv(&out), digest, "{w}x{h} -> {tw}x{th}");
    }
}

// ---------------------------------------------------------------------------
// A synthetic tower in a GGUF
// ---------------------------------------------------------------------------

enum Meta {
    Str(&'static str),
    U32(u32),
    F32(f32),
    Bool(bool),
    F32s(Vec<f32>),
}

struct Tensor {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    bytes: Vec<u8>,
}

fn gguf(meta: &[(&str, Meta)], tensors: &[Tensor]) -> Vec<u8> {
    let s = |out: &mut Vec<u8>, v: &str| {
        out.extend_from_slice(&(v.len() as u64).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    };
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        s(&mut out, k);
        match v {
            Meta::Str(x) => {
                out.extend_from_slice(&8_u32.to_le_bytes());
                s(&mut out, x);
            }
            Meta::U32(x) => {
                out.extend_from_slice(&4_u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            Meta::F32(x) => {
                out.extend_from_slice(&6_u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            Meta::Bool(x) => {
                out.extend_from_slice(&7_u32.to_le_bytes());
                out.push(u8::from(*x));
            }
            Meta::F32s(x) => {
                out.extend_from_slice(&9_u32.to_le_bytes());
                out.extend_from_slice(&6_u32.to_le_bytes());
                out.extend_from_slice(&(x.len() as u64).to_le_bytes());
                for v in x {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    let mut data: Vec<u8> = Vec::new();
    for t in tensors {
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        s(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ty.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(&t.bytes);
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    out.extend(data);
    out
}

const D: u64 = 16;
const FFN: u64 = 24;
const HID: u64 = 40;
const PROJ: u64 = 6;
const SIDE: u64 = 3;

fn seed(name: &str) -> u64 {
    name.bytes()
        .enumerate()
        .map(|(i, b)| u64::from(b) * (i as u64 + 1))
        .sum::<u64>()
        % 1000
}

/// The synthetic weight formula (exact in bf16: multiples of 1/256 below 1/4).
fn val(name: &str, i: u64, offset: f32) -> f32 {
    let k = (i * 7919 + seed(name) * 104_729 + 13) % 129;
    offset + (k as f32 - 64.0) / 256.0
}

fn f32_tensor(name: &str, dims: &[u64], offset: f32) -> Tensor {
    let n: u64 = dims.iter().product();
    Tensor {
        name: name.to_owned(),
        dims: dims.to_vec(),
        ty: 0,
        bytes: (0..n)
            .flat_map(|i| val(name, i, offset).to_le_bytes())
            .collect(),
    }
}

fn bf16_tensor(name: &str, dims: &[u64]) -> Tensor {
    let n: u64 = dims.iter().product();
    Tensor {
        name: name.to_owned(),
        dims: dims.to_vec(),
        ty: 30,
        bytes: (0..n)
            .flat_map(|i| {
                let v = val(name, i, 0.0);
                let b = f32_to_bf16(v);
                assert_eq!(bf16_to_f32(b), v);
                b.to_le_bytes()
            })
            .collect(),
    }
}

fn tiny_meta() -> Vec<(&'static str, Meta)> {
    vec![
        ("general.architecture", Meta::Str("clip")),
        ("general.type", Meta::Str("mmproj")),
        ("clip.has_vision_encoder", Meta::Bool(true)),
        ("clip.vision.projector_type", Meta::Str("inkling2v")),
        ("clip.vision.projection_dim", Meta::U32(PROJ as u32)),
        ("clip.vision.image_size", Meta::U32(6)),
        ("clip.vision.patch_size", Meta::U32(2)),
        ("clip.vision.embedding_length", Meta::U32(D as u32)),
        ("clip.vision.feed_forward_length", Meta::U32(FFN as u32)),
        ("clip.vision.block_count", Meta::U32(2)),
        ("clip.vision.attention.head_count", Meta::U32(2)),
        ("clip.vision.spatial_merge_size", Meta::U32(2)),
        ("clip.vision.attention.layer_norm_epsilon", Meta::F32(1e-5)),
        ("clip.vision.image_mean", Meta::F32s(vec![0.48, 0.45, 0.40])),
        ("clip.vision.image_std", Meta::F32s(vec![0.27, 0.26, 0.28])),
    ]
}

fn tiny_tensors() -> Vec<Tensor> {
    let mut t = vec![
        f32_tensor("v.class_embd", &[D], 0.0),
        f32_tensor("v.class_position_embd.weight", &[D], 0.0),
        f32_tensor("v.patch_embd.weight", &[2, 2, 3, D], 0.0),
        f32_tensor("v.position_embd.weight", &[D, SIDE * SIDE], 0.0),
    ];
    for b in 0..2 {
        let n = |s: &str| format!("v.blk.{b}.{s}");
        for s in ["ln1", "ln2"] {
            t.push(f32_tensor(&n(&format!("{s}.weight")), &[D], 1.0));
            t.push(f32_tensor(&n(&format!("{s}.bias")), &[D], 0.0));
        }
        t.push(f32_tensor(&n("ls1.weight"), &[D], 0.0));
        t.push(f32_tensor(&n("ls2.weight"), &[D], 0.0));
        for s in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            t.push(bf16_tensor(&n(&format!("{s}.weight")), &[D, D]));
            t.push(f32_tensor(&n(&format!("{s}.bias")), &[D], 0.0));
        }
        t.push(bf16_tensor(&n("ffn_up.weight"), &[D, FFN]));
        t.push(f32_tensor(&n("ffn_up.bias"), &[FFN], 0.0));
        t.push(bf16_tensor(&n("ffn_down.weight"), &[FFN, D]));
        t.push(f32_tensor(&n("ffn_down.bias"), &[D], 0.0));
    }
    t.push(f32_tensor("v.pre_ln.weight", &[D], 1.0));
    t.push(f32_tensor("v.pre_ln.bias", &[D], 0.0));
    t.push(bf16_tensor("mm.1.weight", &[D * 4, HID]));
    t.push(f32_tensor("mm.1.bias", &[HID], 0.0));
    t.push(bf16_tensor("mm.2.weight", &[HID, PROJ]));
    t
}

fn load(bytes: Vec<u8>) -> Result<MmprojWeights> {
    let mut f = GgufFile::parse(Cursor::new(bytes))?;
    MmprojWeights::load_gguf(&mut f)
}

fn tiny() -> MmprojWeights {
    load(gguf(&tiny_meta(), &tiny_tensors())).unwrap()
}

fn tiny_image() -> RgbImage {
    let mut px = Vec::new();
    for y in 0..4_u32 {
        for x in 0..6_u32 {
            for c in 0..3_u32 {
                px.push(((x * 50 + y * 30 + c * 70) % 256) as u8);
            }
        }
    }
    RgbImage::new(6, 4, px).unwrap()
}

/// An independent `f64` Python reference (not in this repository) of llama.cpp's
/// `mtmd_graph_inkling2v` (with `math.erf`) on this tower and image.
const TINY_EXPECTED: [f32; 12] = [
    1.639311808e+00,
    -2.962018693e+00,
    1.744188749e+00,
    -2.857141751e+00,
    1.894404925e+00,
    -2.752264809e+00,
    1.821709800e+00,
    -2.027848716e+00,
    1.888823225e+00,
    -1.960735291e+00,
    1.745642202e+00,
    -1.893621866e+00,
];

#[test]
fn the_synthetic_tower_loads_every_tensor_checked() {
    let w = tiny();
    assert_eq!(w.tensor_count(), 4 + 2 * 18 + 5);
    let s = w.spec();
    assert_eq!(
        (s.embed_dim, s.heads, s.head_dim(), s.blocks, s.ffn_dim),
        (16, 2, 8, 2, 24)
    );
    assert_eq!((s.patch_size, s.image_size, s.position_side()), (2, 6, 3));
    assert_eq!((s.spatial_merge, s.align(), s.projection_dim), (2, 4, 6));
    assert_eq!(s.image_mean, [0.48, 0.45, 0.40]);
    assert_eq!(w.blocks().len(), 2);
}

#[test]
fn the_forward_pass_matches_the_independent_reference() {
    let w = tiny();
    let p = preprocess_image(w.spec(), &tiny_image()).unwrap();
    // 6 x 4 pads to 8 x 4: a 4 x 2 patch grid against the 3 x 3 table, so
    // the position table is resized; one merged row of two tokens.
    assert_eq!((p.grid_w(), p.grid_h(), p.tokens()), (4, 2, 2));
    let e = encode_cpu(&w, &p).unwrap();
    assert_eq!(
        (e.tokens(), e.dim(), e.merged_w(), e.merged_h()),
        (2, 6, 2, 1)
    );
    for (i, (&got, &want)) in e.values().iter().zip(&TINY_EXPECTED).enumerate() {
        assert!(
            (got - want).abs() <= 2e-5 * want.abs().max(1.0),
            "{i}: {got} vs {want}"
        );
    }
    // Deterministic, and bf16 is the rounding of the f32.
    assert_eq!(encode_cpu(&w, &p).unwrap(), e);
    let b = e.to_bf16();
    assert_eq!(b.len(), 12);
    assert_eq!(b[3], f32_to_bf16(e.values()[3]));
}

#[test]
fn the_position_table_is_used_as_is_on_its_own_grid() {
    let table: Vec<f32> = (0..2 * 9).map(|i| i as f32).collect();
    assert_eq!(positions(&table, 3, 2, 3, 3), table);
    // Bilinear with half-pixel centres: a 3 x 3 grid of x + 10 y to 6 x 3.
    let table: Vec<f32> = (0..9)
        .map(|i| (i % 3) as f32 + 10.0 * (i / 3) as f32)
        .collect();
    let out = positions(&table, 3, 1, 6, 3);
    let row: Vec<f32> = out[..6].to_vec();
    assert_eq!(row, [0.0, 0.25, 0.75, 1.25, 1.75, 2.0]);
    assert_eq!(out[6..12], [10.0, 10.25, 10.75, 11.25, 11.75, 12.0]);
    // Down to 2 x 1: centres at 0.25 + 1.5 k, rows at 1.
    let down = positions(&table, 3, 1, 2, 1);
    for (g, w) in down.iter().zip([10.25_f32, 11.75]) {
        assert!((g - w).abs() < 1e-5, "{g} vs {w}");
    }
}

#[test]
fn rope_turns_pairs_by_ggml_normal_mode() {
    let mut head = [1.0_f32, 0.0, 0.0, 1.0, 5.0, 6.0];
    rope(&mut head, 0, 4, 2, 10_000.0);
    // Pair 0 by 2 rad, pair 1 by 2 * 10000^-0.5 = 0.02 rad; the rest kept.
    assert!((head[0] - 2.0_f32.cos()).abs() < 1e-6);
    assert!((head[1] - 2.0_f32.sin()).abs() < 1e-6);
    assert!((head[2] + 0.02_f32.sin()).abs() < 1e-6);
    assert!((head[3] - 0.02_f32.cos()).abs() < 1e-6);
    assert_eq!(head[4..], [5.0, 6.0]);
    // Position 0 leaves a head alone.
    let mut head = [0.3_f32, -0.7, 0.2, 0.9];
    rope(&mut head, 0, 4, 0, 10_000.0);
    assert_eq!(head, [0.3, -0.7, 0.2, 0.9]);
}

#[test]
fn gelu_and_layer_norm_follow_ggml() {
    for (x, want) in [
        (0.0_f32, 0.0_f32),
        (1.0, 0.841_344_74),
        (-1.0, -0.158_655_26),
        (3.0, 2.995_950_3),
        (-3.0, -0.004_049_7),
    ] {
        assert!((gelu_erf(x) - want).abs() < 2e-7, "{x}");
    }
    let out = layer_norm(
        &[1.0, 2.0, 3.0, 4.0],
        4,
        &[1.0, 2.0, 1.0, 1.0],
        &[0.0, 0.0, 1.0, 0.0],
        0.0,
    );
    let s = 1.0 / 1.25_f32.sqrt();
    let want = [-1.5 * s, -0.5 * s * 2.0, 0.5 * s + 1.0, 1.5 * s];
    for (g, w) in out.iter().zip(want) {
        assert!((g - w).abs() < 1e-6);
    }
}

#[test]
fn malformed_towers_are_refused_by_name() {
    let refuse = |edit: &dyn Fn(&mut Vec<(&'static str, Meta)>, &mut Vec<Tensor>)| {
        let (mut m, mut t) = (tiny_meta(), tiny_tensors());
        edit(&mut m, &mut t);
        load(gguf(&m, &t)).err().unwrap()
    };
    let set = |m: &mut Vec<(&'static str, Meta)>, key: &str, v: Meta| {
        m.iter_mut().find(|(k, _)| *k == key).unwrap().1 = v;
    };
    let meta = VisionRefusal::Metadata;
    assert_eq!(
        refuse(&|m, _| set(m, "clip.vision.projector_type", Meta::Str("qwen2vl"))),
        meta("clip.vision.projector_type")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "general.architecture", Meta::Str("llama"))),
        meta("general.architecture")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "clip.has_vision_encoder", Meta::Bool(false))),
        meta("clip.has_vision_encoder")
    );
    assert_eq!(
        refuse(&|m, _| {
            m.retain(|(k, _)| *k != "clip.vision.block_count");
        }),
        meta("clip.vision.block_count")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "clip.vision.patch_size", Meta::Str("2"))),
        meta("clip.vision.patch_size")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "clip.vision.attention.head_count", Meta::U32(3))),
        meta("clip.vision.attention.head_count")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "clip.vision.attention.head_count", Meta::U32(8))),
        meta("clip.vision.attention.head_count")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "clip.vision.image_size", Meta::U32(7))),
        meta("clip.vision.image_size")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "clip.vision.spatial_merge_size", Meta::U32(1))),
        meta("clip.vision.spatial_merge_size")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "clip.vision.image_std", Meta::F32s(vec![0.5, 0.0, 0.5]))),
        meta("clip.vision.image_std")
    );
    assert_eq!(
        refuse(&|m, _| set(m, "clip.vision.image_mean", Meta::F32s(vec![0.5, 0.5]))),
        meta("clip.vision.image_mean")
    );
    assert_eq!(
        refuse(&|m, _| set(
            m,
            "clip.vision.attention.layer_norm_epsilon",
            Meta::F32(f32::NAN)
        )),
        meta("clip.vision.attention.layer_norm_epsilon")
    );
    let tensor = |name: &str, reason: &'static str| VisionRefusal::Tensor {
        name: name.to_owned(),
        reason,
    };
    assert_eq!(
        refuse(&|_, t| t.retain(|x| x.name != "v.blk.1.ls2.weight")),
        tensor("v.blk.1.ls2.weight", "missing")
    );
    assert_eq!(
        refuse(&|_, t| t.push(f32_tensor("v.post_ln.weight", &[D], 1.0))),
        tensor("v.post_ln.weight", "not a tensor of an inkling2v tower")
    );
    assert_eq!(
        refuse(&|_, t| t.push(f32_tensor("v.blk.2.ln1.weight", &[D], 1.0))),
        tensor("v.blk.2.ln1.weight", "not a tensor of an inkling2v tower")
    );
    assert_eq!(
        refuse(&|_, t| {
            let x = t
                .iter_mut()
                .find(|x| x.name == "v.blk.0.ls1.weight")
                .unwrap();
            *x = f32_tensor("v.blk.0.ls1.weight", &[D + 1], 0.0);
        }),
        tensor("v.blk.0.ls1.weight", "the wrong shape")
    );
    assert_eq!(
        refuse(&|_, t| {
            let x = t
                .iter_mut()
                .find(|x| x.name == "v.blk.0.attn_q.weight")
                .unwrap();
            *x = bf16_tensor("v.blk.0.attn_q.weight", &[D, D, 1]);
        }),
        tensor("v.blk.0.attn_q.weight", "the wrong shape")
    );
    assert_eq!(
        refuse(&|_, t| {
            let x = t
                .iter_mut()
                .find(|x| x.name == "v.blk.1.ffn_up.weight")
                .unwrap();
            x.ty = 1; // F16, same bytes per value
        }),
        tensor("v.blk.1.ffn_up.weight", "the wrong type")
    );
    assert_eq!(
        refuse(&|_, t| {
            let x = t.iter_mut().find(|x| x.name == "v.pre_ln.bias").unwrap();
            x.bytes[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        }),
        VisionRefusal::NonFinite(String::from("v.pre_ln.bias"))
    );
    assert_eq!(
        refuse(&|_, t| {
            let x = t.iter_mut().find(|x| x.name == "mm.2.weight").unwrap();
            x.bytes[2..4].copy_from_slice(&0x7f80_u16.to_le_bytes());
        }),
        VisionRefusal::NonFinite(String::from("mm.2.weight"))
    );
    // The projector's inner width is the file's, but mm.2 must agree.
    assert_eq!(
        refuse(&|_, t| {
            let x = t.iter_mut().find(|x| x.name == "mm.2.weight").unwrap();
            *x = bf16_tensor("mm.2.weight", &[HID + 2, PROJ]);
        }),
        tensor("mm.2.weight", "the wrong shape")
    );
    assert_eq!(
        refuse(&|_, t| t.retain(|x| x.name != "mm.1.weight")),
        tensor("mm.1.weight", "missing")
    );
    // Truncated and garbled files never reach a tensor read.
    let full = gguf(&tiny_meta(), &tiny_tensors());
    for cut in [0, 3, 40, 300, full.len() / 2, full.len() - 1] {
        assert!(
            matches!(load(full[..cut].to_vec()), Err(VisionRefusal::Gguf(_))),
            "cut at {cut}"
        );
    }
    let mut garbled = full.clone();
    garbled[0] = b'X';
    assert_eq!(
        load(garbled).err(),
        Some(VisionRefusal::Gguf(WeightsError::Magic))
    );
}

#[test]
fn an_image_for_another_tower_is_refused() {
    let w = tiny();
    let p = preprocess_image(&mini_spec(), &tiny_image()).unwrap();
    assert_eq!(
        encode_cpu(&w, &p),
        Err(VisionRefusal::Mismatch("the patch size or merge"))
    );
    let mut bad = mini_spec();
    bad.heads = 0;
    assert!(preprocess_image(&bad, &tiny_image()).is_err());
}

// ---------------------------------------------------------------------------
// The real Inkling 2 Mini mmproj
// ---------------------------------------------------------------------------

/// llama.cpp's own `inkling2v` encode of the pattern image (CPU backend,
/// flash attention off; `MTMD_DEBUG_EMBEDDINGS` dump), per token: its L2
/// norm and its values at `LLAMA_PIN_AT`.
const LLAMA_PIN_AT: [usize; 32] = [
    5, 77, 149, 221, 293, 365, 437, 509, 581, 653, 725, 797, 869, 941, 1013, 1085, 1157, 1229,
    1301, 1373, 1445, 1517, 1589, 1661, 1733, 1805, 1877, 1949, 2021, 2093, 2165, 2237,
];
const LLAMA_40: [(f32, [f32; 32]); 1] = [(
    33.4673,
    [
        1.00526, 0.01950, -1.13246, 0.86168, -0.35575, -0.11034, -0.63678, 0.65618, 0.36323,
        0.55940, 1.74817, 0.32712, 0.56804, 0.54183, -0.00143, 0.28365, 0.07428, -0.36034,
        -0.08475, -0.50480, -1.36831, 0.61441, -0.32285, -0.64361, -1.02709, -0.44036, -0.19187,
        -0.32181, -0.14484, -1.65215, -0.47324, -0.24904,
    ],
)];
const LLAMA_80: [(f32, [f32; 32]); 4] = [
    (
        36.2345,
        [
            1.13923, 0.02999, -1.32711, 1.01065, -0.37812, 0.01427, -0.92602, 0.68520, 0.42140,
            0.51538, 1.82698, 0.18116, 0.87506, 0.67593, 0.06179, 0.44161, 0.06034, -0.48622,
            0.01169, -0.68773, -1.45219, 0.68748, -0.53260, -0.81404, -1.17381, -0.43690, -0.28018,
            -0.24087, -0.04634, -1.75822, -0.51508, -0.20602,
        ],
    ),
    (
        57.4453,
        [
            1.31503, 0.21386, 0.88400, 3.18086, -1.89858, -0.67535, -0.32578, 1.55808, 0.29257,
            2.24577, 1.67658, -1.39123, -0.95933, -0.08438, 0.24284, 2.13675, 0.81947, -1.53521,
            -1.39157, -1.67153, -1.47355, -1.07357, 0.36321, -0.71189, -0.91767, 1.00398, -0.08212,
            1.17832, 2.27039, -0.87418, -1.97272, -0.30295,
        ],
    ),
    (
        29.7732,
        [
            0.85590, -0.51256, 0.76459, 0.94213, -0.30832, -0.44952, -0.24200, -0.30162, -0.17140,
            0.62463, 1.74831, -0.54365, 0.96861, -0.09976, 1.08883, 0.36096, -0.31301, -1.33677,
            -0.40726, -1.22409, -0.69660, -0.19436, -0.14743, 0.65172, 0.70050, -0.57787, -0.39341,
            0.02252, -0.05349, 0.65235, -0.46699, 0.96226,
        ],
    ),
    (
        41.0714,
        [
            0.44957, 0.30164, -0.28276, 1.31331, -0.05630, -0.16453, -0.71096, 1.24301, -0.02218,
            0.34740, 1.40496, -0.13568, 0.17565, 0.58006, 0.19389, 0.90683, 0.61185, -1.46126,
            -0.13635, -1.06919, -1.45844, 0.64534, -0.18682, -0.01927, -0.29990, 0.33906, 0.22425,
            0.33021, -0.22234, -1.71928, -0.82481, -0.55815,
        ],
    ),
];

/// Each token's norm within 0.5% of llama.cpp's and each pinned value within
/// 0.02 + 1% (llama.cpp rounds activations to bf16 in its bf16 products; the
/// measured gap is under 0.01 and 0.25% relative L2, cosine above 0.99999).
fn assert_near_llama(e: &VisionEmbeddings, pins: &[(f32, [f32; 32])]) {
    assert_eq!(e.tokens(), pins.len());
    for (t, (norm, values)) in pins.iter().enumerate() {
        let row = &e.values()[t * e.dim()..(t + 1) * e.dim()];
        let got = row
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt() as f32;
        assert!(
            (got - norm).abs() <= 0.005 * norm,
            "token {t}: norm {got} vs {norm}"
        );
        for (&at, &want) in LLAMA_PIN_AT.iter().zip(values) {
            let g = row[at];
            assert!(
                (g - want).abs() <= 0.02 + 0.01 * want.abs(),
                "token {t} [{at}]: {g} vs {want}"
            );
        }
    }
}

/// With `SLIPSTONE_TEST_MMPROJ_GGUF` naming `mmproj-Inkling-2-Mini-BF16.gguf`: all
/// 422 tensors load checked; a 40 x 40 PNG, through a `data:` URL, encodes
/// to one finite, non-zero 2304-wide embedding, and it and an 80 x 80 image
/// (four tokens, the position table resized to 4 x 4) match llama.cpp's own
/// encode. Skipped without it.
#[test]
fn the_real_mmproj_loads_and_encodes_a_png() {
    let Some(path) = std::env::var_os("SLIPSTONE_TEST_MMPROJ_GGUF") else {
        eprintln!("SLIPSTONE_TEST_MMPROJ_GGUF unset: the real mmproj test is skipped");
        return;
    };
    let started = std::time::Instant::now();
    let w = MmprojWeights::open(Path::new(&path)).unwrap();
    let loaded = started.elapsed();
    assert_eq!(w.tensor_count(), 422);
    assert_eq!(w.spec(), &mini_spec());
    let png = rgb_png(40, 40, &pattern(40, 40));
    let url = format!("data:image/png;base64,{}", base64(&png));
    let img = decode_data_url(&url).unwrap();
    let p = preprocess_image(w.spec(), &img).unwrap();
    assert_eq!((p.grid_w(), p.grid_h(), p.tokens()), (2, 2, 1));
    let started = std::time::Instant::now();
    let e = encode_cpu(&w, &p).unwrap();
    let encoded = started.elapsed();
    assert_eq!((e.tokens(), e.dim()), (1, 2304));
    assert!(e.values().iter().all(|v| v.is_finite()));
    let nonzero = e.values().iter().filter(|v| **v != 0.0).count();
    assert!(nonzero > 2000, "{nonzero} non-zero values");
    assert_near_llama(&e, &LLAMA_40);
    let img = RgbImage::new(80, 80, pattern(80, 80)).unwrap();
    let p80 = preprocess_image(w.spec(), &img).unwrap();
    let e80 = encode_cpu(&w, &p80).unwrap();
    assert_eq!((e80.merged_w(), e80.merged_h()), (2, 2));
    assert_near_llama(&e80, &LLAMA_80);
    let norm = e
        .values()
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt();
    let digest = fnv(&e
        .values()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>());
    eprintln!(
        "real mmproj: 422 tensors in {loaded:?}; 40x40 PNG -> [1, 2304] in {encoded:?}; \
         l2 {norm:.6}; first {:?}; fnv {digest:016x}",
        &e.values()[..4]
    );
}
