//! The JPEG decoder against pinned files: each decodes to the SHA-256 of
//! the RGB bytes `stb_image` v2.32 (`stbi_load_from_memory(.., 3)`, the
//! copy `llama.cpp` vendors) gave for it, or for a progressive file, gave
//! for its lossless sequential transcode (`jpegtran`, the same
//! coefficients), as `stb_image`'s own progressive reader stops early.
//! Around them: every prefix refused as truncated, fill bytes and extra
//! segments changing nothing, each refusal from a one-field patch, the
//! scan-count bound at its edge, and seeded mutations that never panic.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    reason = "test fixtures"
)]

use super::jpeg::{
    JPEG_BYTES_MAX, JPEG_EDGE_MAX, JPEG_PIXELS_MAX, JPEG_SCANS_MAX, JpegError, JpegImage,
    decode_jpeg,
};

/// One pinned file: cjpeg (libjpeg-turbo 3.2.1), a small libjpeg encoder
/// for the CMYK, YCCK and RGB colour rules, or ffmpeg's MJPEG encoder.
struct Fixture {
    name: &'static str,
    width: u32,
    height: u32,
    sha256: &'static str,
    b64: &'static str,
}

const FIXTURES: &[Fixture] = &[
    // base_420_std: 910 bytes; stb_image gives these bytes itself
    Fixture {
        name: "base_420_std",
        width: 17,
        height: 19,
        sha256: "fe450f312a6fad1201df678fc433d598129dd9579f426d4dd591a7e56f9ac9fc",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAA",
            "AAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAk",
            "M2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT",
            "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QA",
            "HwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdh",
            "cRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hp",
            "anN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk",
            "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDjfDk8896jXix7BF50nJjwDglcnOSRg/l07eiTanFbWBsknxeG",
            "HMMOxwC7DKqxxkK2QOemepwaxrzT9N8K2bX3kRX8lxiNkEgDqoy24jJz0GTjnI6ZrfhFsdOtLsxxG4YeYkhjLlAV",
            "DDGRgEeuOmCMZ5wxWT060lUlBuK0WyV1+Nv6udOa5s3SVKcruempg/a/Gf8A0C4/++pP/jtFdP8AZof+fW4/If8A",
            "xdFcv9nR/wCfUfuf+Z819Tj2j/XzOR8TSvJN5TkFDyQQOoVWHP1Yn8a67w0N3hyzJJyLePnJzwgI5oor67iKcqeC",
            "w3I7XqJO3VWeh1cSJfW6fr/kO/ta8/vx/wDflP8ACiiiuz6vR/kX3I936ph/+fa+5H//2Q==",
        ),
    },
    // s444: 688 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s444",
        width: 17,
        height: 19,
        sha256: "94afd745db0bf5da339e0006c9ceef2524bbf8647726104d1ae07caa4844a257",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDAREAAhEBAxEB/8QAGQAAAgMBAAAAAAAAAAAAAAAA",
            "BQYBAgQH/8QALhAAAQQABAQBDQAAAAAAAAAAAQIDBBEABiExBRITFJEVQVFSVFVxgZKT0dLT/8QAFwEBAQEBAAAA",
            "AAAAAAAAAAAABgQHBf/EAC0RAAECBAMFCAMAAAAAAAAAAAECEQADBCEFQVETFBVSkRIjMXGBodHwYYLx/9oADAMB",
            "AAIRAxEAPwBNy4++/NQqYlvkDXWc1LdA0Smzdkij4beaSsoymRs03D+94V8Wm1ICpwAvl/THRHuJtRoBhIfqYWbZ",
            "Z5FgFahaUqNWEqsDXa9zRxwUYDNWROWnu3uXDsDc628vSD+OVUuYkoJzaA/d5z91t/U5/XFfDMM51ff1gbulLzK+",
            "+kRM4fw3KsNU7oNT3JFNqQHAFpSLVzEWb2FmtbG14YIpZ9YvYpdObs40bLXWGyakuQtBAGtr9IPsiMeHRJZbaMhQ",
            "6iHC2VlAKQoVYoEemtqIq9ZJlFMlqVLWqwcaD6c4ICuFTVzJa/AE9XjT2zPssjwH74k3NOsX7ORzjqIUczOrce6S",
            "yCg6kEDcJSoa/FRPzxoeGoSA7QkxQWhuy0ObLkMkmxHb1s3ogEa4z/Eq+o47NpO13fbAZh4EB7s+esZpSoG+L/Ky",
            "D5PFvK0z12/so/GEm4U/L7n5h3wuk5Pc/Mf/2Q==",
        ),
    },
    // s422: 625 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s422",
        width: 17,
        height: 19,
        sha256: "ce230b7b4987f0d8a97a27df08b4a3e950a5043d2dc36a70dbe8f4e89b992768",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDASEAAhEBAxEB/8QAGgAAAgIDAAAAAAAAAAAAAAAA",
            "AAYBBQIEB//EAC4QAAEEAAQEAQ0AAAAAAAAAAAECAwQRAAYhMQUSExSRFUFRUlRVcYGSk9HS0//EABkBAQACAwAA",
            "AAAAAAAAAAAAAAUDBgIEB//EACwRAAECAwQJBQEAAAAAAAAAAAEAAgMEEQUTMVISFBUhUXGh0fAGYYGCkbH/2gAM",
            "AwEAAhEDEQA/AE3Lj7781CpiW+QNdZzUt0DRKbN2SKPht5uiPcTajQDCQ/Uws2yzyLAK1C0pUasJVYGu17mjgWfs",
            "p8eMGtFQ0b8MAm7UtC/lHOjUBdwVP3ec/dbf1Of1wYj2ZZmd3n1XPdUlczvPhRM4fw3KsNU7oNT3JFNqQHAFpSLV",
            "zEWb2FmtbG14v2RGPDoksttGQodRDhbKygFIUKsUCPTW1EVetqiykV7b4mgO6mGHunrVnKXcNwppGhrwWz2zPssj",
            "wH74MH6m3ite7gZx+hKOZnVuPdJZBQdSCBuEpUNfion54bstDmy5DJJsR29bN6IBGuLHb8Z8CSl7o00ngHkQa/xY",
            "+pWgzcPmsvK0z12/so/GDEmoS+Xqe6W2XKZOp7r/2Q==",
        ),
    },
    // s440: 626 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s440",
        width: 17,
        height: 19,
        sha256: "d69356acfd16e761c585638c59915de0a1d985cd91f7ccac5f74ac26ce534136",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDARIAAhEBAxEB/8QAGAAAAwEBAAAAAAAAAAAAAAAA",
            "AAUGAgP/xAAuEAABBAAEBAENAAAAAAAAAAABAgMEEQAGITEFEhMUkRVBUVJUVXGBkpPR0tP/xAAYAQADAQEAAAAA",
            "AAAAAAAAAAAFBgcAAv/EACsRAAECAwYEBwEAAAAAAAAAAAEAAgMRIQQFEhQxkRVRUoETFlNhsdHw8f/aAAwDAQAC",
            "EQMRAD8AjcuPvvzUKmJb5A11nNS3QNEps3ZIo+G3mq5nD+G5VhqndBqe5IptSA4AtKRauYizews1rY2vHcS7haG+",
            "DBaSdZf2XNHRecR1IjySK1/apy9xNqNAMJD9TCzbLPIsArULSlRqwlVga7XuaOOzIjHh0SWW2jIUOohwtlZQCkKF",
            "WKBHpraiKvUXwCAxxL2HEJ6kSodDTevdLFuvlttiOgNIoTsEh7vOfutv6nP64p+2Z9lkeA/fG4c30m7H7Q3Jt5N/",
            "d1I5mdW490lkFB1IIG4SlQ1+KifngxUrtAlNOF6aKuy0ObLkMkmxHb1s3ogEa4MTi8rRG8wxYOM4MYpMyqBOmlVN",
            "LKBnHe7z8rXlaZ67f2UfjBhvy8HoGwVCyln6BsF//9k=",
        ),
    },
    // s420: 1196 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s420",
        width: 33,
        height: 41,
        sha256: "f9c5bb064dae92bb2182206bdaa8b1691deaf197a108b2bcf4fbb9ad998f166e",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAApACEDASIAAhEBAxEB/8QAGwAAAgIDAQAAAAAAAAAAAAAA",
            "BQYAAwIEBwH/xAA8EAACAQIFAQMHBw0AAAAAAAABAgMEEQAFEiExQQYTIhUWVGF0gZMUIzI0UdHxMzVTVYOUobGz",
            "wcLS4v/EABkBAAMBAQEAAAAAAAAAAAAAAAQFBgMBAv/EAC0RAAECBAMGBQUAAAAAAAAAAAECBAADEUEFITETFSJR",
            "cZESUmGB8FNikrHS/9oADAMBAAIRAxEAPwBSpKlpYO+kKRvFJo1bEhwpJYgk2GzcHr1ttdVypUtBJF3feCHUVIsX",
            "6gm5FxsD7zuMVPTx5fCwqJQ6PIQiPGQH4tpO4N7W526dQaqaaSpmXQ7wAqFVtOq/jHHB67+okYFU1M5W0mEkjKKe",
            "e7TiCA1UaqGvr8vBLLcmfMZElrxIYQC8DU7r84xHh1XvtZbgci49dunUtZl2SdlqGeaV1pY4UiBY6mXxAIDYbm34",
            "cYXamoiyqho1pcv8pSd3GskdPUENAbDwkAEC/AU24a3DYC04mqJWnqKmqiowxWKindp0D2NowvAtcWBFvCvuUuGc",
            "10lKJ5KZaTUJ/dNSCeZFLxIrdiV4m5oLUt0GsGvPXsl6U/wziYHfI8q9Dy74b/64mMN3Yf5V90/zAW7pfIxqZnk0",
            "k0q2jkcAi0sclwTfV1G+xJsNt/dgv2d7JpUCB6eTu6dXVlmnLtJZWuSLHTe4JAYdOOcMA7J01W3cpJGzK+xGksVJ",
            "vc8WYbkAfZxYb5SZg+Vs9IqLqik0x3bwsVFhzcaht4fVz0NKpc1I4FDK3zXpHmU5myZ23QSK65wm5/n1RktRmtBl",
            "y0kKKxEkr69c+k6QxOrTuL/RsLngDjXoBW1dOlbK9IlPLAWIp13Oo3G7cbkjfbY2+zBY1HcVck+WSrLNMzy1KSgt",
            "3YBZgNIKi4Zjfcmx6dQqGfM81mSmo4jVmoZg7DSNQbcgsDp51W/HBoaLm8ZFLlStT3pTrnlaHzhm2drTPkSxlmbU",
            "9Y2rJ+kr/wB1X78TFfkztD+pqb4f/WJjmza/UR3TG2yTzjo2ZZ7l4ytdeZQOxkI1UNSZZACjb21LYAWvzueLG+E3",
            "Nq6eWZIqaWYl7KjbHVfw32YmxJPPNuhwGyT8tJ+0/lglTfXab2in/wAcUCsNltJalHiKQTneBsRwZs2YCampURqT",
            "bpp76xllOTNUVMoqp2pZA5VVZCdSkm99TD6N1/h72vNchr3yKBMvy2gpagJ81WGQIwsd2sEuCyg38RFjztjxvrie",
            "0v8A1Fw1Sfm2P2KT++ETV/MeN5bteXitYUJHvWlc6wsw5zNlNlEGoGny/vlHJfNvtZ6fTfGqPuxMMeJhttvsT+Ih",
            "Vv15zHaP/9k=",
        ),
    },
    // s411: 578 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s411",
        width: 17,
        height: 19,
        sha256: "6a18d12d9217d477b9ab5a24b47cf0beeb92e1325800c357c234affb309c78ba",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDAUEAAhEBAxEB/8QAGgAAAgIDAAAAAAAAAAAAAAAA",
            "AAYBBQIEB//EAC4QAAEEAAQEAQ0AAAAAAAAAAAECAwQRAAYhMQUSExSRFUFRUlRVcYGSk9HS0//EABYBAQEBAAAA",
            "AAAAAAAAAAAAAAMFBv/EACQRAAEEAQMDBQAAAAAAAAAAAAECAwQRACExQQVRkQYSE2GB/9oADAMBAAIRAxEAPwBN",
            "y4++/NQqYlvkDXWc1LdA0Smzdkij4beboj3E2o0AwkP1MLNss8iwCtQtKVGrCVWBrte5o4p+7zn7rb+pz+uDEN3p",
            "ccvLXJJFnSua34OD6jW1LfSt0kGuPvzkTOH8NyrDVO6DU9yRTakBwBaUi1cxFm9hZrWxteL9kRjw6JLLbRkKHUQ4",
            "WysoBSFCrFAj01tRFXrs9sz7LI8B++DGgkw1FVuHfXzgSHG3pC/eaqt9OBijmZ1bj3SWQUHUggbhKVDX4qJ+eG7L",
            "Q5suQySbEdvWzeiARrjLytM9dv7KPxgxedaQ9LWhwWEhFfo1xURGX50j5E3RHftn/9k=",
        ),
    },
    // s31: 587 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s31",
        width: 17,
        height: 19,
        sha256: "46f93174147bf2a49746dfbfb1aba760f9a1f15289c1fd992d850e4e74d89467",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDATEAAhEBAxEB/8QAGQAAAgMBAAAAAAAAAAAAAAAA",
            "BQYBAgQH/8QALhAAAQQABAQBDQAAAAAAAAAAAQIDBBEABiExBRITFJEVQVFSVFVxgZKT0dLT/8QAFwEBAAMAAAAA",
            "AAAAAAAAAAAABQADBv/EACcRAAEDAwIEBwAAAAAAAAAAAAECAxEABCExQQUGEhMiMmFxgcHw/9oADAMBAAIRAxEA",
            "PwBNy4++/NQqYlvkDXWc1LdA0Smzdkij4beboj3E2o0AwkP1MLNss8iwCtQtKVGrCVWBrte5o4D93nP3W39Tn9cC",
            "XHC2lXCnLgkI0kRM7bHadqt5kfReIR3jBOcfjUTOH8NyrDVO6DU9yRTakBwBaUi1cxFm9hZrWxteD7IjHh0SWW2j",
            "IUOohwtlZQCkKFWKBHpraiKvXT2zPssjwH740VzZrMKcOFZjSNR86UfevJduu2vwwkHONzSjmZ1bj3SWQUHUggbh",
            "KVDX4qJ+eG7LQ5suQySbEdvWzeiARri3laZ67f2UfjDV4A5fNsK8vbmPXqI96j9u29xhaXBI6fs1/9k=",
        ),
    },
    // s14: 602 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s14",
        width: 17,
        height: 19,
        sha256: "4eec2d7bf0334449bb72e31b3078715e0633351a2300acad3276a8f1fa7cf4ca",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDARQAAhIBAxEB/8QAGQAAAwADAAAAAAAAAAAAAAAA",
            "AAMGAgQF/8QALhAAAQQABAQBDQAAAAAAAAAAAQIDBBEABiExBRITFJEVQVFSVFVxgZKT0dLT/8QAGAEAAgMAAAAA",
            "AAAAAAAAAAAABAYCBQf/xAAoEQABAgQEBQUAAAAAAAAAAAABAgMABBEhBRIxkRMUFVHRFlJTgfH/2gAMAwEAAhED",
            "EQA/AI3Lj7781CpiW+QNdZzUt0DRKbN2SKPht5quZw/huVYap3QanuSKbUgOALSkWrmIs3sLNa2NrwnMzq3Huksg",
            "oOpBA3CUqGvxUT88GJuYcJhPBZSSdaftO8P2GgUrFxMzD7Gqq7+THfe4m1GgGEh+phZtlnkWAVqFpSo1YSqwNdr3",
            "NHDmRGPDoksttGQodRDhbKygFIUKsUCPTW1EVeuzloc2XIZJNiO3rZvRAI1wYy3oDCFErQcwrqRSx0Nt7/cF4lMP",
            "eoXWc5yZxappcCttLwiqxuZm5hbT10hRGxiY7vOfutv6nP64p+2Z9lkeA/fGXlaZ67f2UfjBgTpyfiTsfMPXLs+w",
            "bCDeWa7R/9k=",
        ),
    },
    // smix: 616 bytes; stb_image gives these bytes itself
    Fixture {
        name: "smix",
        width: 17,
        height: 19,
        sha256: "6566b95fbdaaa5a46af58d441e4bbd90d36cebb2d03233b912efae002f688e3d",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDASIAAiEBAxEB/8QAGAABAQEBAQAAAAAAAAAAAAAA",
            "AAYFAgf/xAAuEAABAwMCBAENAAAAAAAAAAABAgMRAAQhBjEFEhMUkRVBUVJUVXGBkpPR0tP/xAAZAQACAwEAAAAA",
            "AAAAAAAAAAAABAUGBwL/xAArEQABAgMFBgcAAAAAAAAAAAABAAIDESEFEhQxkQQVUVOB0QYTFlJx8PH/2gAMAwEA",
            "AhEDEQA/AI3Tj7796hV4lvkDXWcyW4BglMmZJEHw283oj3E2rawNkh+LwsyyzyLAK1CUpUYkJVIGdp3MGsa84fw3",
            "Stmq+6DV+5cQ2pAcAWlIlXMRJnYSYzI2mt9kWx4daXZbaNwodRDhbKygFIUIkQCPTG0EROe4lnDaG+TBaSc5fsuK",
            "i9wQGOJew3hPMiVDkaa16pm1bWJhCE90y+lVg93rP3W39Tn9aVT9sz7LceA/elG7m8puh7oVawbeDfvVSOpnVuPd",
            "JZBQckEDcJSoZ+KifnVdpoc2nLMkmRbt5kzhAIzSlalZoEprOLS2iN6hiwb5uXxSZlUCdMqprxIBi4fz2XXla89d",
            "v7KPxSlKt+Hg+waBCncJs/LGgX//2Q==",
        ),
    },
    // sinv: 521 bytes; stb_image gives these bytes itself
    Fixture {
        name: "sinv",
        width: 17,
        height: 19,
        sha256: "4b6f302185d7a404f7d095be3f254d827dd4a06104187533ea173979a7d23fa0",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDAREAAiIBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAA",
            "AwX/xAAnEAABAgMFCQAAAAAAAAAAAAABAwQAAhEFBhIUIRUiMVFUVZKT0v/EABgBAAMBAQAAAAAAAAAAAAAAAAAE",
            "BgUH/8QALREAAAQEAwYGAwAAAAAAAAAAAAECEQMEIVEFFEESExUjUvAGMXGBodFTgpH/2gAMAwEAAhEDEQA/ADu8",
            "xc2YguxUco5sSiZXFUmWQmg10BJFDxIrCk5JmmBu01J/mowUYDFWZRlp5b1NydiOp3p6ewu0SsecXuUunV2crNpe",
            "4UiSUSGpUNaqE5WLs9QziuLGcIoS1Oa6VFLYi/cn/tl+ImuGYZ1q7/UA2smm4BNZNNk9+4OwSZr2v8RruEa8qiOh",
            "4ahJE7Dn+JT8xx2LKbXL2yJmLyMierPrcAA14kIs3D9foU8466lbzMUmQl+n5P7AAA3cpL/jL+EP/9k=",
        ),
    },
    // s24: 542 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s24",
        width: 17,
        height: 19,
        sha256: "aa6c049d9fe589ed2c0841444834d36fec43e3404d2c797f4e84bcba9eae3cd1",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDASQAAhEBAxEB/8QAGAABAQEBAQAAAAAAAAAAAAAA",
            "AAYFAgf/xAAuEAABAwMCBAENAAAAAAAAAAABAgMRAAQhBjEFEhMUkRVBUVJUVXGBkpPR0tP/xAAWAQEBAQAAAAAA",
            "AAAAAAAAAAAEAwX/xAAiEQABAwMDBQAAAAAAAAAAAAABAgMRAAQFFCHwFTFBUWH/2gAMAwEAAhEDEQA/AI3Tj779",
            "6hV4lvkDXWcyW4BglMmZJEHw283oj3E2rawNkh+LwsyyzyLAK1CUpUYkJVIGdp3MGsa84fw3Stmq+6DV+5cQ2pAc",
            "AWlIlXMRJnYSYzI2mt9kWx4daXZbaNwodRDhbKygFIUIkQCPTG0EROZrUzq3HuksgoOSCBuEpUM/FRPzqu00ObTl",
            "mSTIt28yZwgEZpSn5HD2zbKH1CSox2EDz9qWdyVwytFvMhR35vUx3es/dbf1Of1pVP2zPstx4D96V15WvPXb+yj8",
            "UpSidJY4BWfpmvVf/9k=",
        ),
    },
    // s42: 558 bytes; stb_image gives these bytes itself
    Fixture {
        name: "s42",
        width: 17,
        height: 19,
        sha256: "0664c02135fc2890d6bc7c370b11de6ea3ff23c24964301a9504997c3baf164e",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDAUIAAhEBAxEB/8QAGgABAAIDAQAAAAAAAAAAAAAA",
            "AAUGAQIEB//EAC4QAAEDAwIEAQ0AAAAAAAAAAAECAxEABCEGMQUSExSRFUFRUlRVcYGSk9HS0//EABYBAQEBAAAA",
            "AAAAAAAAAAAAAAQDBv/EACURAAEDAwIGAwAAAAAAAAAAAAECAxEABCEFYRITFCIxQVGh4f/aAAwDAQACEQMRAD8A",
            "punH3371CrxLfIGus5ktwDBKZMySIPht5vRHuJtW1gbJD8XhZllnkWAVqEpSoxISqQM7TuYNQ/d6z91t/U5/WlYv",
            "OH8N0rZqvug1fuXENqQHAFpSJVzESZ2EmMyNpqfZFseHWl2W2jcKHUQ4WysoBSFCJEAj0xtBETnp7Zn2W48B+9KG",
            "/paEuFXLBn5+o/aNqrvW3HdBKRGd81UdTOrce6SyCg5IIG4SlQz8VE/Ordpoc2nLMkmRbt5kzhAIzW3la89dv7KP",
            "xSlKUrXqSld44lYkAIifWKqyy25fXPGkHI8jav/Z",
        ),
    },
    // gray: 363 bytes; stb_image gives these bytes itself
    Fixture {
        name: "gray",
        width: 17,
        height: 19,
        sha256: "c5abc33c422c16866ae5eafe3790017890c714e16240d68dc2d1fcda71c5bd1a",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAATABEBAREA/8QAGQAAAgMBAAAAAAAAAAAAAAAABQYBAgQH/8QA",
            "LhAAAQQABAQBDQAAAAAAAAAAAQIDBBEABiExBRITFJEVQVFSVFVxgZKT0dLT/9oACAEBAAA/AE3Lj7781CpiW+QN",
            "dZzUt0DRKbN2SKPht5uiPcTajQDCQ/Uws2yzyLAK1C0pUasJVYGu17mjgP3ec/dbf1Of1xEzh/Dcqw1Tug1PckU2",
            "pAcAWlItXMRZvYWa1sbXg+yIx4dElltoyFDqIcLZWUApChVigR6a2oir109sz7LI8B++FHMzq3HuksgoOpBA3CUq",
            "GvxUT88N2WhzZchkk2I7etm9EAjXFvK0z12/so/GP//Z",
        ),
    },
    // gray_s22: 363 bytes; stb_image gives these bytes itself
    Fixture {
        name: "gray_s22",
        width: 17,
        height: 19,
        sha256: "c5abc33c422c16866ae5eafe3790017890c714e16240d68dc2d1fcda71c5bd1a",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAATABEBASIA/8QAGQAAAgMBAAAAAAAAAAAAAAAABQYBAgQH/8QA",
            "LhAAAQQABAQBDQAAAAAAAAAAAQIDBBEABiExBRITFJEVQVFSVFVxgZKT0dLT/9oACAEBAAA/AE3Lj7781CpiW+QN",
            "dZzUt0DRKbN2SKPht5uiPcTajQDCQ/Uws2yzyLAK1C0pUasJVYGu17mjgP3ec/dbf1Of1xEzh/Dcqw1Tug1PckU2",
            "pAcAWlItXMRZvYWa1sbXg+yIx4dElltoyFDqIcLZWUApChVigR6a2oir109sz7LI8B++FHMzq3HuksgoOpBA3CUq",
            "GvxUT88N2WhzZchkk2I7etm9EAjXFvK0z12/so/GP//Z",
        ),
    },
    // prog: 837 bytes; stb_image gives these bytes itself
    Fixture {
        name: "prog",
        width: 17,
        height: 19,
        sha256: "fe450f312a6fad1201df678fc433d598129dd9579f426d4dd591a7e56f9ac9fc",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wgARCAATABEDASIAAhEBAxEB/8QAGAABAQEBAQAAAAAAAAAAAAAA",
            "AAUEAQb/xAAWAQEBAQAAAAAAAAAAAAAAAAADBQT/2gAMAwEAAhADEAAAAY3osVA0wKYpsiuV16G3f//EABwQAAIC",
            "AwEBAAAAAAAAAAAAAAECAAQDEhMRNP/aAAgBAQABBQKuSXOQKm1yPjx1UGvPUSyfTW+fq8//xAAgEQABAgUFAAAA",
            "AAAAAAAAAAAAAQQCAwUSEyIxM1Jh/9oACAEDAQE/AXTvTaq7mFPCpcsJil9T/8QAIBEAAQMCBwAAAAAAAAAAAAAA",
            "AQACAwRSBRESExQhUf/aAAgBAgEBPwGWja86iOlxxaFiJLYY8rlts8X/xAAiEAABAwMDBQAAAAAAAAAAAAAAAQIR",
            "EiExIjJBM3KRodH/2gAIAQEABj8C1xiV4KJ1xZDpJ7+lcI9XWyNdCVZmDa4gZ2oceD//xAAfEAABBAICAwAAAAAA",
            "AAAAAAABABEhMWHhQfCRwfH/2gAIAQEAAT8hHiDNImyxc2aBwV9xBNegWAt1zMQkaHXW2jOq0D7UuxCzeFf/2gAM",
            "AwEAAgADAAAAECzvv//EABwRAAICAgMAAAAAAAAAAAAAAAABIWERgZHR8P/aAAgBAwEBPxBzXOcZKPNiLd0VOEf/",
            "xAAfEQEBAAECBwAAAAAAAAAAAAABEQAhMUFhkaHR8PH/2gAIAQIBAT8QAJRobBTvPbnynzlTygZxI6ZyPQz/xAAh",
            "EAEBAAIBAgcAAAAAAAAAAAABESExABBBUXGBkcHw8f/aAAgBAQABPxCfh3GBi02qR9tdl86qGJVEpQM6u2PTDgBw",
            "ICWhW6KzNNXgb1CpMoEpBPGaiS5/IOazF5RDYDPmn14alaZK3BTPPpPxz//Z",
        ),
    },
    // prog444: 938 bytes; stb_image stops early on it; these are its bytes for the sequential transcode
    Fixture {
        name: "prog444",
        width: 17,
        height: 19,
        sha256: "94afd745db0bf5da339e0006c9ceef2524bbf8647726104d1ae07caa4844a257",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wgARCAATABEDAREAAhEBAxEB/8QAGAABAQADAAAAAAAAAAAAAAAA",
            "BQEDBAb/xAAXAQEBAQEAAAAAAAAAAAAAAAAFAwYE/9oADAMBAAIQAxAAAAEaKvRcB+nYaMNoRIySuRoUl8/mqk7/",
            "AP/EABwQAAICAwEBAAAAAAAAAAAAAAECAAQDEhMRNP/aAAgBAQABBQKuSXOQKm1yPjx1UGvPUSyfTW+fq8//xAAg",
            "EQABAwQCAwAAAAAAAAAAAAAAAQIDBBMUURESISNx/9oACAEDAQE/Act0nl5XStcnBai2okm0L9yVzVOrNlURJ7l+",
            "mLFo/8QAIREAAQMDBAMAAAAAAAAAAAAAAQACAwQRIhITFFEhgfD/2gAIAQIBAT8BmhszSEKBxzIxXGpuz96QifMd",
            "A8J0LmktJWyFTAKpnk5zor43WxH0v//EACIQAAEDAwMFAAAAAAAAAAAAAAABAhESITEiMkEzcpGh0f/aAAgBAQAG",
            "PwLXGJXgonXFkOknv6Vwj1dbI10JVmYNriBnahx4P//EAB8QAAEEAgIDAAAAAAAAAAAAAAEAESExYeFB8JHB8f/a",
            "AAgBAQABPyEeIM0ibLFzZoHBX3EE16BYC3XMxCRoddbaM6rQPtS7ELN4V//aAAwDAQACAAMAAAAQbNV+/wD/xAAh",
            "EQEAAQIFBQAAAAAAAAAAAAABABEhMUFxkfBRYdHh8f/aAAgBAwEBPxCjAC+X1iBudJyPUWqOB1tfaAwyLvWdnuQW",
            "g6rHSs418z//xAAhEQACAQMDBQAAAAAAAAAAAAABEQAhQVEQMfBhcYGh0f/aAAgBAgEBPxAm6B+6w2N0qWGganNO",
            "3jTlalzTGFbOZRBBjA4bzqQINTC5CQ2IDqnfM5Cfs//EACEQAQEAAgECBwAAAAAAAAAAAAERITEAEEFRcYGRwfDx",
            "/9oACAEBAAE/EJ+HcYGLTapH212XzqoYlUSlAzq7Y9MOAHAgJaFborM01eBvUKkygSkE8ZqJLn8g5rMXlENgM+af",
            "XhqVpkrcFM8+k/HP/9k=",
        ),
    },
    // prog_r7: 852 bytes; stb_image stops early on it; these are its bytes for the sequential transcode
    Fixture {
        name: "prog_r7",
        width: 17,
        height: 19,
        sha256: "fe450f312a6fad1201df678fc433d598129dd9579f426d4dd591a7e56f9ac9fc",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wgARCAATABEDASIAAhEBAxEB/8QAGAABAQEBAQAAAAAAAAAAAAAA",
            "AAUEAQb/xAAWAQEBAQAAAAAAAAAAAAAAAAADBQT/3QAEAAf/2gAMAwEAAhADEAAAAY3osVA0wKYpsiuV16G3f//E",
            "ABwQAAICAwEBAAAAAAAAAAAAAAECAAQDEhMRNP/aAAgBAQABBQKuSXOQKm1yPjx1UGvPUSyfT//QrfP1ef/EACAR",
            "AAECBQUAAAAAAAAAAAAAAAABBAIDBRITIjEzUmH/2gAIAQMBAT8BdO9NqruYU8KlywmKX1P/xAAgEQABAwIHAAAA",
            "AAAAAAAAAAABAAIDBFIFERITFCFR/9oACAECAQE/AZaNrzqI6XHFoWIkthjyuW2zxf/EACIQAAEDAwMFAAAAAAAA",
            "AAAAAAABAhESITEiMkEzcpGh0f/aAAgBAQAGPwLXGJXgonXFkOknv6Vwj1dbI10JVmYNriD/0GdqHHg//8QAHxAA",
            "AQQCAgMAAAAAAAAAAAAAAQARITFh4UHwkcHx/9oACAEBAAE/IR4gzSJssXNmgcFfcQTXoFgLdczEJGh11tozqtA+",
            "1//Ql2IWbwr/2gAMAwEAAgADAAAAECzvv//EABwRAAICAgMAAAAAAAAAAAAAAAABIWERgZHR8P/aAAgBAwEBPxBz",
            "XOcZKPNiLd0VOEf/xAAfEQEBAAECBwAAAAAAAAAAAAABEQAhMUFhkaHR8PH/2gAIAQIBAT8QAJRobBTvPbnynzlT",
            "ygZxI6ZyPQz/xAAhEAEBAAIBAgcAAAAAAAAAAAABESExABBBUXGBkcHw8f/aAAgBAQABPxCfh3GBi02qR9tdl86q",
            "GJVEpQM6u2PTDgBwICWhW6KzNNXgb1CpMoEpBPGaiS5/IOazF5RDYDPmn15//9A1K0yVuCmefSfjn//Z",
        ),
    },
    // prog_deep: 998 bytes; stb_image refuses it; these are its bytes for the sequential transcode
    Fixture {
        name: "prog_deep",
        width: 17,
        height: 19,
        sha256: "fe450f312a6fad1201df678fc433d598129dd9579f426d4dd591a7e56f9ac9fc",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wgARCAATABEDASIAAhEBAxEB/8QAFgABAQEAAAAAAAAAAAAAAAAA",
            "AAIB/8QAFQEBAQAAAAAAAAAAAAAAAAAAAQD/2gAMAwEAAhADEAAABZrNLFImhgX/2gAMAwEAAgADAAAAVHsIgP/a",
            "AAwDAQACAAMAAABDvyDD/9oADAMBAAIAAwAAADKAMMD/2gAMAwEAAgADAAAAIcMoff/aAAwDAQACAAMAAAAQLO+/",
            "/8QAFxAAAwEAAAAAAAAAAAAAAAAAAAIREP/aAAgBAQABAgRSkxhS/wD/xAAaEAACAgMAAAAAAAAAAAAAAAACEAAB",
            "ISJR/9oACAEBAAMJBEfKGYeq/8QAFBABAAAAAAAAAAAAAAAAAAAAMP/aAAgBAQAKPwQf/8QAHBAAAgICAwAAAAAA",
            "AAAAAAAAABEBITFBEGFx/9oACAEBAAE/Q8rKQtjCYLyyknYup4YPBj//xAAeEAACAgICAwAAAAAAAAAAAAAAAREx",
            "IUFhoXGR0f/aAAgBAQABPzJm66l6GmXXCOD39MRp8LFQLaYIA8uDqjx+j//EAB8QAAEEAgIDAAAAAAAAAAAAAAEA",
            "ESExYeFB8JHB8f/aAAgBAQABPyEeIM0ibLFzZoHBX3EE16BYC3XMxCRoddbaM6rQPtS7ELN4V//EACEQAQEAAgEC",
            "BwAAAAAAAAAAAAERITEAEEFRcYGRwfDx/9oACAEBAAE/EJ+HcYGLTapH212XzqoYlUSlAzq7Y9MOAHAgJaFborM0",
            "1eBvUKkygSkE8ZqJLn8g5rMXlENgM+afXhqVpkrcFM8+k/HP/8QAHREAAQMFAQAAAAAAAAAAAAAAAAECIQMEEhNh",
            "cf/aAAgBAgEBPwJ1FFk18LiGN9MUP//EABkRAAMAAwAAAAAAAAAAAAAAAAABESFRYf/aAAgBAgEBPyFzSwRoO4Bx",
            "P//EAB8RAQEAAQIHAAAAAAAAAAAAAAERACExQWGRodHw8f/aAAgBAgEBPxAAlGhsFO89ufKfOVPKBnEjpnI9DP/E",
            "ACQRAAECBAUFAAAAAAAAAAAAAAEAAgMFFCEEBhFRU3GBkdHw/9oACAEDAQE/AJrNiYQhPdqX2uqNuzfu6zIBVw+v",
            "pUmH4x4C/9k=",
        ),
    },
    // prog_nidc: 690 bytes; stb_image stops early on it; these are its bytes for the sequential transcode
    Fixture {
        name: "prog_nidc",
        width: 17,
        height: 19,
        sha256: "fe450f312a6fad1201df678fc433d598129dd9579f426d4dd591a7e56f9ac9fc",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wgARCAATABEDASIAAhEBAxEB/8QAGQAAAgMBAAAAAAAAAAAAAAAA",
            "BQYBAgQH/9oACAEBAAAAAE3ogeD+lRbrf//EABYBAQEBAAAAAAAAAAAAAAAAAAQDBv/aAAgBAhAAAACBdcz/xAAW",
            "AQEBAQAAAAAAAAAAAAAAAAAEBQb/2gAIAQMQAAAATmlXf//EAC4QAAEEAAQEAQ0AAAAAAAAAAAECAwQRAAYhMQUS",
            "ExSRFUFRUlRVcYGSk9HS0//aAAgBAQABPwDLj7781CpiW+QNdZzUt0DRKbN2SKPht5nuJtRoBhIfqYWbZZ5FgFah",
            "aUqNWEqsDXa9zRx3ec/dbf1Of1xM4fw3KsNU7oNT3JFNqQHAFpSLVzEWb2FmtbG14ZEY8OiSy20ZCh1EOFsrKAUh",
            "QqxQI9NbURV69sz7LI8B++MzOrce6SyCg6kEDcJSoa/FRPzxloc2XIZJNiO3rZvRAI1x5Wmeu39lH4x//8QAJxEA",
            "AQMCAgsBAAAAAAAAAAAAAQIDEQAEIZEFBhIUFTFBUlOh0fD/2gAIAQIBAT8AutDtvKDikEpGA5ASPcfprhyfEnI/",
            "a1iWpuyttgxLgBjqIOFbuz2DIV//xAAkEQABAgQFBQAAAAAAAAAAAAABAAIDBRQhBAYRUVNxgZHR8P/aAAgBAwEB",
            "PwCazYmEIT3al9rqjbs37usyAVcPr6VJh+MeAv/Z",
        ),
    },
    // gray_sa: 489 bytes; stb_image stops early on it; these are its bytes for the sequential transcode
    Fixture {
        name: "gray_sa",
        width: 17,
        height: 19,
        sha256: "c5abc33c422c16866ae5eafe3790017890c714e16240d68dc2d1fcda71c5bd1a",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wgALCAATABEBAREA/8QAGAABAQADAAAAAAAAAAAAAAAABQEDBAb/2gAI",
            "AQEAAAABG6LTiGQhe//EACAQAAIBBAEFAAAAAAAAAAAAAAECEQADBBITIjRSU2H/2gAIAQEAAQoCxyS/XBuBU0mt",
            "sz1B7dvFTeANeNWgajxbJMmKxu3SuV/n/8QAIBAAAQIFBQAAAAAAAAAAAAAAAAERAhASITEyQZGh0f/aAAgBAQAL",
            "PwLDrsVtZDv0jWK2SrLtPShwf//EAB8QAAEEAgIDAAAAAAAAAAAAAAEAESExYeFB8JHB8f/aAAgBAQABPyEeIM0i",
            "bLFzZoHBX3EE16BYC3XMxCRoddbaM6rQPtS7ELN4V//aAAgBAQAAABAX/wD/xAAhEAEBAAIBAgcAAAAAAAAAAAAB",
            "ESExABBBUXGBkcHw8f/aAAgBAQABPxCfh3GBi02qR9tdl86qGJVEpQM6u2PTDgBwICWhW6KzNNXgb1CpMoEpBPGa",
            "iS5/IOazF5RDYDPmn14alaZK3BTPPpPxz//Z",
        ),
    },
    // prog_rgb: 758 bytes; stb_image refuses it; these are its bytes for the sequential transcode
    Fixture {
        name: "prog_rgb",
        width: 7,
        height: 13,
        sha256: "5dcf6573ac68848db1ddbd21164e49ffe4b729aa506644eec320898fae040f45",
        b64: concat!(
            "/9j/7gAOQWRvYmUAZAAAAAAA/9sAQwAIBgYHBgUIBwcHCQkICgwUDQwLCwwZEhMPFB0aHx4dGhwcICQuJyAiLCMc",
            "HCg3KSwwMTQ0NB8nOT04MjwuMzQy/8IAEQgADQAHA1IRAEcRAEIRAP/EABgAAAIDAAAAAAAAAAAAAAAAAAEDAgUG",
            "/9oADANSAEcAQgAAAAGQQ+90P//EABkQAAIDAQAAAAAAAAAAAAAAAAEDAgURE//aAAgBUgABBQKyj0LEnf/EABgQ",
            "AAMBAQAAAAAAAAAAAAAAAAEDBAIF/9oACAFHAAEFAuKsZYmQQD//xAAYEAEBAAMAAAAAAAAAAAAAAAAEAgABA//a",
            "AAgBQgABBQJUdl4e9Mr/xAAZEAEAAwEBAAAAAAAAAAAAAAABAAIRIXH/2gAIAVIABj8C4GylG7thd8cn/8QAHRAA",
            "AQQCAwAAAAAAAAAAAAAAEgABAhEDIjFRwf/aAAgBRwAGPwKWQdx9UnIypuq5X//EABsQAAIDAAMAAAAAAAAAAAAA",
            "AAIRAAEhAyNR/9oACAFCAAY/AuwAdeZCChvjWtz/xAAZEAEAAgMAAAAAAAAAAAAAAAARAKEBITH/2gAIAVIAAT8h",
            "RzWxEQNo4Ln/xAAYEAEAAwEAAAAAAAAAAAAAAAABABFRIf/aAAgBRwABPyEegCMKhUu8ANjt9n//xAAbEAABBAMA",
            "AAAAAAAAAAAAAAABABEhYTFRwf/aAAgBQgABPyGACI8T0dosAmBz1i1//9oADANSAEcAQgAAABAL/8QAHBAAAwAB",
            "BQAAAAAAAAAAAAAAAREhQQAxYYGR/9oACAFSAAE/EBLmNRq4F4fmAhFAX7XAGu6cd6//xAAZEAEBAQEBAQAAAAAA",
            "AAAAAAABESFhAEH/2gAIAUcAAT8Qf0hLohgXaHI8ISnzNfquiu+//8QAGhABAQEAAwEAAAAAAAAAAAAAAREhADFB",
            "4f/aAAgBQgABPxAMm3Kjpg+Gvhw4aFvFTwm1a9c//9k=",
        ),
    },
    // r1b: 605 bytes; stb_image gives these bytes itself
    Fixture {
        name: "r1b",
        width: 17,
        height: 19,
        sha256: "fe450f312a6fad1201df678fc433d598129dd9579f426d4dd591a7e56f9ac9fc",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDASIAAhEBAxEB/8QAGQABAQADAQAAAAAAAAAAAAAA",
            "AAYDBAUH/8QALhAAAQMDAgQBDQAAAAAAAAAAAQIDEQAEIQYxBRITFJEVQVFSVFVxgZKT0dLT/8QAFwEBAQEBAAAA",
            "AAAAAAAAAAAABQQDBv/EACoRAAEDAQYDCQAAAAAAAAAAAAEAAgMRBAUGFCGRU9HwEhUxQVFScYGh/90ABAAB/9oA",
            "DAMBAAIRAxEAPwCN04++/eoVeJb5A11nMluAYJTJmSRB8NvN6I9xNq2sDZIfi8LMss8iwCtQlKVGJCVSBnadzBrj",
            "XnD+G6Vs1X3Qav3LiG1IDgC0pEq5iJM7CTGZG0132RbHh1pdlto3Ch1EOFsrKAUhQiRAI9MbQRE5wtVzxzOEjmEt",
            "Gg8AKj9p1VU3rexMQie6pfpqv//Qw93rP3W39Tn9aVT9sz7LceA/elHd3N4TdjzQeTb6N6+1/9HS1M6tx7pLIKDk",
            "ggbhKVDPxUT86rtNDm05ZkkyLdvMmcIBGaUp3ET3R2Kzdg0rIAaeYodEbiQDNx/PJf/So/K1567f2UfilKV1OXh9",
            "g2Cryln4Y2C//9k=",
        ),
    },
    // r7b_444: 1665 bytes; stb_image gives these bytes itself
    Fixture {
        name: "r7b_444",
        width: 33,
        height: 41,
        sha256: "da5a398b8c80e90da19241cdb772002e01a6fb3ecec5d2b7c0aafd21b34e3cc7",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAApACEDAREAAhEBAxEB/8QAGQAAAwEBAQAAAAAAAAAAAAAA",
            "AwQGBQcC/8QAPBAAAgECBQEDBwcNAAAAAAAAAQIDBBEABRIhMUEGEyIVFlRhdIGTFCMyNFHR8TM1U1WDlKGxs8HC",
            "0uL/xAAaAQADAQADAAAAAAAAAAAAAAAEBQYDAAEH/8QAOxEAAQIEBAIGBwUJAAAAAAAAAQIRAAMEIQUSMUFRcRMy",
            "YYGR0QYiM1KhsfAUFRZTgjVCVGJykrLB4f/dAAQAB//aAAwDAQACEQMRAD8AkqSpaWDvpCkbxSaNWxIcKSWIJNhs",
            "3B69bbB1lTNqJIpyBlBf5jj2x6PTV3TB16/CDVcqVLQSRd33gh1FSLF+oJuRcbA+87jAMqimBGdvV7uXOJPF6c1k",
            "3+UG57Br390MZbkz5jIkteJDCAXgandfnGI8Oq99rLcDkXHrtrJxFeHLz0rFR1BBa3JuMJKcU1PMMqlUSCbv2aNY",
            "cY6dS1mXZJ2WoZ5pXWljhSIFjqZfEAgNhubfhxiRXT1GKYgspSCtalKYWG5LOfmY1rJ6Zksyk6iJ3z17JelP8M4Z",
            "fhrEfc+KfOJn7vmcPlEM9PHl8LColDo8hCI8ZAfi2k7g3tbnbp1BrUoIWyQ8W83ERSDMhQJ4W8d4FTTSVMy6HeAF",
            "Qqtp1X8Y44PXf1EjGy5RYAanb/n08MKXJWDOAz3N/Hsj/9B2pqIsqoaNaXL/AClJ3cayR09QQ0BsPCQAQL8BTbhr",
            "cNhOMNWVzDPV0d7OOtro7Pto+sCV5EmesS1CxPDjGLTiaolaeoqaqKjDFYqKd2nQPY2jC8C1xYEW8K+4hRSiVllJ",
            "AUP3gADzcB7733gVFbKmnIlPrbl/E98M/I8q9Dy74b/64C6Wr/MV4nzg7olcTCmZ5NJNKto5HAItLHJcE31dRvsS",
            "bDbf3YdmqTSywsh/rnC6tMybUES2741+zvZNKgQPTyd3Tq6ss05dpLK1yRY6b3BIDDpxzjgxJCUqWoHM3qszAtZ7",
            "uz6wzwvF6uU0pITYsrXTx4coz8/z6oyWozWgy5aSFFYiSV9eufSdIYnVp3F/o2FzwBwYKdeIIlzKhZJAsLBnZ9Bp",
            "zeHOJYJSLkdOhwpfrFjZzezg2vC9AK2rp0rZXpEp5YCxFOu51G43bjckb7bG32YXGbTqnGllA5gSLs1te3bhExTY",
            "OKdYmkuOD3+XKP/RVsn6Sv8A3Vfvxp9ml+7BXRLiyHZOmq27lJI2ZX2I0lipN7nizDcgD7OLDfMKEpednJtEukZk",
            "uziPUmYPlbPSKi6opNMd28LFRYc3GobeH1c9DlMlyiu5uduezxzKKYlQNzs3G7RNmo7irknyyVZZpmeWpSUFu7AL",
            "MBpBUXDMb7k2PTqwFCuolZalJSkaMRfnr2cIq6XElLlIcOQAPhGKhnzPNZkpqOI1ZqGYOw0jUG3ILA6edVvxw06G",
            "VS04UpTJAA+m8o1VhoQ9Uo9a+nHaDeTO0P6mpvh/9YA+8sO/M+B8o7zCOjZlnuXjK115lA7GQjVQ1JlkAKNvbUtg",
            "Ba/O54sb46oaadOVmXKKS2igR/rXuhBRej+I1KehChLa+YFV+zQcX120j//SNm1dPLMkVNLMS9lRtjqv4b7MTYkn",
            "nm3Q4o5WHypYM6eEsm7nZru5Fm+EJ8Tw2bRJCVKzK0fc/WkCynJmqKmUVU7UsgcqqshOpSTe+ph9G6/w9+VRiknM",
            "lNI00HUpLhPB2B1uztpGOG15pi5QVHRhFXmuQ175FAmX5bQUtQE+arDIEYWO7WCXBZQb+Iix52wPLmyjNeaSU7pZ",
            "xyuduW0VhxCWhHTzFKYjqkaPtdW3KI7zb7Wen03xqj7sMnwn+HH9qYT/AIjpPcV4DzhHJPy0n7T+WH9VoO6L/D/Y",
            "DnGlTfXab2in/wAcJsY/ZtT/AEL/AMTEX6Rdf9UVjfXE9pf+ouPP/Qz2M/8AR8lRO0ftzz84/9Pqsn5tj9ik/vhg",
            "rrnnA2I+xPOIjB0Rsf/Z",
        ),
    },
    // q16: 405 bytes; stb_image gives these bytes itself
    Fixture {
        name: "q16",
        width: 7,
        height: 13,
        sha256: "e6f19a69bb4bd61cd9ed5cd3226b2e6187998c010b7fda681b2e02f1308ad0b2",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wCDEAEsATMBZAGcAWsBOgFBAXIBowHUAgwB2wGqAXkBSAFPAYABsQHiAhMC",
            "RAJ8AksCGgHpAbgBhwFWAV0BjgG/AfACIQJSAoMCtAK7AooCWQIoAfcBxgGVAc0B/gIvAmACkQLCAskCmAJnAjYC",
            "BQI9Am4CnwLQAtcCpgJ1Aq0C3gLl/9sAQwEBAgkRCgMECxIZIRoTDAUGDRQbIikxKiMcFQ4HCA8WHSQrMjk6Mywl",
            "HhcQGB8mLTQ7PDUuJyAoLzY9PjcwOD9A/8EAEQgADQAHAwEiAAIRAQMRAf/EABUAAQEAAAAAAAAAAAAAAAAAAAAB",
            "/8QAFhABAQEAAAAAAAAAAAAAAAAAABEB/8QAFQEBAQAAAAAAAAAAAAAAAAAABwj/xAAhEQABAwMEAwAAAAAAAAAA",
            "AAABAgMRBAUhAAYHMRJBcv/aAAwDAQACEQMRAD8AYLIDfcttRcrg5VIJcSuAFdT44IzBwZGoP5vaNx3jX1ABIUGQ",
            "OvbSVRn61//Z",
        ),
    },
    // q1: 411 bytes; stb_image gives these bytes itself
    Fixture {
        name: "q1",
        width: 7,
        height: 13,
        sha256: "96ed7d84ae27f6bb55b3b2dfbd53fac8bfcc25f161168f8171a75678f76e4d07",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wCDEAMgAiYCWAK8AlgB9AMgArwCigK8A4QDUgMgA7YEsAfQBRQEsARMBEwE",
            "sAmSBtYHOgWqB9ALVAn2C+oLuAsiCfYK8Aq+DIAOEBH4DzwMgA1IEP4Negq+CvAPoBVKD9IQ/hKOEyQUHhRQFB4M",
            "HA8KFhIXohXgE4gXcBH4E7oUHhNW/9sAgxEDUgOEA4QEsAQaBLAJLgUUBRQJLhNWDOQK8AzkE1YTVhNWE1YTVhNW",
            "E1YTVhNWE1YTVhNWE1YTVhNWE1YTVhNWE1YTVhNWE1YTVhNWE1YTVhNWE1YTVhNWE1YTVhNWE1YTVhNWE1YTVhNW",
            "E1YTVhNWE1YTVhNWE1YTVhNWE1YTVv/BABEIAA0ABwMBIgACEQEDEQH/xAAUAAEAAAAAAAAAAAAAAAAAAAAA/8QA",
            "FBABAAAAAAAAAAAAAAAAAAAAAP/EABQBAQAAAAAAAAAAAAAAAAAAAAD/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oA",
            "DAMBAAIRAxEAPwAAD//Z",
        ),
    },
    // q100: 533 bytes; stb_image gives these bytes itself
    Fixture {
        name: "q100",
        width: 7,
        height: 13,
        sha256: "3a0259cbdd1736b8e7bd569b5174bf68f0802d851a7faa00cc4e88cc7a6951ea",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEB",
            "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/2wBDAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEB",
            "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAARCAANAAcDASIAAhEBAxEB/8QAFgABAQEAAAAAAAAAAAAAAAAA",
            "AAQJ/8QAHhAAAgIDAQEBAQAAAAAAAAAABAUDBgECBwgAExf/xAAVAQEBAAAAAAAAAAAAAAAAAAAHCP/EAB4RAAID",
            "AAMBAQEAAAAAAAAAAAQFAgMGAQcIExEV/9oADAMBAAIRAxEAPwCTxXyUVx0G5dLEotcX9JWU1wuKEFn0q6ktWV0X",
            "VY7HXJA8dHzo1AOCSmn7FnHrNhmW6eGCSOnVUhA+1y5j49B8gyNBDuiveiS9Tm1wvnTL/wCaYqK6l2C/lvlWNxW1",
            "sY2YW7Wu1S206VwzwUsYLgoBpiIP2zI+N+y/L2Q9ba9j3bkmjXvDNaD5rlPYTDmtCQxqRfq0tfJZtuc3o6P4zGk5",
            "ZZMxONQReNaQBYYBaMaRB/t/Ks/VHpTfdtJM2zcrGkM9QJdUyRL4hjkZ5Y/GWyGdNV5fFoYr2mN84VWjSulP4kXc",
            "cS54/9k=",
        ),
    },
    // seq3: 659 bytes; stb_image gives these bytes itself
    Fixture {
        name: "seq3",
        width: 17,
        height: 19,
        sha256: "fe450f312a6fad1201df678fc433d598129dd9579f426d4dd591a7e56f9ac9fc",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDASIAAhEBAxEB/8QAGQAAAgMBAAAAAAAAAAAAAAAA",
            "BQYBAgQH/8QALhAAAQQABAQBDQAAAAAAAAAAAQIDBBEABiExBRITFJEVQVFSVFVxgZKT0dLT/9oACAEBAAA/AE3L",
            "j7781CpiW+QNdZzUt0DRKbN2SKPht5uiPcTajQDCQ/Uws2yzyLAK1C0pUasJVYGu17mjgP3ec/dbf1Of1xEzh/Dc",
            "qw1Tug1PckU2pAcAWlItXMRZvYWa1sbXg+yIx4dElltoyFDqIcLZWUApChVigR6a2oir109sz7LI8B++FHMzq3Hu",
            "ksgoOpBA3CUqGvxUT88N2WhzZchkk2I7etm9EAjXFvK0z12/so/GP//EABYBAQEBAAAAAAAAAAAAAAAAAAQDBv/E",
            "ACcRAAEDAgILAQAAAAAAAAAAAAECAxEABCGRBQYSFBUxQVJTodHw/9oACAECEQA/AIXWh23lBxSCUjAcgJHuP00X",
            "hyfEnI/a12sS1N2VtsGJcAMdRBwpm7s9gyFf/8QAFgEBAQEAAAAAAAAAAAAAAAAABAUG/8QAJBEAAQIEBQUAAAAA",
            "AAAAAAAAAQACAwUUIQQGEVFTcYGR0fD/2gAIAQMRAD8ATNZsTCEJ7tS+11mqNuzfu6VmQCrh9fSu0mH4x4C//9k=",
        ),
    },
    // seq12_r2: 612 bytes; stb_image gives these bytes itself
    Fixture {
        name: "seq12_r2",
        width: 17,
        height: 19,
        sha256: "fe450f312a6fad1201df678fc433d598129dd9579f426d4dd591a7e56f9ac9fc",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAATABEDASIAAhEBAxEB/8QAGQAAAgMBAAAAAAAAAAAAAAAA",
            "BAYBAwUH/8QALhAAAQQABAQBDQAAAAAAAAAAAQIDBBEABiExBRITFJEVQVFSVFVxgZKT0dLT/90ABAAC/9oACAEB",
            "AAA/AE3Lj7781CpiW+QNdZzUt0DRKbN2SKPht5uiPcTajQDCQ/Uws2yzyLAK1C0pUasJVYGu17mjj//Qp7vOfutv",
            "6nP64iZw/huVYap3QanuSKbUgOALSkWrmIs3sLNa2Nrx/9HYZEY8OiSy20ZCh1EOFsrKAUhQqxQI9NbURV6k9sz7",
            "LI8B++P/0gszOrce6SyCg6kEDcJSoa/FRPzw3ZaHNlyGSTYjt62b0QCNcf/TY/K0z12/so/GP//EABcBAAMBAAAA",
            "AAAAAAAAAAAAAAMEBQb/xAAqEQABAwEGAwkAAAAAAAAAAAABAAIDEQQFBhQhkVPR8BIVMUFRUnGBof/aAAoCAhED",
            "EQA/AAWq545nCRzCWjQeAFR+06qmb1vYmIRPdUv01SvdzeE3Y81msm30b19r/9C7iJ7o7FZuwaVkANPMUOim4kAz",
            "cfzyTmXh9g2Cu5Sz8MbBf//Z",
        ),
    },
    // rgb: 350 bytes; stb_image gives these bytes itself
    Fixture {
        name: "rgb",
        width: 7,
        height: 13,
        sha256: "5dcf6573ac68848db1ddbd21164e49ffe4b729aa506644eec320898fae040f45",
        b64: concat!(
            "/9j/7gAOQWRvYmUAZAAAAAAA/9sAQwAIBgYHBgUIBwcHCQkICgwUDQwLCwwZEhMPFB0aHx4dGhwcICQuJyAiLCMc",
            "HCg3KSwwMTQ0NB8nOT04MjwuMzQy/8AAEQgADQAHA1IRAEcRAEIRAP/EABgAAAIDAAAAAAAAAAAAAAAAAAIEAwYH",
            "/8QAJxAAAQQBAwMDBQAAAAAAAAAAAQIDBBEhBQYSABNBByNhMTKBkeH/2gAMA1IARwBCAAA/AJPUmONRfWplhrvA",
            "5o8bz4Gfi/14FD6LaYxE1OTqSI6UTEx1IIviniXKNAXmwPij8Ckd0Q9Z3aAjUYMJDjS+YDKFN2cjAKleFZ/g6e1H",
            "R3A/DhuTnFOSW33+6gcOPadDfGgc3zvJ8fnq96NtFvYDcl5Utc8S1ttoQlHZ7Q9xas2rlajeetC29PY3hIkQ2ozm",
            "nKZAdU6h3mVCyOP2isqu7P06/9k=",
        ),
    },
    // one: 287 bytes; stb_image gives these bytes itself
    Fixture {
        name: "one",
        width: 1,
        height: 1,
        sha256: "fa429748659155ce8a132c4a542d4f739a7495e4e9d8f662a8d11ac630ff05e3",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIs",
            "IxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy",
            "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAA",
            "AAX/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAABQf/xAAUEQEAAAAAAAAAAAAAAAAA",
            "AAAA/9oADAMBAAIRAxEAPwCAAUWR/9k=",
        ),
    },
    // cmyk: 423 bytes; stb_image gives these bytes itself
    Fixture {
        name: "cmyk",
        width: 7,
        height: 13,
        sha256: "ce0b583b45ce205f73f3b073fcb51152cdc07d9cb003f230bc0dbc9406ee4e1d",
        b64: concat!(
            "/9j/7gAOQWRvYmUAZAAAAAAA/9sAQwAGBAUGBQQGBgUGBwcGCAoQCgoJCQoUDg8MEBcUGBgXFBYWGh0lHxobIxwW",
            "FiAsICMmJykqKRkfLTAtKDAlKCko/8AAFAgADQAHBEMRAE0RAFkRAEsRAP/EABgAAAIDAAAAAAAAAAAAAAAAAAUH",
            "AQMG/8QAJxAAAQMEAgEEAgMAAAAAAAAAAQIDBAUREiETMQYAB0JhCIEUIlH/2gAOBEMATQBZAEsAAD8Ao9kpJpcZ",
            "tMiQ9wEauMin+urk492NvoX+RvP5PVeRNo8KlOSVLp6pSHAcStWQaukknHVlKHV7j7NyPgU6heElS6RUai408jjJ",
            "kOJdIGjshKOynX1c/I3UVXjqa8JixnZDpYekJ0RmpJCDa5OOtKt+j8jcbRa60Y1QnM09pLURyNG4XDyZ8zJcyuRr",
            "HjtobueuvSw8l83d9y3YbCISKWqE248tal/yOYniQnVkhOKRbXfpT+Y02R4NFizpEpqrIfJZSy4zxhBsDlfJQOk2",
            "tYd+sVKr0uQhvPApSTiFAmxsBf8AzrX79f/Z",
        ),
    },
    // ycck: 454 bytes; stb_image gives these bytes itself
    Fixture {
        name: "ycck",
        width: 7,
        height: 13,
        sha256: "713191987cdfc860b7b6565ffdeeccfb8c5fc5208e28c20c0b52f31ea0d090b0",
        b64: concat!(
            "/9j/7gAOQWRvYmUAZAAAAAAC/9sAQwAGBAUGBQQGBgUGBwcGCAoQCgoJCQoUDg8MEBcUGBgXFBYWGh0lHxobIxwW",
            "FiAsICMmJykqKRkfLTAtKDAlKCko/9sAQwEHBwcKCAoTCgoTKBoWGigoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo",
            "KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo/8AAFAgADQAHBAEiAAIRAQMRAQQiAP/EABcAAQEBAQAAAAAAAAAAAAAA",
            "AAAGAgf/xAAlEAABAwMDBAMBAAAAAAAAAAABAgQRAAMSBQYhEyIxQUJRgZH/xAAVAQEBAAAAAAAAAAAAAAAAAAAE",
            "Bv/EACERAAEDAwQDAAAAAAAAAAAAAAECAwQFETEABlFxIUFh/9oADgQBAAIRAxEEAAA/AM7K01N3UHDxLW0l4m0U",
            "kA4AjODA7uZA/sehCr7S9sJ2yVpW7uOi6PaUJ6XTCVLkeSTkpU8n1Siy6Q1V3TLaJcScKxjux8dandwMqqs9clCb",
            "g244v7P3XItXbqtbJatrri6bF5wngjNSSEGJJx44VH4fkZVFOteduEW88ClJOIUCYMAT9eOP2lf/2Q==",
        ),
    },
    // rgb123: 366 bytes; stb_image gives these bytes itself
    Fixture {
        name: "rgb123",
        width: 7,
        height: 13,
        sha256: "473f8970a159d7330324c7b72e5129c1738842540ae76c1c256e3bbe01e19f6a",
        b64: concat!(
            "/9j/7gAOQWRvYmUAZAAAAAAA/9sAQwAGBAUGBQQGBgUGBwcGCAoQCgoJCQoUDg8MEBcUGBgXFBYWGh0lHxobIxwW",
            "FiAsICMmJykqKRkfLTAtKDAlKCko/8AAEQgADQAHAwERAAIRAAMRAP/EABcAAAMBAAAAAAAAAAAAAAAAAAIFBwP/",
            "xAAlEAABAwMEAgIDAAAAAAAAAAABAgMEBREhBhITMQBhB0IIFCL/2gAMAwEAAgADAAA/ANvm2MKpJcVHjs84ObHa",
            "Ff1mwG7q4v7NvqLD+MNIjwqxNqrcZKKgmKtsjcEJ2l2ygAN2bpSe7WPoWW69g13WwSir06nNusr5AI7amgTkYBUv",
            "oKz7sPqLMq1QnRJp8F6oOqdltyZPM2OPZwvBvbYHO7kvk4sO+/KdprRDXxo1MfXNXVEzXG2UISj9fhA5VqzdRVuU",
            "b568rGjqlH1zKlQY8V2krYAeU829yFYuRtttSRlV73PXn//Z",
        ),
    },
    // rgbids_noadobe: 350 bytes; stb_image gives these bytes itself
    Fixture {
        name: "rgbids_noadobe",
        width: 7,
        height: 13,
        sha256: "473f8970a159d7330324c7b72e5129c1738842540ae76c1c256e3bbe01e19f6a",
        b64: concat!(
            "/9j/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0o",
            "MCUoKSj/wAARCAANAAcDUhEARxEAQhEA/8QAFwAAAwEAAAAAAAAAAAAAAAAAAgUHA//EACUQAAEDAwQCAgMAAAAA",
            "AAAAAAECAwQFESEGEhMxAGEHQggUIv/aAAwDUgBHAEIAAD8A2+bYwqklxUeOzzg5sdoV/WbAburi/s2+osP4w0iP",
            "CrE2qtxkoqCYq2yNwQnaXbKAA3ZulJ7tY+hZbr2DXdbBKKvTqc26yvkAjtqaBORgFS+grPuw+osyrVCdEmnwXqg6",
            "p2W3Jk8zY49nC8G9tgc7uS+Tiw778p2mtENfGjUx9c1dUTNcbZQhKP1+EDlWrN1FW5RvnrysaOqUfXMqVBjxXaSt",
            "gB5Tzb3IVi5G221JGVXvc9ef/9k=",
        ),
    },
    // ycc_jfif_adobe0: 435 bytes; stb_image gives these bytes itself
    Fixture {
        name: "ycc_jfif_adobe0",
        width: 7,
        height: 13,
        sha256: "445ff5a704b1f95043bfaf01d52bc7a87f4f5e18d512e4578678849a95ffc708",
        b64: concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsj",
            "HBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo",
            "KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAANAAcDAREAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAA",
            "Agb/xAAiEAACAQIGAwEAAAAAAAAAAAABAgQDEQUGEhMhIgAxQZH/xAAWAQEBAQAAAAAAAAAAAAAAAAAEAwX/xAAp",
            "EQABAwIEAwkAAAAAAAAAAAABAgMRAAUEBhIhEzFBB1FhcXKhscHw/9oADAMBAAIRAxEAPwA5Kw1auISJixaSzFpF",
            "SAdAI12Nh25uB+2+Cx8ynFXFtLT4EAzsDzjzPQ1XtCc46Q2ncT9T8e9X2F5YXLJdXl1JRlHqUXa2wrPceyTqZr8n",
            "543C3dOYVFtDfC0bzOqZ27kxFYlydXcFNtEwYUqfSoJ8Oh/c6//Z",
        ),
    },
    // cmyk_t1: 423 bytes; stb_image gives these bytes itself
    Fixture {
        name: "cmyk_t1",
        width: 7,
        height: 13,
        sha256: "941d4088907667772b086bf4f1a6c7ed388e53b296e80a96a07d565cef7d6193",
        b64: concat!(
            "/9j/7gAOQWRvYmUAZAAAAAAB/9sAQwAGBAUGBQQGBgUGBwcGCAoQCgoJCQoUDg8MEBcUGBgXFBYWGh0lHxobIxwW",
            "FiAsICMmJykqKRkfLTAtKDAlKCko/8AAFAgADQAHBEMRAE0RAFkRAEsRAP/EABgAAAIDAAAAAAAAAAAAAAAAAAUH",
            "AQMG/8QAJxAAAQMEAgEEAgMAAAAAAAAAAQIDBAUREiETMQYAB0JhCIEUIlH/2gAOBEMATQBZAEsAAD8Ao9kpJpcZ",
            "tMiQ9wEauMin+urk492NvoX+RvP5PVeRNo8KlOSVLp6pSHAcStWQaukknHVlKHV7j7NyPgU6heElS6RUai408jjJ",
            "kOJdIGjshKOynX1c/I3UVXjqa8JixnZDpYekJ0RmpJCDa5OOtKt+j8jcbRa60Y1QnM09pLURyNG4XDyZ8zJcyuRr",
            "HjtobueuvSw8l83d9y3YbCISKWqE248tal/yOYniQnVkhOKRbXfpT+Y02R4NFizpEpqrIfJZSy4zxhBsDlfJQOk2",
            "tYd+sVKr0uQhvPApSTiFAmxsBf8AzrX79f/Z",
        ),
    },
    // ff_422: 708 bytes; stb_image gives these bytes itself
    Fixture {
        name: "ff_422",
        width: 17,
        height: 19,
        sha256: "cd084120600a815852b1c1fcd3a444016e086c9dba13243fc9524067872e02b8",
        b64: concat!(
            "/9j//gAQTGF2YzYzLjI0LjEwMAD/2wBDAAgICAkICQsLCwsLCw0MDQ0NDQ0NDQ0NDQ0ODg4REREODg4NDQ4OEBAR",
            "ERITEhERERETExQUFBgYFxccHB0iIin/xACWAAEBAQEBAQAAAAAAAAAAAAAGAAUHAQQBAAMBAQAAAAAAAAAAAAAA",
            "AAYFBAEDEAACAQEFAg4CAwEAAAAAAAABAgMRAAQSIRMFMRRSUxXT0rOTkkEikdRUBjM1c3FhEQABAgQBBwYPAQEA",
            "AAAAAAABAgMEABIRBVMGIVEUMRUTQaIi0dLUkrOTsoGRgnNxYVJ08DUzMv/AABEIABMAEQMBIgACEgADEgD/2gAM",
            "AwEAAhEDEQA/ABuxZZZZ1N4CYRHrPmYqBqEpVy+IutGAH/Mwd3RJL9HDd+DrJScxVhiwSgGWRapG7hQ4SUlQcR9O",
            "KmMkE2xrzc7jsCA3nTjvjTUjK4wsiotX1GTFLjpQBjgAao3Yrb8QgN1u85WMysNRH0zIUV4w4w1QoCvGCCq0K0Bz",
            "Q4ng70W6htpNdCBvKQaU30kqIF5LXYKIdQIipTaSvkqKSk2AvUFixsRfm9ckWJYmYiDdceoStxO5IIH/ACdaiebX",
            "IpjMdQ3DoUhSC4/QoKBBopOixSPrp3zg8I/KPpx+Kf59rhH5R9OPxT/Psn0IuQn9l6e1oRchP7L09hDhOCZeJ9g8",
            "Hl3sTWtHjDtlBssHlXP33ZZ8nD/e15xPbJHbrs74GoQc9w3qiOM6VyZmIz87LthiuzLtvqIIs6nF6YgQS28kHzJs",
            "P21+4f4exisx2F/GXf8AoTsRYozliHYLBYVbCqFKi2kE0pV1VIcuOsCNNp453/woT81n0HJzO8DaIc6nSR86FTud",
            "/wDux8Q+TVPvOF54ydzD1LXOF54ydzD1LfFat14dCZPpL702zdwyDyXTX3pvn//Z",
        ),
    },
];

fn unbase64(text: &str) -> Vec<u8> {
    let digit = |c: u8| match c {
        b'A'..=b'Z' => u32::from(c - b'A'),
        b'a'..=b'z' => u32::from(c - b'a') + 26,
        b'0'..=b'9' => u32::from(c - b'0') + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("not base64: {c}"),
    };
    let mut out = Vec::new();
    for chunk in text.as_bytes().chunks(4) {
        let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        let mut n = 0u32;
        for &c in chunk {
            n = n << 6 | if c == b'=' { 0 } else { digit(c) };
        }
        out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut out, b| {
        write!(out, "{b:02x}").unwrap();
        out
    })
}

fn fixture(name: &str) -> Vec<u8> {
    unbase64(FIXTURES.iter().find(|f| f.name == name).unwrap().b64)
}

fn decode(bytes: &[u8]) -> JpegImage {
    decode_jpeg(bytes).unwrap()
}

/// A marker segment: where its `FF` stands, its marker, and where it ends
/// (for `SOS`, past its entropy-coded data).
#[derive(Clone, Copy, Debug)]
struct Seg {
    at: usize,
    marker: u8,
    end: usize,
}

/// The file's segments in order, `SOI` and `EOI` among them.
fn segments(bytes: &[u8]) -> Vec<Seg> {
    let mut out = vec![Seg {
        at: 0,
        marker: 0xd8,
        end: 2,
    }];
    let mut at = 2;
    while at + 1 < bytes.len() {
        assert_eq!(bytes[at], 0xff, "segment walk lost step at {at}");
        let marker = bytes[at + 1];
        if marker == 0xd9 {
            out.push(Seg {
                at,
                marker,
                end: at + 2,
            });
            break;
        }
        let len = usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        let mut end = at + 2 + len;
        if marker == 0xda {
            while bytes[end] != 0xff || matches!(bytes[end + 1], 0x00 | 0xd0..=0xd7) {
                end += 1;
            }
        }
        out.push(Seg { at, marker, end });
        at = end;
    }
    out
}

fn first(bytes: &[u8], marker: u8) -> Seg {
    *segments(bytes).iter().find(|s| s.marker == marker).unwrap()
}

/// The frame header, whichever `SOFn` it is.
fn sof(bytes: &[u8]) -> Seg {
    *segments(bytes)
        .iter()
        .find(|s| matches!(s.marker, 0xc0..=0xc2))
        .unwrap()
}

fn patched(bytes: &[u8], at: usize, value: u8) -> Vec<u8> {
    let mut out = bytes.to_vec();
    out[at] = value;
    out
}

fn spliced(bytes: &[u8], at: usize, end: usize, with: &[u8]) -> Vec<u8> {
    [&bytes[..at], with, &bytes[end..]].concat()
}

fn without(bytes: &[u8], marker: u8) -> Vec<u8> {
    let mut out = bytes.to_vec();
    for s in segments(bytes).iter().rev().filter(|s| s.marker == marker) {
        out.drain(s.at..s.end);
    }
    out
}

fn before_eoi(bytes: &[u8], with: &[u8]) -> Vec<u8> {
    let eoi = first(bytes, 0xd9).at;
    spliced(bytes, eoi, eoi, with)
}

#[test]
fn fixtures_decode_to_stb_images_bytes() {
    for f in FIXTURES {
        let image = decode_jpeg(&unbase64(f.b64)).unwrap_or_else(|e| panic!("{}: {e}", f.name));
        assert_eq!(
            (image.width, image.height),
            (f.width, f.height),
            "{}",
            f.name
        );
        assert_eq!(
            image.rgb.len(),
            f.width as usize * f.height as usize * 3,
            "{}",
            f.name
        );
        assert_eq!(
            hex(&crate::sha256::sha256(&image.rgb)),
            f.sha256,
            "{}",
            f.name
        );
    }
}

#[test]
fn one_pixel_and_grey_are_exact() {
    let one = decode(&fixture("one"));
    assert_eq!(
        one,
        JpegImage {
            width: 1,
            height: 1,
            rgb: vec![0xff, 0x08, 0x8a]
        }
    );
    for name in ["gray", "gray_s22", "gray_sa"] {
        let grey = decode(&fixture(name));
        assert!(
            grey.rgb.chunks(3).all(|p| p[0] == p[1] && p[1] == p[2]),
            "{name}"
        );
        assert!(
            grey.rgb.chunks(3).any(|p| p[0] != grey.rgb[0]),
            "{name} is flat"
        );
    }
}

/// The fixtures carry what the tests say they cover.
#[test]
fn fixtures_cover_the_modes_and_markers() {
    let mut sofs = std::collections::BTreeSet::new();
    let mut sampling = std::collections::BTreeSet::new();
    let (mut dqt16, mut rst, mut dri, mut multi_scan_seq) = (false, false, false, false);
    let mut adobe = std::collections::BTreeSet::new();
    let mut counts = std::collections::BTreeSet::new();
    for f in FIXTURES {
        let bytes = unbase64(f.b64);
        let segs = segments(&bytes);
        let frame = sof(&bytes);
        sofs.insert(frame.marker);
        let n = usize::from(bytes[frame.at + 9]);
        counts.insert(n);
        for c in 0..n {
            let hv = bytes[frame.at + 11 + 3 * c];
            sampling.insert((hv >> 4, hv & 15));
        }
        for s in &segs {
            match s.marker {
                0xdb => dqt16 |= bytes[s.at + 4] >> 4 == 1,
                0xdd => dri = true,
                0xee if &bytes[s.at + 4..s.at + 10] == b"Adobe\0" => {
                    adobe.insert(bytes[s.at + 15]);
                }
                0xda => {
                    rst |= bytes[s.at..s.end]
                        .windows(2)
                        .any(|w| w[0] == 0xff && (0xd0..=0xd7).contains(&w[1]));
                }
                _ => {}
            }
        }
        multi_scan_seq |=
            frame.marker != 0xc2 && segs.iter().filter(|s| s.marker == 0xda).count() > 1;
    }
    assert_eq!(sofs, [0xc0, 0xc1, 0xc2].into());
    assert_eq!(counts, [1, 3, 4].into());
    for hv in [
        (1, 1),
        (2, 1),
        (1, 2),
        (2, 2),
        (4, 1),
        (3, 1),
        (1, 4),
        (2, 4),
        (4, 2),
    ] {
        assert!(sampling.contains(&hv), "{hv:?}");
    }
    assert_eq!(adobe, [0, 1, 2].into());
    assert!(dqt16 && rst && dri && multi_scan_seq);
}

/// Every proper prefix of a file is refused as truncated, never decoded.
#[test]
fn every_prefix_is_truncated() {
    for name in [
        "base_420_std",
        "prog",
        "prog_r7",
        "r1b",
        "ycck",
        "gray_sa",
        "seq12_r2",
        "prog_rgb",
    ] {
        let bytes = fixture(name);
        assert_eq!(decode_jpeg(&[]), Err(JpegError::Empty));
        for n in 1..bytes.len() {
            assert_eq!(
                decode_jpeg(&bytes[..n]),
                Err(JpegError::Truncated),
                "{name} cut at {n}"
            );
        }
    }
}

/// Fill bytes before markers (restart markers in the entropy data among
/// them), extra `APPn` and `COM` segments, junk between header segments and
/// bytes after `EOI` change no pixel.
#[test]
fn fill_bytes_extra_segments_and_trailing_bytes_change_nothing() {
    for name in ["r1b", "prog_r7", "seq12_r2", "cmyk"] {
        let bytes = fixture(name);
        let want = decode(&bytes);
        let mut filled = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == 0xff
                && i + 1 < bytes.len()
                && !matches!(bytes[i + 1], 0x00 | 0xff | 0xd8)
            {
                filled.extend_from_slice(&[0xff, 0xff, 0xff]);
            } else {
                filled.push(bytes[i]);
            }
            i += 1;
        }
        assert!(filled.len() > bytes.len() + 6, "{name}");
        let extra = [
            &b"\xff\xfe\x00\x07hello"[..],
            b"\xff\xe1\x00\x10Exif\x00\x00\x4d\x4d\x00\x2a\x00\x00\x00\x08",
            b"\xff\xe2\x00\x04\xff\xd9",
        ]
        .concat();
        let dqt = first(&bytes, 0xdb).at;
        for variant in [
            filled,
            [&bytes[..], b"\x00garbage\xff\x00\xff\xd8junk"].concat(),
            spliced(&bytes, 2, 2, &extra),
            spliced(&bytes, dqt, dqt, b"\x12\x34"),
            before_eoi(&bytes, b"\xff\xfe\x00\x04ok"),
        ] {
            assert_eq!(decode(&variant), want, "{name}");
        }
    }
}

/// `DNL` is read where it repeats the frame's height, refused otherwise.
#[test]
fn dnl_must_repeat_the_height() {
    let bytes = fixture("base_420_std");
    assert_eq!(
        decode(&before_eoi(&bytes, b"\xff\xdc\x00\x04\x00\x13")),
        decode(&bytes)
    );
    assert_eq!(
        decode_jpeg(&before_eoi(&bytes, b"\xff\xdc\x00\x04\x00\x14")),
        Err(JpegError::BadDnl)
    );
    assert_eq!(
        decode_jpeg(&before_eoi(&bytes, b"\xff\xdc\x00\x05\x00\x13")),
        Err(JpegError::BadDnl)
    );
}

/// A zero quantisation table decodes, deterministically, to mid-grey.
#[test]
fn zero_quantisation_tables_decode_to_grey() {
    let bytes = fixture("s444");
    let mut zeroed = bytes.clone();
    for s in segments(&bytes).iter().filter(|s| s.marker == 0xdb) {
        let mut at = s.at + 4;
        while at < s.end {
            let wide = zeroed[at] >> 4 == 1;
            let n = if wide { 128 } else { 64 };
            zeroed[at + 1..at + 1 + n].fill(0);
            at += 1 + n;
        }
    }
    let grey = decode(&zeroed);
    assert!(grey.rgb.iter().all(|&v| v == 128));
}

#[test]
fn coding_modes_outside_the_subset_are_refused_by_name() {
    let bytes = fixture("base_420_std");
    let frame = sof(&bytes);
    for (marker, want) in [
        (0xc3, JpegError::Lossless(0xc3)),
        (0xc5, JpegError::Hierarchical(0xc5)),
        (0xc7, JpegError::Hierarchical(0xc7)),
        (0xc9, JpegError::Arithmetic(0xc9)),
        (0xca, JpegError::Arithmetic(0xca)),
        (0xcb, JpegError::Arithmetic(0xcb)),
        (0xcd, JpegError::Arithmetic(0xcd)),
    ] {
        assert_eq!(
            decode_jpeg(&patched(&bytes, frame.at + 1, marker)),
            Err(want)
        );
    }
    let dac = spliced(&bytes, 2, 2, b"\xff\xcc\x00\x06\x00\x00\x00\x00");
    assert_eq!(decode_jpeg(&dac), Err(JpegError::Arithmetic(0xcc)));
    assert_eq!(
        decode_jpeg(&patched(&bytes, frame.at + 4, 12)),
        Err(JpegError::Precision(12))
    );
    let q16 = fixture("q16");
    assert_eq!(
        decode_jpeg(&patched(&q16, sof(&q16).at + 4, 12)),
        Err(JpegError::Precision(12))
    );
}

#[test]
fn frame_geometry_is_bounded() {
    let bytes = fixture("base_420_std");
    let at = sof(&bytes).at;
    let with = |h: u16, w: u16| {
        let mut out = bytes.clone();
        out[at + 5..at + 7].copy_from_slice(&h.to_be_bytes());
        out[at + 7..at + 9].copy_from_slice(&w.to_be_bytes());
        decode_jpeg(&out).map(|image| (image.width, image.height))
    };
    let edge = JPEG_EDGE_MAX as u16;
    assert_eq!(with(19, 0), Err(JpegError::ZeroWidth));
    assert_eq!(with(0, 17), Err(JpegError::DelayedHeight));
    assert_eq!(
        with(1, edge + 1),
        Err(JpegError::Oversized {
            width: JPEG_EDGE_MAX + 1,
            height: 1
        })
    );
    assert_eq!(
        with(edge + 1, 1),
        Err(JpegError::Oversized {
            width: 1,
            height: JPEG_EDGE_MAX + 1
        })
    );
    assert_eq!(
        with(u16::MAX, u16::MAX),
        Err(JpegError::Oversized {
            width: 65535,
            height: 65535
        })
    );
    // The largest frame passes the bounds; its scan then runs out of data.
    assert_eq!(
        u64::from(JPEG_EDGE_MAX) * u64::from(JPEG_EDGE_MAX),
        JPEG_PIXELS_MAX
    );
    assert_eq!(with(edge, edge), Err(JpegError::Truncated));
    assert_eq!(with(edge, 1), Err(JpegError::Truncated));
}

#[test]
fn frame_components_are_checked() {
    let bytes = fixture("base_420_std");
    let at = sof(&bytes).at;
    // Components start at +10: id, sampling, table.
    assert_eq!(
        decode_jpeg(&patched(&bytes, at + 9, 2)),
        Err(JpegError::BadFrame)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, at + 9, 5)),
        Err(JpegError::BadFrame)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, at + 3, 18)),
        Err(JpegError::BadFrame)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, at + 13, bytes[at + 10])),
        Err(JpegError::DuplicateComponent(bytes[at + 10]))
    );
    for hv in [0x02, 0x20, 0x52, 0x25] {
        assert_eq!(
            decode_jpeg(&patched(&bytes, at + 11, hv)),
            Err(JpegError::BadSampling),
            "{hv:02x}"
        );
    }
    // Ratios that are not whole: 3x1 beside 2x1.
    let ratio = patched(&patched(&bytes, at + 11, 0x31), at + 14, 0x21);
    assert_eq!(decode_jpeg(&ratio), Err(JpegError::BadSampling));
    // Twelve blocks in an interleaved MCU (2x2 three times).
    let s444 = fixture("s444");
    let at4 = sof(&s444).at;
    let twelve = patched(
        &patched(&patched(&s444, at4 + 11, 0x22), at4 + 14, 0x22),
        at4 + 17,
        0x22,
    );
    assert_eq!(decode_jpeg(&twelve), Err(JpegError::BadSampling));
    assert_eq!(
        decode_jpeg(&patched(&bytes, at + 12, 4)),
        Err(JpegError::BadFrame)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, at + 12, 3)),
        Err(JpegError::MissingQuantTable(3))
    );
}

#[test]
fn tables_are_checked() {
    let bytes = fixture("base_420_std");
    assert_eq!(
        decode_jpeg(&without(&bytes, 0xc4)),
        Err(JpegError::MissingHuffmanTable)
    );
    assert_eq!(
        decode_jpeg(&without(&bytes, 0xdb)),
        Err(JpegError::MissingQuantTable(0))
    );
    let prog = fixture("prog");
    assert_eq!(
        decode_jpeg(&without(&prog, 0xc4)),
        Err(JpegError::MissingHuffmanTable)
    );
    assert_eq!(
        decode_jpeg(&without(&prog, 0xdb)),
        Err(JpegError::MissingQuantTable(0))
    );
    // Three one-bit codes: oversubscribed.
    let mut over = b"\xff\xc4\x00\x16\x00\x03".to_vec();
    over.extend_from_slice(&[0; 15]);
    over.extend_from_slice(&[1, 2, 3]);
    assert_eq!(
        decode_jpeg(&spliced(&bytes, 2, 2, &over)),
        Err(JpegError::BadHuffmanTable)
    );
    // Exactly full (two one-bit codes) is a table.
    let mut full = b"\xff\xc4\x00\x15\x00\x02".to_vec();
    full.extend_from_slice(&[0; 15]);
    full.extend_from_slice(&[1, 2]);
    assert_eq!(decode(&spliced(&bytes, 2, 2, &full)), decode(&bytes));
    let dht = first(&bytes, 0xc4).at;
    assert_eq!(
        decode_jpeg(&patched(&bytes, dht + 4, 0x20)),
        Err(JpegError::BadHuffmanTable)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, dht + 4, 0x04)),
        Err(JpegError::BadHuffmanTable)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, dht + 3, bytes[dht + 3] - 1)),
        Err(JpegError::BadHuffmanTable)
    );
    let mut many = b"\xff\xc4\x01\x13\x10".to_vec();
    many.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0xff, 0x02, 0, 0, 0, 0, 0, 0, 0]);
    many.extend_from_slice(&[0; 257]);
    assert_eq!(
        decode_jpeg(&spliced(&bytes, 2, 2, &many)),
        Err(JpegError::BadHuffmanTable)
    );
    let dqt = first(&bytes, 0xdb).at;
    assert_eq!(
        decode_jpeg(&patched(&bytes, dqt + 4, 0x20)),
        Err(JpegError::BadQuantTable)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, dqt + 4, 0x04)),
        Err(JpegError::BadQuantTable)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, dqt + 3, bytes[dqt + 3] - 1)),
        Err(JpegError::BadQuantTable)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, dqt + 3, 1)),
        Err(JpegError::BadQuantTable)
    );
    assert_eq!(
        decode_jpeg(&spliced(&bytes, 2, 2, b"\xff\xdd\x00\x05\x00\x01\x00")),
        Err(JpegError::BadRestartInterval)
    );
    assert_eq!(
        decode_jpeg(&spliced(&bytes, 2, 2, b"\xff\xe5\x00\x01")),
        Err(JpegError::BadSegment)
    );
    assert_eq!(
        decode_jpeg(&spliced(&bytes, 2, 2, b"\xff\xfe\x00\x00")),
        Err(JpegError::BadSegment)
    );
    // A 16-bit DC quantiser no DC fits: the product leaves 16 bits.
    let q16 = fixture("q16");
    let at = first(&q16, 0xdb).at;
    assert_eq!(q16[at + 4], 0x10);
    let wide = patched(&patched(&q16, at + 5, 0xff), at + 6, 0xff);
    assert_eq!(decode_jpeg(&wide), Err(JpegError::BadCoefficient));
}

#[test]
fn markers_are_checked() {
    let bytes = fixture("base_420_std");
    assert_eq!(
        decode_jpeg(&patched(&bytes, 1, 0xd9)),
        Err(JpegError::NoSoi)
    );
    assert_eq!(decode_jpeg(&bytes[1..]), Err(JpegError::NoSoi));
    assert_eq!(decode_jpeg(b"\xff\xd8\xff\xd9"), Err(JpegError::NoFrame));
    assert_eq!(
        decode_jpeg(&spliced(&bytes, 2, 2, b"\xff\x01")),
        Err(JpegError::UnexpectedMarker(1))
    );
    assert_eq!(
        decode_jpeg(&spliced(&bytes, 2, 2, b"\xff\xd3")),
        Err(JpegError::UnexpectedMarker(0xd3))
    );
    assert_eq!(
        decode_jpeg(&spliced(&bytes, 2, 2, b"\x00")),
        Err(JpegError::ExpectedMarker)
    );
    let sos = first(&bytes, 0xda);
    let header_len = 2 + usize::from(bytes[sos.at + 3]);
    let early = spliced(&bytes, 2, 2, &bytes[sos.at..sos.at + header_len]);
    assert_eq!(decode_jpeg(&early), Err(JpegError::NoFrame));
    let frame = sof(&bytes);
    assert_eq!(
        decode_jpeg(&before_eoi(&bytes, &bytes[frame.at..frame.end])),
        Err(JpegError::SecondFrame)
    );
    assert_eq!(
        decode_jpeg(&before_eoi(&bytes, b"\xff\xd8")),
        Err(JpegError::UnexpectedMarker(0xd8))
    );
    assert_eq!(
        decode_jpeg(&before_eoi(&bytes, b"\x00\xff\xd9")),
        decode_jpeg(&bytes)
    );
    assert_eq!(
        decode_jpeg(&bytes[..bytes.len() - 2]),
        Err(JpegError::Truncated)
    );
}

#[test]
fn scan_headers_are_checked() {
    let bytes = fixture("base_420_std");
    let sos = first(&bytes, 0xda).at;
    // FF DA Lh Ll Ns, then (id, tables) for each, then Ss Se AhAl.
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 4, 0)),
        Err(JpegError::BadScan)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 4, 2)),
        Err(JpegError::BadScan)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 5, 9)),
        Err(JpegError::BadScan)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 7, bytes[sos + 5])),
        Err(JpegError::BadScan)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 6, 0x40)),
        Err(JpegError::BadScan)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 6, 0x04)),
        Err(JpegError::BadScan)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 6, 0x22)),
        Err(JpegError::MissingHuffmanTable)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 11, 1)),
        Err(JpegError::BadScan)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, sos + 13, 0x10)),
        Err(JpegError::BadScan)
    );
    // A sequential file reads Se as 63 whatever it says, as stb_image does.
    assert_eq!(decode(&patched(&bytes, sos + 12, 5)), decode(&bytes));
    // A sequential component may not come back in a second scan.
    let seq = fixture("seq3");
    let scan = first(&seq, 0xda);
    let twice = spliced(&seq, scan.at, scan.at, &seq[scan.at..scan.end]);
    assert_eq!(decode_jpeg(&twice), Err(JpegError::TooManyScans));
    // Nor be left out of every scan.
    let last = *segments(&seq).iter().rfind(|s| s.marker == 0xda).unwrap();
    assert_eq!(
        decode_jpeg(&spliced(&seq, last.at, last.end, &[])),
        Err(JpegError::MissingScan)
    );
}

#[test]
fn progression_is_bounded() {
    let bytes = fixture("prog");
    let scans: Vec<Seg> = segments(&bytes)
        .into_iter()
        .filter(|s| s.marker == 0xda)
        .collect();
    let dc = scans[0].at;
    assert_eq!(
        bytes[dc + 4],
        3,
        "the first scan is the interleaved DC scan"
    );
    let band = dc + 5 + 2 * 3;
    for (offset, value) in [(0, 1), (1, 1), (1, 64), (2, 0xe0), (2, 0x0e)] {
        assert_eq!(
            decode_jpeg(&patched(&bytes, band + offset, value)),
            Err(JpegError::BadProgression),
            "{offset} {value}"
        );
    }
    let ac = scans[1].at;
    assert_eq!(bytes[ac + 4], 1);
    let ac_band = ac + 7;
    assert_eq!(
        decode_jpeg(&patched(&bytes, ac_band, 0)),
        Err(JpegError::BadProgression)
    );
    assert_eq!(
        decode_jpeg(&patched(&bytes, ac_band, 64)),
        Err(JpegError::BadProgression)
    );
    assert_eq!(
        decode_jpeg(&patched(&patched(&bytes, ac_band, 9), ac_band + 1, 8)),
        Err(JpegError::BadProgression)
    );
}

/// `JPEG_SCANS_MAX` scans decode; one more is refused before its data is
/// 64 spec-compliant Annex G progressive scans are decoded; 65 are refused
/// before the 65th scan's header is read.
#[test]
fn scan_count_is_bounded_at_its_edge() {
    let build = |scans: usize| -> Vec<u8> {
        // Minimal 8x8 3-component progressive JPEG (1 block/comp):
        // DQT 0 (all 1s), DHT DC 0 (1-bit code 0 -> sym 0), DHT AC 0 (1-bit code 0 -> EOB 0x00),
        // SOF2 8x8 3-comp 1x1, 1 interleaved DC scan + `scans - 1` distinct single-band AC scans.
        let mut out = vec![0xff, 0xd8];
        // DQT 0 (8-bit, 64 ones)
        out.extend_from_slice(&[0xff, 0xdb, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        // DHT DC 0: 1 code of len 1 -> sym 0
        out.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x00]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // DHT AC 0: 1 code of len 1 -> sym 0x00 (EOB)
        out.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x10]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // SOF2: 8x8, 3 comps (ids 1,2,3; 1x1; tq 0)
        out.extend_from_slice(&[
            0xff, 0xc2, 0x00, 17, 8, 0, 8, 0, 8, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
        ]);
        // Scan 1: interleaved DC first scan (Ah=0, Al=0), 3 zero bits -> 0x00 byte.
        out.extend_from_slice(&[
            0xff, 0xda, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 0, 0x00, 0x00,
        ]);
        // Scans 2..=scans: distinct (comp, band) AC first scans (63 bands on comp 1, then comp 2..).
        for idx in 0..(scans - 1) {
            let comp_id = (idx / 63) as u8 + 1;
            let k = (idx % 63) as u8 + 1;
            out.extend_from_slice(&[0xff, 0xda, 0x00, 8, 1, comp_id, 0x00, k, k, 0x00, 0x00]);
        }
        out.extend_from_slice(&[0xff, 0xd9]);
        out
    };
    assert!(decode_jpeg(&build(JPEG_SCANS_MAX)).is_ok());
    assert_eq!(
        decode_jpeg(&build(JPEG_SCANS_MAX + 1)),
        Err(JpegError::TooManyScans)
    );
    assert_eq!(
        decode_jpeg(&build(2 * JPEG_SCANS_MAX)),
        Err(JpegError::TooManyScans)
    );
}

#[test]
fn restart_markers_are_required_where_owed() {
    for name in ["r1b", "r7b_444", "seq12_r2", "prog_r7"] {
        let bytes = fixture(name);
        let scans: Vec<Seg> = segments(&bytes)
            .into_iter()
            .filter(|s| s.marker == 0xda)
            .collect();
        let scan = *scans
            .iter()
            .find(|s| {
                bytes[s.at..s.end]
                    .windows(2)
                    .any(|w| w[0] == 0xff && (0xd0..=0xd7).contains(&w[1]))
            })
            .unwrap();
        let rst = scan.at
            + bytes[scan.at..scan.end]
                .windows(2)
                .position(|w| w[0] == 0xff && (0xd0..=0xd7).contains(&w[1]))
                .unwrap();
        // Any restart number is taken, as stb_image takes it.
        assert_eq!(
            decode(&patched(&bytes, rst + 1, 0xd5)),
            decode(&bytes),
            "{name}"
        );
        assert_eq!(
            decode_jpeg(&spliced(&bytes, rst, rst + 2, &[])),
            Err(JpegError::MissingRestart),
            "{name}"
        );
    }
    // A DRI of zero switches restarts off: the markers are then unexpected.
    let bytes = fixture("r1b");
    let dri = first(&bytes, 0xdd).at;
    let off = patched(&patched(&bytes, dri + 4, 0), dri + 5, 0);
    assert!(decode_jpeg(&off).is_err());
}

/// Bits no code decodes (all ones) are refused.
#[test]
fn undecodable_codes_are_refused() {
    for name in ["base_420_std", "s444", "prog", "gray"] {
        let bytes = fixture(name);
        let sos = first(&bytes, 0xda);
        let header = sos.at + 2 + usize::from(bytes[sos.at + 3]);
        let ones = b"\xff\x00".repeat(8);
        let bad = spliced(&bytes, header, header, &ones);
        assert_eq!(decode_jpeg(&bad), Err(JpegError::BadHuffmanCode), "{name}");
    }
}

#[test]
fn input_size_is_bounded() {
    assert_eq!(decode_jpeg(&[]), Err(JpegError::Empty));
    let mut big = fixture("one");
    big.resize(JPEG_BYTES_MAX, 0);
    assert_eq!(decode(&big), decode(&fixture("one")));
    big.push(0);
    assert_eq!(
        decode_jpeg(&big),
        Err(JpegError::TooManyBytes {
            len: JPEG_BYTES_MAX + 1
        })
    );
    assert_eq!(JPEG_BYTES_MAX, super::serve::BODY_BYTES_MAX);
}

#[test]
fn refusals_name_themselves() {
    let all = [
        JpegError::Empty,
        JpegError::TooManyBytes { len: 7 },
        JpegError::NoSoi,
        JpegError::Truncated,
        JpegError::ExpectedMarker,
        JpegError::UnexpectedMarker(1),
        JpegError::Arithmetic(0xc9),
        JpegError::Lossless(0xc3),
        JpegError::Hierarchical(0xc5),
        JpegError::Precision(12),
        JpegError::NoFrame,
        JpegError::SecondFrame,
        JpegError::BadFrame,
        JpegError::DelayedHeight,
        JpegError::ZeroWidth,
        JpegError::Oversized {
            width: 1,
            height: 2,
        },
        JpegError::BadSampling,
        JpegError::DuplicateComponent(1),
        JpegError::BadQuantTable,
        JpegError::MissingQuantTable(2),
        JpegError::BadHuffmanTable,
        JpegError::MissingHuffmanTable,
        JpegError::BadRestartInterval,
        JpegError::BadScan,
        JpegError::BadProgression,
        JpegError::TooManyScans,
        JpegError::BadHuffmanCode,
        JpegError::BadCoefficient,
        JpegError::MissingRestart,
        JpegError::BadDnl,
        JpegError::MissingScan,
        JpegError::BadSegment,
        JpegError::OutOfMemory,
    ];
    let texts: std::collections::BTreeSet<String> = all.iter().map(ToString::to_string).collect();
    assert_eq!(texts.len(), all.len());
    for e in &all {
        let error: &dyn std::error::Error = e;
        assert!(error.to_string().starts_with("JPEG: "), "{e:?}");
    }
    assert!(JpegError::Precision(12).to_string().contains("12-bit"));
    assert!(JpegError::Arithmetic(0xc9).to_string().contains("FFC9"));
}

/// xorshift64*, seeded: the mutations are the same every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Every fixture, mutated 400 ways (bytes flipped, set to `FF` or `00`,
/// cut, repeated, removed), decodes or is refused; none panics, and every
/// image decoded is whole.
#[test]
fn mutations_never_panic() {
    let mut rng = Rng(0x0dd5_eed5_1ce5_0001);
    let (mut decoded, mut refused) = (0usize, 0usize);
    for f in FIXTURES {
        let bytes = unbase64(f.b64);
        for _ in 0..400 {
            let mut m = bytes.clone();
            for _ in 0..=rng.below(4) {
                let at = rng.below(m.len());
                match rng.below(7) {
                    0 => m[at] ^= 1 << rng.below(8),
                    1 => m[at] = 0xff,
                    2 => m[at] = 0,
                    3 => m[at] = rng.next() as u8,
                    4 => m.truncate(at.max(1)),
                    5 => {
                        let end = (at + rng.below(64)).min(m.len());
                        let copy = m[at..end].to_vec();
                        m.splice(at..at, copy);
                    }
                    _ => {
                        let end = (at + rng.below(16)).min(m.len());
                        m.drain(at..end);
                    }
                }
                if m.is_empty() {
                    m.push(0xff);
                }
            }
            match decode_jpeg(&m) {
                Ok(image) => {
                    assert_eq!(
                        image.rgb.len(),
                        image.width as usize * image.height as usize * 3
                    );
                    decoded += 1;
                }
                Err(_) => refused += 1,
            }
        }
    }
    assert!(
        decoded > 1000 && refused > 1000,
        "{decoded} decoded, {refused} refused"
    );
}

/// Random entropy data after each fixture's headers: decoded or refused.
#[test]
fn random_entropy_data_never_panics() {
    let mut rng = Rng(0x5eed_0000_0000_0042);
    for f in FIXTURES {
        let bytes = unbase64(f.b64);
        let sos = first(&bytes, 0xda);
        let header = sos.at + 2 + usize::from(bytes[sos.at + 3]);
        for round in 0..40 {
            let n = 1 + rng.below(if round % 2 == 0 { 64 } else { 4000 });
            let noise: Vec<u8> = (0..n)
                .map(|_| {
                    if rng.below(8) == 0 {
                        0xff
                    } else {
                        rng.next() as u8
                    }
                })
                .collect();
            let m = [&bytes[..header], &noise, b"\xff\xd9"].concat();
            if let Ok(image) = decode_jpeg(&m) {
                assert_eq!(
                    image.rgb.len(),
                    image.width as usize * image.height as usize * 3
                );
            }
        }
    }
}

#[test]
fn dos_hardening_rejects_truncated_alloc_bombs_and_bad_progression() {
    let edge = JPEG_EDGE_MAX as u16;
    let [hi, lo] = edge.to_be_bytes();
    // 24-byte truncated SOF2 and SOF0 claiming 4096x4096 4-comp 3x3: rejected before plane alloc.
    for sof in [0xc2u8, 0xc0u8] {
        let mut tiny = vec![
            0xff, 0xd8, 0xff, sof, 0x00, 20, 8, hi, lo, hi, lo, 4, 1, 0x33, 0, 2, 0x33, 0, 3, 0x33,
            0, 4, 0x33, 0,
        ];
        assert_eq!(tiny.len(), 24);
        assert_eq!(decode_jpeg(&tiny), Err(JpegError::Truncated));
        // Even with DQT + DHT + SOS + 1-byte scan, remaining bytes cannot hold the mandatory DC bits.
        tiny.extend_from_slice(&[0xff, 0xdb, 0x00, 67, 0x00]);
        tiny.extend_from_slice(&[1u8; 64]);
        tiny.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x00]);
        tiny.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        tiny.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x10]);
        tiny.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        tiny.extend_from_slice(&[0xff, 0xda, 0x00, 8, 1, 1, 0x00, 0, 0, 0x00, 0x00]);
        assert_eq!(decode_jpeg(&tiny), Err(JpegError::Truncated));
    }

    // Annex G progressive bit-plane enforcement: uninitialized AC refinement, repeated DC/AC
    // scans, and skipped bit planes are all refused with BadProgression.
    let base_prog = |extra_scan: &[u8]| -> Vec<u8> {
        let mut out = vec![0xff, 0xd8, 0xff, 0xdb, 0x00, 67, 0x00];
        out.extend_from_slice(&[1u8; 64]);
        out.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x00]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        out.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x10]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        out.extend_from_slice(&[0xff, 0xc2, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        out.extend_from_slice(&[0xff, 0xda, 0x00, 8, 1, 1, 0x00, 0, 0, 0x00, 0x00]);
        out.extend_from_slice(extra_scan);
        out.extend_from_slice(&[0xff, 0xd9]);
        out
    };
    // Uninitialized AC refine (Ah=1, Al=0 without prior Al=1 first scan).
    assert_eq!(
        decode_jpeg(&base_prog(&[
            0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1, 63, 0x10, 0x00
        ])),
        Err(JpegError::BadProgression)
    );
    // Repeated DC first scan.
    assert_eq!(
        decode_jpeg(&base_prog(&[
            0xff, 0xda, 0x00, 8, 1, 1, 0x00, 0, 0, 0x00, 0x00
        ])),
        Err(JpegError::BadProgression)
    );
    // Valid AC first at Al=2 followed by skipped plane (Ah=2, Al=0 instead of Al=1).
    assert_eq!(
        decode_jpeg(&base_prog(&[
            0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1, 63, 0x02, 0x00, 0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1,
            63, 0x20, 0x00,
        ])),
        Err(JpegError::BadProgression)
    );
    // Valid AC first at Al=1 followed by Al=0 refinement (zero blocks skipped in O(1)), then
    // repeated Al=0 refinement refused.
    assert!(
        decode_jpeg(&base_prog(&[
            0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1, 63, 0x01, 0x00, 0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1,
            63, 0x10, 0x00,
        ]))
        .is_ok()
    );
    assert_eq!(
        decode_jpeg(&base_prog(&[
            0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1, 63, 0x01, 0x00, 0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1,
            63, 0x10, 0x00, 0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1, 63, 0x10, 0x00,
        ])),
        Err(JpegError::BadProgression)
    );
    // Progressive image with AC scan only (no DC scan) is refused with MissingScan.
    let mut no_dc = vec![0xff, 0xd8, 0xff, 0xdb, 0x00, 67, 0x00];
    no_dc.extend_from_slice(&[1u8; 64]);
    no_dc.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x10]);
    no_dc.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
    no_dc.extend_from_slice(&[0xff, 0xc2, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    no_dc.extend_from_slice(&[
        0xff, 0xda, 0x00, 8, 1, 1, 0x00, 1, 63, 0x00, 0x00, 0xff, 0xd9,
    ]);
    assert_eq!(decode_jpeg(&no_dc), Err(JpegError::MissingScan));

    // 256-symbol Huffman table with index 255 at code length 9 (<= FAST_BITS) mapping to EOB=0x00:
    // decodes cleanly through the fast table without colliding with the miss sentinel.
    let mut sym256 = vec![0xff, 0xd8, 0xff, 0xdb, 0x00, 67, 0x00];
    sym256.extend_from_slice(&[1u8; 64]);
    sym256.extend_from_slice(&[0xff, 0xc4, 0x00, 20, 0x00]);
    sym256.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
    // DHT AC 0: len = 2 + 1 + 16 + 256 = 275 (0x0113); 255 8-bit codes (1..=255) + 1 9-bit EOB (0).
    sym256.extend_from_slice(&[0xff, 0xc4, 0x01, 0x13, 0x10]);
    sym256.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 255, 1, 0, 0, 0, 0, 0, 0, 0]);
    for v in 1..=255u8 {
        sym256.push(v);
    }
    sym256.push(0x00);
    sym256.extend_from_slice(&[0xff, 0xc0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    // Scan: DC=0 (bit 0) + AC EOB (9 bits 111111110) -> 0b0111_1111, 0b1011_1111 (padded with 1s).
    sym256.extend_from_slice(&[
        0xff, 0xda, 0x00, 8, 1, 1, 0x00, 0, 63, 0x00, 0x7f, 0xbf, 0xff, 0xd9,
    ]);
    assert!(decode_jpeg(&sym256).is_ok());
}
