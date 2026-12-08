//! TinyASR's lab card and model picker strings, kept beside the main tables so
//! they stay under the source cap.
//!
//! Columns: Polish, Chinese (Simplified), Japanese, German, Spanish, Ukrainian.

#[rustfmt::skip]
pub(super) const TRANSLATIONS: &[(&str, [&str; 6])] = &[
    ("TinyASR", ["TinyASR", "TinyASR", "TinyASR", "TinyASR", "TinyASR", "TinyASR"]),
    ("Offer TinyASR, a small offline model for English, Spanish, Italian, and Portuguese, with live words while you speak", ["Oferuj TinyASR, mały model offline dla angielskiego, hiszpańskiego, włoskiego i portugalskiego, ze słowami na żywo podczas mówienia", "在语音模型列表中提供 TinyASR，这是一个适用于英语、西班牙语、意大利语和葡萄牙语的小型离线模型，说话时显示实时文字", "音声モデルの一覧に、英語、スペイン語、イタリア語、ポルトガル語に対応した小型オフラインモデル TinyASR を追加し、話すそばからライブ文字を表示します", "Biete TinyASR an, ein kleines Offline-Modell für Englisch, Spanisch, Italienisch und Portugiesisch, mit Live-Text beim Sprechen", "Ofrece TinyASR, un modelo offline pequeño para inglés, español, italiano y portugués, con texto en vivo mientras hablas", "Пропонуйте TinyASR, невелику офлайн-модель для англійської, іспанської, італійської та португальської, з живим текстом під час мовлення"]),
    ("A tiny offline model for English, Spanish, Italian, and Portuguese, with live words", ["Mały model offline dla angielskiego, hiszpańskiego, włoskiego i portugalskiego, ze słowami na żywo", "适用于英语、西班牙语、意大利语和葡萄牙语的小型离线模型，带实时文字", "英語、スペイン語、イタリア語、ポルトガル語に対応した小型オフラインモデル。話すそばからライブ文字", "Ein kleines Offline-Modell für Englisch, Spanisch, Italienisch und Portugiesisch, mit Live-Text", "Un modelo offline pequeño para inglés, español, italiano y portugués, con texto en vivo", "Невелика офлайн-модель для англійської, іспанської, італійської та португальської, з живим текстом"]),
];

#[rustfmt::skip]
pub(super) const FRENCH: &[(&str, &str)] = &[
    ("TinyASR", "TinyASR"),
    ("Offer TinyASR, a small offline model for English, Spanish, Italian, and Portuguese, with live words while you speak", "Proposez TinyASR, un petit modèle hors ligne pour l'anglais, l'espagnol, l'italien et le portugais, avec des mots en direct pendant que vous parlez"),
    ("A tiny offline model for English, Spanish, Italian, and Portuguese, with live words", "Un petit modèle hors ligne pour l'anglais, l'espagnol, l'italien et le portugais, avec des mots en direct"),
];

#[rustfmt::skip]
pub(super) const PORTUGUESE: &[(&str, &str)] = &[
    ("TinyASR", "TinyASR"),
    ("Offer TinyASR, a small offline model for English, Spanish, Italian, and Portuguese, with live words while you speak", "Oferece o TinyASR, um modelo offline pequeno para inglês, espanhol, italiano e português, com texto ao vivo enquanto você fala"),
    ("A tiny offline model for English, Spanish, Italian, and Portuguese, with live words", "Um modelo offline pequeno para inglês, espanhol, italiano e português, com texto ao vivo"),
];

#[rustfmt::skip]
pub(super) const RUSSIAN: &[(&str, &str)] = &[
    ("TinyASR", "TinyASR"),
    ("Offer TinyASR, a small offline model for English, Spanish, Italian, and Portuguese, with live words while you speak", "Предлагайте TinyASR, небольшую офлайн-модель для английского, испанского, итальянского и португальского, с живыми словами во время речи"),
    ("A tiny offline model for English, Spanish, Italian, and Portuguese, with live words", "Небольшая офлайн-модель для английского, испанского, итальянского и португальского, с живым текстом"),
];

#[rustfmt::skip]
pub(super) const HUNGARIAN: &[(&str, &str)] = &[
    ("TinyASR", "TinyASR"),
    ("Offer TinyASR, a small offline model for English, Spanish, Italian, and Portuguese, with live words while you speak", "Kínálja fel a TinyASR-t, egy kis offline modellt angol, spanyol, olasz és portugál nyelvhez, beszéd közbeni élő szavakkal"),
    ("A tiny offline model for English, Spanish, Italian, and Portuguese, with live words", "Kis offline modell angol, spanyol, olasz és portugál nyelvhez, élő szavakkal"),
];

#[rustfmt::skip]
pub(super) const TURKISH: &[(&str, &str)] = &[
    ("TinyASR", "TinyASR"),
    ("Offer TinyASR, a small offline model for English, Spanish, Italian, and Portuguese, with live words while you speak", "İngilizce, İspanyolca, İtalyanca ve Portekizce için konuşurken canlı sözcükler gösteren küçük çevrimdışı model TinyASR'ı sunun"),
    ("A tiny offline model for English, Spanish, Italian, and Portuguese, with live words", "İngilizce, İspanyolca, İtalyanca ve Portekizce için canlı sözcükler gösteren küçük çevrimdışı model"),
];
