//! Formats amounts explicitly denominated in Brazilian reais.

use std::sync::LazyLock;

use regex::Regex;

const NUMBER_WORDS: &[(&str, u64)] = &[
    ("zero", 0),
    ("um", 1),
    ("uma", 1),
    ("dois", 2),
    ("duas", 2),
    ("três", 3),
    ("tres", 3),
    ("quatro", 4),
    ("cinco", 5),
    ("seis", 6),
    ("sete", 7),
    ("oito", 8),
    ("nove", 9),
    ("dez", 10),
    ("onze", 11),
    ("doze", 12),
    ("treze", 13),
    ("catorze", 14),
    ("quatorze", 14),
    ("quinze", 15),
    ("dezesseis", 16),
    ("dezessete", 17),
    ("dezoito", 18),
    ("dezenove", 19),
    ("vinte", 20),
    ("trinta", 30),
    ("quarenta", 40),
    ("cinquenta", 50),
    ("sessenta", 60),
    ("setenta", 70),
    ("oitenta", 80),
    ("noventa", 90),
    ("cem", 100),
    ("cento", 100),
    ("duzentos", 200),
    ("trezentos", 300),
    ("quatrocentos", 400),
    ("quinhentos", 500),
    ("seiscentos", 600),
    ("setecentos", 700),
    ("oitocentos", 800),
    ("novecentos", 900),
];
const SCALES: &[(&str, u64)] = &[
    ("mil", 1_000),
    ("milhão", 1_000_000),
    ("milhao", 1_000_000),
    ("milhões", 1_000_000),
    ("milhoes", 1_000_000),
    ("bilhão", 1_000_000_000),
    ("bilhao", 1_000_000_000),
    ("bilhões", 1_000_000_000),
    ("bilhoes", 1_000_000_000),
];

static AMOUNT: LazyLock<Regex> = LazyLock::new(|| {
    let words = NUMBER_WORDS
        .iter()
        .chain(SCALES)
        .map(|(word, _)| *word)
        .collect::<Vec<_>>()
        .join("|");
    let space = r"[\p{Zs}\t]";
    // Four groups of up to five words, three scale words and three connectors.
    let quantity =
        format!(r"(?:[0-9]+(?:[.,][0-9]+)*|(?:{words})(?:{space}+(?:{words}|e)){{0,25}}?)");
    Regex::new(&format!(r"(?i)\b({quantity})(?:{space}+v[íi]rgula{space}+({quantity}))?{space}+re(?:al|ais)\b(?:,?{space}+e{space}+({quantity}){space}+centavos?\b)?"))
        .expect("valid reais pattern")
});

static WRITTEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^([0-9]+|[0-9]{1,3}(?:\.[0-9]{3})+)(?:,([0-9]{1,2}))?$")
        .expect("valid number pattern")
});

pub(super) fn is_portuguese(language: &str) -> bool {
    language
        .trim()
        .split(['-', '_'])
        .next()
        .is_some_and(|code| code.eq_ignore_ascii_case("pt"))
}

pub(super) fn apply(text: &str) -> String {
    AMOUNT
        .replace_all(text, |caps: &regex::Captures<'_>| {
            let matched = caps.get(0).expect("whole amount match");
            let before = &text[..matched.start()];
            if before.trim_end().ends_with('$') || before.ends_with(['.', ',', '-', '–', '−']) {
                return matched.as_str().to_owned();
            }
            format(
                &caps[1],
                caps.get(2).map(|m| m.as_str()),
                caps.get(3).map(|m| m.as_str()),
            )
            .unwrap_or_else(|| matched.as_str().to_owned())
        })
        .into_owned()
}

fn format(reais: &str, fraction: Option<&str>, centavos: Option<&str>) -> Option<String> {
    let (reais, decimal) = if let Some(written) = WRITTEN.captures(reais) {
        let decimal = written.get(2).map(|part| {
            let digits = part.as_str();
            if digits.len() == 1 {
                format!("{digits}0")
            } else {
                digits.to_owned()
            }
        });
        (written[1].replace('.', "").parse().ok()?, decimal)
    } else {
        (cardinal(reais)?, None)
    };
    let decimal = match (decimal, fraction) {
        (Some(_), Some(_)) => return None,
        (None, Some(fraction)) => Some(decimal_digits(fraction)?),
        (decimal, None) => decimal,
    };
    let cents = match (decimal, centavos) {
        (Some(_), Some(_)) => return None,
        (Some(decimal), None) => decimal,
        (None, Some(words)) => format!("{:02}", cardinal(words).filter(|&value| value < 100)?),
        (None, None) => "00".to_owned(),
    };
    let digits = reais.to_string();
    let mut result = String::from("R$ ");
    for (index, digit) in digits.bytes().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            result.push('.');
        }
        result.push(char::from(digit));
    }
    Some(format!("{result},{cents}"))
}

fn decimal_digits(text: &str) -> Option<String> {
    if text.bytes().all(|byte| byte.is_ascii_digit()) {
        return match text.len() {
            1 => Some(format!("{text}0")),
            2 => Some(text.to_owned()),
            _ => None,
        };
    }
    let lower = text.to_lowercase();
    let mut words = lower.split_whitespace();
    if let (Some("zero"), Some(digit), None) = (words.next(), words.next(), words.next()) {
        return Some(format!(
            "0{}",
            value(NUMBER_WORDS, digit).filter(|&value| value < 10)?
        ));
    }
    let count = cardinal(text).filter(|&value| value < 100)?;
    let decimal = if count < 10 { count * 10 } else { count };
    Some(format!("{decimal:02}"))
}

fn cardinal(text: &str) -> Option<u64> {
    if let Ok(value) = text.parse() {
        return Some(value);
    }
    let lower = text.to_lowercase();
    let words: Vec<_> = lower.split_whitespace().collect();
    let mut start = 0;
    let mut total = 0;
    let mut last_scale = u64::MAX;
    for (index, word) in words.iter().enumerate() {
        let Some(scale) = value(SCALES, word) else {
            continue;
        };
        if scale >= last_scale {
            return None;
        }
        let group = &words[start..index];
        let count = if group.is_empty() && scale == 1_000 {
            1
        } else {
            under_thousand(group).filter(|&value| value > 0)?
        };
        total += count * scale;
        last_scale = scale;
        start = index + 1 + usize::from(words.get(index + 1) == Some(&"e"));
    }
    if start == words.len() && words.last() != Some(&"e") {
        return Some(total);
    }
    Some(total + under_thousand(&words[start..])?)
}

fn value(table: &[(&str, u64)], word: &str) -> Option<u64> {
    table
        .iter()
        .find_map(|&(name, value)| (name == word).then_some(value))
}

fn under_thousand(words: &[&str]) -> Option<u64> {
    let [first, rest @ ..] = words else {
        return None;
    };
    let head = value(NUMBER_WORDS, first)?;
    if head < 100 {
        return under_hundred(words);
    }
    match rest {
        [] if *first != "cento" => Some(head),
        ["e", tail @ ..] if *first != "cem" => {
            Some(head + under_hundred(tail).filter(|&value| value > 0)?)
        }
        _ => None,
    }
}

fn under_hundred(words: &[&str]) -> Option<u64> {
    let [first, rest @ ..] = words else {
        return None;
    };
    let head = value(NUMBER_WORDS, first).filter(|&value| value < 100)?;
    match rest {
        [] => Some(head),
        ["e", unit] if (20..100).contains(&head) => {
            Some(head + value(NUMBER_WORDS, unit).filter(|&value| (1..10).contains(&value))?)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::apply;

    #[test]
    fn spoken_reais_formats_amounts_without_rewriting_other_words() {
        for (text, expected) in [
            ("Custa quinze reais e quarenta centavos.", "Custa R$ 15,40."),
            ("UM REAL e um centavo", "R$ 1,01"),
            ("mil duzentos e trinta e quatro reais", "R$ 1.234,00"),
            ("dois milhões e três mil reais", "R$ 2.003.000,00"),
            (
                "Pago 1.234,5 reais ou 15 reais e 4 centavos",
                "Pago R$ 1.234,50 ou R$ 15,04",
            ),
            ("Dois reais e cinco reais.", "R$ 2,00 e R$ 5,00."),
            ("dois vírgula cinco reais", "R$ 2,50"),
            ("dois vírgula zero cinco reais", "R$ 2,05"),
            (
                "Uma história real e problemas reais",
                "Uma história real e problemas reais",
            ),
            ("R$ 15,40 e $15 reais", "R$ 15,40 e $15 reais"),
            (
                "quinze reais e cento e vinte centavos",
                "quinze reais e cento e vinte centavos",
            ),
            ("quinze e dezoito reais", "quinze e dezoito reais"),
            ("15,40 reais e 20 centavos", "15,40 reais e 20 centavos"),
        ] {
            assert_eq!(apply(text), expected, "{text}");
        }
    }
}
