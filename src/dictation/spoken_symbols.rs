//! Labs › Spoken symbols: whole spoken words for punctuation and symbols
//! become the characters, joined to their neighbours as written text joins
//! them: "hashtag release" is "#release", "my underscore variable" is
//! "my_variable", and "done comma thanks" is "done, thanks". Spanish words
//! ("arroba", "guion bajo", "punto y coma", …) work too, in Spanish and
//! "auto" dictations only, so Italian or Portuguese "coma" (a coma) stays
//! a word; "arroba" works in every language. Matching ignores case and
//! Spanish accents and needs word boundaries, so "commas" or "hashtags"
//! stay as they are. The commas, periods, and spaces a model puts around a
//! spoken symbol go with it.

use super::spoken_formatting::{fold, fold_portuguese};

/// Which neighbour a symbol attaches to.
#[derive(Clone, Copy, Eq, PartialEq)]
enum Join {
    /// The next word: "#release".
    Next,
    /// Both words: "my_variable".
    Both,
    /// The previous word, with one space after: "done, thanks".
    Previous,
}

/// The symbols every dictation reads.
const SYMBOLS: &[(&[&str], char, Join)] = &[
    (&["hashtag"], '#', Join::Next),
    (&["hash", "sign"], '#', Join::Next),
    (&["at", "sign"], '@', Join::Next),
    (&["underscore"], '_', Join::Both),
    (&["hyphen"], '-', Join::Both),
    (&["slash"], '/', Join::Both),
    (&["comma"], ',', Join::Previous),
    (&["semicolon"], ';', Join::Previous),
    (&["colon"], ':', Join::Previous),
    (&["arroba"], '@', Join::Next),
];

/// The Spanish words that are ordinary words in other languages ("coma" is
/// a coma in Italian and Portuguese), read only in Spanish and "auto"
/// dictations.
const SPANISH: &[(&[&str], char, Join)] = &[
    (&["guion", "bajo"], '_', Join::Both),
    (&["guion"], '-', Join::Both),
    (&["punto", "y", "coma"], ';', Join::Previous),
    (&["coma"], ',', Join::Previous),
    (&["dos", "puntos"], ':', Join::Previous),
];

const PORTUGUESE: &[(&[&str], char, Join)] = &[
    (&["ponto", "e", "virgula"], ';', Join::Previous),
    (&["ponto", "de", "interrogacao"], '?', Join::Previous),
    (&["ponto", "de", "exclamacao"], '!', Join::Previous),
    (&["ponto", "final"], '.', Join::Previous),
    (&["virgula"], ',', Join::Previous),
    (&["dois", "pontos"], ':', Join::Previous),
    (&["reticencias"], '…', Join::Previous),
    (&["hifen"], '-', Join::Both),
    (&["barra", "inclinada"], '/', Join::Both),
    (&["barra"], '/', Join::Both),
    (&["traco", "baixo"], '_', Join::Both),
];

/// Whether a dictation in `language` reads the Spanish words: Spanish
/// ("es", "es-MX"), or "auto" and no language, which say nothing about it.
fn reads_spanish(language: &str) -> bool {
    let language = language.trim();
    let primary = language.split(['-', '_']).next().unwrap_or_default();
    language.is_empty() || language == "auto" || primary.eq_ignore_ascii_case("es")
}

/// `transcript`, dictated in `language`, with its spoken symbols applied.
pub fn apply(transcript: &str, language: &str) -> String {
    let spanish = reads_spanish(language);
    let portuguese = super::spoken_reais::is_portuguese(language);
    let amounts;
    let transcript = if portuguese {
        amounts = super::spoken_reais::apply(transcript);
        amounts.as_str()
    } else {
        transcript
    };
    let chars: Vec<char> = transcript.chars().collect();
    let mut out = String::with_capacity(transcript.len());
    // Where the last symbol written ends, so trimming never removes it.
    let mut floor = 0;
    let mut index = 0;
    let mut capitalize_next = false;
    while index < chars.len() {
        let word_start = index == 0 || !chars[index - 1].is_alphanumeric();
        if word_start {
            if portuguese
                && let Some((symbol, join, end)) =
                    symbol_at(PORTUGUESE, &chars, index, fold_portuguese)
            {
                if portuguese_command(&chars[..index], &chars[end..], symbol, join) {
                    trim_end_with(&mut out, floor, model_punctuation);
                    let end = chars[end..]
                        .iter()
                        .take_while(|&&c| is_space(c) || model_punctuation(c))
                        .count()
                        + end;
                    index = emit(&mut out, &mut floor, symbol, join, &chars, end);
                    capitalize_next |= matches!(symbol, '.' | '?' | '!');
                } else {
                    out.extend(&chars[index..end]);
                    index = end;
                    capitalize_next = false;
                }
                continue;
            }
            if let Some((symbol, join, end)) =
                symbol_at(SYMBOLS, &chars, index, fold).or_else(|| {
                    if spanish {
                        symbol_at(SPANISH, &chars, index, fold)
                    } else {
                        None
                    }
                })
            {
                index = emit(&mut out, &mut floor, symbol, join, &chars, end);
                continue;
            }
        }
        let c = chars[index];
        if capitalize_next && c.is_alphanumeric() {
            out.extend(c.to_uppercase());
            capitalize_next = false;
        } else {
            out.push(c);
        }
        index += 1;
    }
    out
}

/// The symbol whose words start at `start`, and where they end.
fn symbol_at(
    table: &[(&[&str], char, Join)],
    chars: &[char],
    start: usize,
    normalize: fn(char) -> char,
) -> Option<(char, Join, usize)> {
    table.iter().find_map(|(words, symbol, join)| {
        let mut position = start;
        for (number, word) in words.iter().enumerate() {
            if number > 0 {
                let spaces = chars[position..]
                    .iter()
                    .take_while(|c| c.is_whitespace())
                    .count();
                if spaces == 0 {
                    return None;
                }
                position += spaces;
            }
            for expected in word.chars() {
                match chars.get(position) {
                    Some(&c) if normalize(c) == expected => position += 1,
                    _ => return None,
                }
            }
        }
        let word_end = chars
            .get(position)
            .is_none_or(|next| !next.is_alphanumeric());
        word_end.then_some((*symbol, *join, position))
    })
}

fn portuguese_command(before: &[char], after: &[char], symbol: char, join: Join) -> bool {
    let before_end = before
        .iter()
        .rposition(|&c| !is_space(c) && !model_punctuation(c))
        .map_or(0, |index| index + 1);
    let before = &before[..before_end];
    let before_start = before
        .iter()
        .rposition(|c| !c.is_alphanumeric())
        .map_or(0, |index| index + 1);
    let previous: String = before[before_start..]
        .iter()
        .copied()
        .map(fold_portuguese)
        .collect();
    let next: String = after
        .iter()
        .copied()
        .skip_while(|&c| is_space(c))
        .take_while(|c| c.is_alphanumeric())
        .map(fold_portuguese)
        .collect();
    if previous.is_empty()
        || matches!(
            previous.as_str(),
            "o" | "a"
                | "os"
                | "as"
                | "um"
                | "uma"
                | "do"
                | "da"
                | "de"
                | "dos"
                | "das"
                | "ao"
                | "aos"
                | "no"
                | "na"
                | "nos"
                | "nas"
                | "com"
                | "sem"
                | "em"
                | "por"
                | "para"
                | "essa"
                | "esta"
                | "esse"
                | "este"
        )
        || matches!(
            next.as_str(),
            "do" | "da"
                | "de"
                | "dos"
                | "das"
                | "importante"
                | "importantes"
                | "principal"
                | "principais"
        )
    {
        return false;
    }
    if join == Join::Both && next.is_empty() {
        return false;
    }
    let digit = |word: &str| {
        !word.is_empty()
            && (word.bytes().all(|byte| byte.is_ascii_digit())
                || matches!(
                    word,
                    "zero"
                        | "um"
                        | "uma"
                        | "dois"
                        | "duas"
                        | "tres"
                        | "quatro"
                        | "cinco"
                        | "seis"
                        | "sete"
                        | "oito"
                        | "nove"
                ))
    };
    symbol != ',' || !(digit(&previous) && digit(&next))
}

fn is_space(c: char) -> bool {
    c.is_whitespace() && c != '\n'
}

fn model_punctuation(c: char) -> bool {
    matches!(c, ',' | '.' | ';' | ':' | '?' | '!' | '…')
}

/// Removes trailing spaces and model commas, never below `floor`.
fn trim_end(out: &mut String, floor: usize) {
    trim_end_with(out, floor, |c| c == ',');
}

fn trim_end_with(out: &mut String, floor: usize, trim_mark: impl Fn(char) -> bool) {
    while out.len() > floor
        && let Some(last) = out.chars().next_back()
        && (is_space(last) || trim_mark(last))
    {
        out.pop();
    }
}

fn skip(chars: &[char], mut index: usize) -> usize {
    while chars
        .get(index)
        .is_some_and(|&c| is_space(c) || matches!(c, ',' | '.'))
    {
        index += 1;
    }
    index
}

/// Writes `symbol` and returns where the text continues.
fn emit(
    out: &mut String,
    floor: &mut usize,
    symbol: char,
    join: Join,
    chars: &[char],
    end: usize,
) -> usize {
    if join != Join::Next {
        trim_end(out, *floor);
    }
    out.push(symbol);
    *floor = out.len();
    let next = skip(chars, end);
    if join == Join::Previous
        && chars.get(next).is_some_and(|&c| {
            !matches!(
                c,
                '\n' | ',' | '.' | ';' | ':' | '!' | '?' | ')' | ']' | '"'
            )
        })
    {
        out.push(' ');
    }
    next
}

#[cfg(test)]
mod tests {
    use super::apply as apply_in;

    fn apply(text: &str) -> String {
        apply_in(text, "auto")
    }

    #[test]
    fn symbols_join_their_neighbours() {
        assert_eq!(apply("hashtag release"), "#release");
        assert_eq!(apply("my underscore variable"), "my_variable");
        assert_eq!(apply("done comma thanks"), "done, thanks");
        assert_eq!(apply("tag it hash sign release"), "tag it #release");
        assert_eq!(apply("mail me at sign home"), "mail me @home");
        assert_eq!(apply("well hyphen known"), "well-known");
        assert_eq!(apply("and slash or"), "and/or");
        assert_eq!(apply("one semicolon two"), "one; two");
        assert_eq!(apply("the list colon apples"), "the list: apples");
        assert_eq!(apply("Done, Comma, thanks."), "Done, thanks.");
        assert_eq!(apply("the list COLON."), "the list:");
        assert_eq!(apply("a comma comma b"), "a,, b");
    }

    #[test]
    fn spanish_words_become_symbols_with_or_without_accents() {
        assert_eq!(apply("escríbeme a arroba casa"), "escríbeme a @casa");
        assert_eq!(apply("mi guion bajo variable"), "mi_variable");
        assert_eq!(apply("mi Guión Bajo variable"), "mi_variable");
        assert_eq!(apply("bien guión conocido"), "bien-conocido");
        assert_eq!(apply("uno punto y coma dos"), "uno; dos");
        assert_eq!(apply("hola coma gracias"), "hola, gracias");
        assert_eq!(apply("la lista dos puntos manzanas"), "la lista: manzanas");
        assert_eq!(apply("hola comma gracias"), "hola, gracias");
    }

    /// "coma" is a coma in Italian and Portuguese, so only Spanish and "auto"
    /// dictations read the Spanish words; English ones and "arroba" work in
    /// every language.
    #[test]
    fn spanish_words_are_read_only_in_spanish_and_auto_dictations() {
        for language in ["es", "es-MX", "ES", "auto", ""] {
            assert_eq!(apply_in("hola coma gracias", language), "hola, gracias");
        }
        for (said, language) in [
            ("È in coma da ieri", "it"),
            ("Ficou em coma dois dias", "pt-BR"),
            ("il guion del film", "it-IT"),
            ("tre punto y coma", "it"),
            ("ha segnato dos puntos", "it"),
        ] {
            assert_eq!(apply_in(said, language), said, "{language}: {said}");
        }
        assert_eq!(apply_in("scrivi a arroba casa", "it"), "scrivi a @casa");
        assert_eq!(apply_in("my underscore variable", "it"), "my_variable");
        assert_eq!(apply_in("done comma thanks", "de"), "done, thanks");
    }

    #[test]
    fn portuguese_commands_handle_model_punctuation_and_literal_names() {
        for text in [
            "Faltou uma vírgula.",
            "Chegamos ao ponto final da viagem.",
            "Tenho dois pontos importantes.",
            "dois vírgula cinco",
        ] {
            assert_eq!(super::apply(text, "pt"), text);
        }
        assert_eq!(
            super::apply("Chego amanhã. PONTO DE INTERROGACAO? até logo", "pt"),
            "Chego amanhã? Até logo"
        );
        assert_eq!(super::apply("Enfim… reticências…", "pt"), "Enfim…");
    }

    #[test]
    fn other_words_are_left_alone() {
        for text in [
            "comas",
            "guiones largos",
            "un punto y aparte",
            "commas",
            "slashed prices",
            "hashtags everywhere",
            "a hash browns sign",
            "the colonel",
            "Côlon irritável",
            "Plain text, nothing to do.",
            "",
        ] {
            assert_eq!(apply(text), text);
        }
    }
}
