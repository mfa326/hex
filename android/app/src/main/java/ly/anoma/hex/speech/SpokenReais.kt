package ly.anoma.hex.speech

import java.util.Locale

/** Formats amounts explicitly denominated in Brazilian reais. */
internal object SpokenReais {
    private val numbers = mapOf(
        "zero" to 0, "um" to 1, "uma" to 1, "dois" to 2, "duas" to 2, "três" to 3, "tres" to 3,
        "quatro" to 4, "cinco" to 5, "seis" to 6, "sete" to 7, "oito" to 8, "nove" to 9,
        "dez" to 10, "onze" to 11, "doze" to 12, "treze" to 13, "catorze" to 14, "quatorze" to 14,
        "quinze" to 15, "dezesseis" to 16, "dezessete" to 17, "dezoito" to 18, "dezenove" to 19,
        "vinte" to 20, "trinta" to 30, "quarenta" to 40, "cinquenta" to 50, "sessenta" to 60,
        "setenta" to 70, "oitenta" to 80, "noventa" to 90, "cem" to 100, "cento" to 100,
        "duzentos" to 200, "trezentos" to 300, "quatrocentos" to 400, "quinhentos" to 500,
        "seiscentos" to 600, "setecentos" to 700, "oitocentos" to 800, "novecentos" to 900,
    )
    private val scales = mapOf(
        "mil" to 1_000L, "milhão" to 1_000_000L, "milhao" to 1_000_000L,
        "milhões" to 1_000_000L, "milhoes" to 1_000_000L, "bilhão" to 1_000_000_000L,
        "bilhao" to 1_000_000_000L, "bilhões" to 1_000_000_000L, "bilhoes" to 1_000_000_000L,
    )
    private const val space = "[\\p{Zs}\\t]"
    private const val wordChar = "[\\p{L}\\p{M}\\p{N}_]"
    private val amount = run {
        val words = (numbers.keys + scales.keys).joinToString("|")
        // Four groups of up to five words, three scale words and three connectors.
        val quantity = """(?:[0-9]+(?:[.,][0-9]+)*|(?:$words)(?:$space+(?:$words|e)){0,25}?)"""
        val reais = """(?<!$wordChar)($quantity)(?:$space+v[íi]rgula$space+($quantity))?$space+re(?:al|ais)(?!$wordChar)"""
        val cents = """(?:,?$space+e$space+($quantity)$space+centavos?(?!$wordChar))?"""
        Regex(reais + cents, RegexOption.IGNORE_CASE)
    }
    private val written = Regex("""^([0-9]+|[0-9]{1,3}(?:\.[0-9]{3})+)(?:,([0-9]{1,2}))?$""")
    private val spaces = Regex("$space+")

    fun apply(text: String): String = amount.replace(text) { match ->
        val start = match.range.first
        val before = (start - 1 downTo 0).firstOrNull { !text[it].isWhitespace() }
        if (before?.let { text[it] == '$' } == true || text.getOrNull(start - 1)?.let { it in ".,-–−" } == true) {
            match.value
        } else {
            format(match.groupValues[1], match.groups[2]?.value, match.groups[3]?.value) ?: match.value
        }
    }

    private fun format(reais: String, fraction: String?, centavos: String?): String? {
        val digits = written.matchEntire(reais)
        val whole = if (digits == null) cardinal(reais)?.toULong() else digits.groupValues[1].replace(".", "").toULongOrNull()
        if (whole == null) return null
        val writtenDecimal = digits?.groups?.get(2)?.value
        val decimal = if (fraction == null) writtenDecimal?.padEnd(2, '0')
            else if (writtenDecimal == null) decimalDigits(fraction) ?: return null else return null
        val cents = when {
            decimal != null && centavos != null -> return null
            decimal != null -> decimal
            centavos != null -> cardinal(centavos)?.takeIf { it in 0..99 }?.toString()?.padStart(2, '0') ?: return null
            else -> "00"
        }
        val grouped = whole.toString().reversed().chunked(3).joinToString(".").reversed()
        return "R\$ $grouped,$cents"
    }

    private fun decimalDigits(text: String): String? {
        if (text.all { it in '0'..'9' }) return text.takeIf { it.length <= 2 }?.padEnd(2, '0')
        val words = text.lowercase(Locale.ROOT).split(spaces)
        if (words.size == 2 && words[0] == "zero") {
            return numbers[words[1]]?.takeIf { it < 10 }?.let { "0$it" }
        }
        val count = cardinal(text)?.takeIf { it in 0..99 } ?: return null
        return (if (count < 10) count * 10 else count).toString().padStart(2, '0')
    }

    private fun cardinal(text: String): Long? {
        text.toLongOrNull()?.let { return it }
        val words = text.lowercase(Locale.ROOT).split(spaces)
        var start = 0
        var total = 0L
        var lastScale = Long.MAX_VALUE
        for ((index, word) in words.withIndex()) {
            val scale = scales[word] ?: continue
            if (scale >= lastScale) return null
            val count = if (start == index && scale == 1_000L) 1
                else underThousand(words.subList(start, index))?.takeIf { it > 0 } ?: return null
            total += count * scale
            lastScale = scale
            start = index + if (words.getOrNull(index + 1) == "e") 2 else 1
        }
        if (start == words.size && words.last() != "e") return total
        return total + (underThousand(words.subList(start, words.size)) ?: return null)
    }

    private fun underThousand(words: List<String>): Int? {
        val first = words.firstOrNull() ?: return null
        val head = numbers[first] ?: return null
        if (head < 100) return underHundred(words)
        if (words.size == 1 && first != "cento") return head
        if (words.getOrNull(1) != "e" || first == "cem") return null
        return head + (underHundred(words.drop(2))?.takeIf { it > 0 } ?: return null)
    }

    private fun underHundred(words: List<String>): Int? {
        val head = numbers[words.firstOrNull()]?.takeIf { it < 100 } ?: return null
        if (words.size == 1) return head
        if (head < 20 || words.size != 3 || words[1] != "e") return null
        return head + (numbers[words[2]]?.takeIf { it in 1..9 } ?: return null)
    }
}
