package ly.anoma.hex.speech

import android.content.res.AssetManager
import org.json.JSONArray

internal data class DictationPreview(val stable: String = "", val tentative: String = "") {
    val empty get() = stable.isEmpty() && tentative.isEmpty()
}

internal object TinyAsr {
    init { System.loadLibrary("hextinyasr") }

    external fun load(assets: AssetManager): Long
    external fun free(handle: Long)
    private external fun openFile(handle: Long, pcm: ShortArray, count: Int): Long
    private external fun next(file: Long): ByteArray?
    private external fun closeFile(file: Long)
    external fun openSession(handle: Long): Long
    private external fun feedSession(session: Long, pcm: ShortArray): ByteArray?
    private external fun closeSession(session: Long)

    class Preview(private val session: Long) {
        private val committed = StringBuilder()
        private var current = DictationPreview()

        fun feed(pcm: ShortArray): DictationPreview {
            val bytes = checkNotNull(feedSession(session, pcm))
            val events = JSONArray(bytes.decodeToString())
            if (events.length() == 0) return current
            var tentative = current.tentative
            for (i in 0 until events.length()) {
                val event = events.getJSONObject(i)
                when (event.getString("type")) {
                    "commit" -> {
                        appendWords(committed, event.getJSONArray("words"))
                        tentative = ""
                    }
                    "partial" -> {
                        val text = StringBuilder()
                        appendWords(text, event.getJSONArray("open"), committed.isNotEmpty())
                        appendWords(text, event.getJSONArray("tail"), committed.isNotEmpty())
                        tentative = text.toString()
                    }
                }
            }
            current = DictationPreview(committed.toString(), tentative)
            return current
        }

        fun close() = closeSession(session)
    }

    fun decode(handle: Long, pcm: ShortArray, count: Int, cancelled: () -> Boolean): String? {
        if (cancelled()) return null
        val file = openFile(handle, pcm, count)
        if (file == 0L) return null
        try {
            val text = StringBuilder()
            while (!cancelled()) {
                val words = next(file) ?: return if (cancelled()) null else text.toString()
                appendWords(text, JSONArray(words.decodeToString()))
            }
            return null
        } finally {
            closeFile(file)
        }
    }

    private fun appendWords(text: StringBuilder, words: JSONArray, hasPrefix: Boolean = false) {
        for (i in 0 until words.length()) {
            val word = words.getJSONObject(i)
            if ((hasPrefix || text.isNotEmpty()) && !word.optBoolean("join")) text.append(' ')
            text.append(word.getString("text"))
        }
    }
}
