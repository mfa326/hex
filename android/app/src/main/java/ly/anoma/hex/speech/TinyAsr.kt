package ly.anoma.hex.speech

import android.content.res.AssetManager
import org.json.JSONArray

internal object TinyAsr {
    init { System.loadLibrary("hextinyasr") }

    external fun load(assets: AssetManager): Long
    external fun free(handle: Long)
    private external fun openFile(handle: Long, pcm: ShortArray, count: Int): Long
    private external fun next(file: Long): ByteArray?
    private external fun closeFile(file: Long)

    fun decode(handle: Long, pcm: ShortArray, count: Int, cancelled: () -> Boolean): String? {
        if (cancelled()) return null
        val file = openFile(handle, pcm, count)
        if (file == 0L) return null
        try {
            val text = StringBuilder()
            while (!cancelled()) {
                val words = next(file) ?: return if (cancelled()) null else text.toString()
                val piece = JSONArray(words.decodeToString())
                for (i in 0 until piece.length()) {
                    val word = piece.getJSONObject(i)
                    if (text.isNotEmpty() && !word.optBoolean("join")) text.append(' ')
                    text.append(word.getString("text"))
                }
            }
            return null
        } finally {
            closeFile(file)
        }
    }
}
