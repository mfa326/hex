package ly.anoma.hex.keyboard

import android.content.Context
import android.graphics.drawable.GradientDrawable
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextUtils
import android.text.style.ForegroundColorSpan
import android.view.Gravity
import android.widget.ScrollView
import android.widget.TextView
import ly.anoma.hex.R
import ly.anoma.hex.speech.DictationPreview
import ly.anoma.hex.useInter
import kotlin.math.roundToInt

/** Reserves a row above the recording controls and follows the last two lines. */
internal class DictationPreviewView(context: Context) : ScrollView(context) {
    private val verticalInset = (8 * resources.displayMetrics.density).roundToInt()
    private val caption = DictationPreviewCaption(context)
    val previewHeight get() = 2 * caption.lineHeight + 2 * verticalInset

    init {
        isFillViewport = true
        overScrollMode = OVER_SCROLL_NEVER
        setPadding(0, verticalInset, 0, verticalInset)
        background = GradientDrawable().apply {
            setColor(context.getColor(R.color.sheet))
            cornerRadius = KeyboardMetrics.PILL * resources.displayMetrics.density / 2
        }
        addView(caption, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT))
        visibility = GONE
    }

    override fun onLayout(changed: Boolean, left: Int, top: Int, right: Int, bottom: Int) {
        super.onLayout(changed, left, top, right, bottom)
        scrollTo(0, (caption.height - height + paddingTop + paddingBottom).coerceAtLeast(0))
    }

    fun reserve(recording: Boolean) {
        if (!recording) {
            caption.text = null
            visibility = GONE
        } else if (visibility == GONE) {
            visibility = INVISIBLE
        }
    }

    fun show(preview: DictationPreview?) {
        if (visibility == GONE) return
        if (preview == null || preview.empty) {
            caption.text = null
            visibility = INVISIBLE
            return
        }
        caption.show(preview)
        requestLayout()
        visibility = VISIBLE
    }
}

internal class DictationPreviewCaption(context: Context, private val oneLine: Boolean = false) : TextView(context) {
    private val quiet = context.getColor(R.color.quiet)

    init {
        useInter(500)
        setTextColor(context.getColor(R.color.ink))
        textSize = 14f
        includeFontPadding = false
        gravity = Gravity.CENTER_VERTICAL
        val inset = (12 * resources.displayMetrics.density).roundToInt()
        setPadding(inset, 0, inset, 0)
        if (oneLine) {
            isSingleLine = true
            ellipsize = TextUtils.TruncateAt.START
            visibility = GONE
        }
    }

    fun show(preview: DictationPreview?) {
        if (preview == null || preview.empty) {
            text = null
            if (oneLine) visibility = GONE
            return
        }
        val caption = SpannableStringBuilder(preview.stable).append(preview.tentative)
        if (preview.tentative.isNotEmpty()) {
            caption.setSpan(ForegroundColorSpan(quiet), preview.stable.length, caption.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        text = caption
        if (oneLine) visibility = VISIBLE
    }
}
