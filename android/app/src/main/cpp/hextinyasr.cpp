#include <android/asset_manager_jni.h>
#include <android/log.h>
#include <jni.h>

#include <cstring>
#include <memory>
#include <vector>

#include "tinyasr.h"

extern "C" JNIEXPORT jlong JNICALL
Java_ly_anoma_hex_speech_TinyAsr_load(JNIEnv *env, jobject, jobject assets) {
    auto *manager = AAssetManager_fromJava(env, assets);
    if (!manager) return 0;
    using Asset = std::unique_ptr<AAsset, decltype(&AAsset_close)>;
    Asset asr(AAssetManager_open(manager, "en-es-it-pt.tzf", AASSET_MODE_BUFFER), AAsset_close);
    Asset vad(AAssetManager_open(manager, "silero_vad.onnx", AASSET_MODE_BUFFER), AAsset_close);
    if (!asr || !vad) return 0;
    const auto *asr_bytes = static_cast<const uint8_t *>(AAsset_getBuffer(asr.get()));
    const auto *vad_bytes = static_cast<const uint8_t *>(AAsset_getBuffer(vad.get()));
    if (!asr_bytes || !vad_bytes) return 0;

    char error[256]{};
    auto *model = tinyasr_load(asr_bytes, AAsset_getLength(asr.get()),
                               vad_bytes, AAsset_getLength(vad.get()), error, sizeof(error));
    if (!model) {
        __android_log_print(ANDROID_LOG_WARN, "HexSpeech", "tinyasr load failed: %s", error);
        return 0;
    }
    // The API otherwise falls back to all languages when a requested code is missing.
    bool has_portuguese = false;
    for (uint32_t i = 0; i < tinyasr_lang_count(model); ++i) {
        if (std::strcmp(tinyasr_lang(model, i), "pt") == 0) has_portuguese = true;
    }
    if (!has_portuguese) {
        tinyasr_free(model);
        return 0;
    }
    return reinterpret_cast<jlong>(model);
}

extern "C" JNIEXPORT void JNICALL
Java_ly_anoma_hex_speech_TinyAsr_free(JNIEnv *, jobject, jlong handle) {
    tinyasr_free(reinterpret_cast<tinyasr_models *>(handle));
}

extern "C" JNIEXPORT jlong JNICALL
Java_ly_anoma_hex_speech_TinyAsr_openFile(JNIEnv *env, jobject, jlong handle, jshortArray pcm, jint count) {
    if (count <= 0 || count > env->GetArrayLength(pcm)) return 0;
    std::vector<float> audio(count);
    auto *samples = env->GetShortArrayElements(pcm, nullptr);
    if (!samples) return 0;
    for (int i = 0; i < count; ++i) audio[i] = samples[i] / 32768.0f;
    env->ReleaseShortArrayElements(pcm, samples, JNI_ABORT);
    return reinterpret_cast<jlong>(tinyasr_file_new(
        reinterpret_cast<tinyasr_models *>(handle), audio.data(), audio.size(), "pt", 4));
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_ly_anoma_hex_speech_TinyAsr_next(JNIEnv *env, jobject, jlong file) {
    const char *json = tinyasr_file_next(reinterpret_cast<tinyasr_file *>(file));
    if (!json) return nullptr;
    const auto size = static_cast<jsize>(std::strlen(json));
    auto bytes = env->NewByteArray(size);
    if (bytes) env->SetByteArrayRegion(bytes, 0, size, reinterpret_cast<const jbyte *>(json));
    return bytes;
}

extern "C" JNIEXPORT void JNICALL
Java_ly_anoma_hex_speech_TinyAsr_closeFile(JNIEnv *, jobject, jlong file) {
    tinyasr_file_free(reinterpret_cast<tinyasr_file *>(file));
}
