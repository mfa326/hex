include(ExternalProject)
find_package(Git REQUIRED)
find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(tinyasr_source "${CMAKE_CURRENT_BINARY_DIR}/tinyasr-src")
set(tinyasr_target "${CMAKE_CURRENT_BINARY_DIR}/tinyasr-target")
set(tinyasr_lib "${tinyasr_target}/aarch64-linux-android/release/libtinyasr.a")

# Fetch only the pinned sources. The Gradle asset task fetches the two model files separately.
ExternalProject_Add(tinyasr
    SOURCE_DIR "${tinyasr_source}"
    DOWNLOAD_COMMAND
        "${GIT_EXECUTABLE}" init --quiet <SOURCE_DIR>
        COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> config remote.origin.url https://github.com/dkaraush/tinyasr
        COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> config remote.origin.promisor true
        COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> config remote.origin.partialclonefilter blob:none
        COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> fetch --depth=1 --filter=blob:none origin "${HEX_TINY_ASR_REVISION}"
        COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> sparse-checkout set --no-cone /Cargo.toml /src/ /include/
        COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> checkout --detach "${HEX_TINY_ASR_REVISION}"
    # The checkout sits inside Hex's workspace; give its manifest its own empty
    # [workspace] table so Cargo builds this crate alone.
    PATCH_COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=<SOURCE_DIR> -P "${CMAKE_CURRENT_LIST_DIR}/tinyasr-standalone.cmake"
    CONFIGURE_COMMAND ""
    # Rust's Android std runtime imports prctl. tinyasr also supports a single-threaded build without std.
    BUILD_COMMAND "${CARGO_EXECUTABLE}" build --offline --release --no-default-features --features c-api --target aarch64-linux-android
        --target-dir "${tinyasr_target}" --manifest-path <SOURCE_DIR>/Cargo.toml
    BUILD_BYPRODUCTS "${tinyasr_lib}"
    INSTALL_COMMAND "")

add_library(hextinyasr SHARED hextinyasr.cpp)
add_dependencies(hextinyasr tinyasr)
target_compile_features(hextinyasr PRIVATE cxx_std_17)
set_target_properties(hextinyasr PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_options(hextinyasr PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)
target_include_directories(hextinyasr PRIVATE "${tinyasr_source}/include")
target_link_libraries(hextinyasr PRIVATE "${tinyasr_lib}" android log dl m)
add_custom_command(TARGET hextinyasr POST_BUILD VERBATIM
    COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DLIB=$<TARGET_FILE:hextinyasr> -P ${CMAKE_CURRENT_LIST_DIR}/check-imports.cmake)
