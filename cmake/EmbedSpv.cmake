# Pure CMake script (zero Python) to convert a .spv binary file into a C++20 constexpr uint32_t[] header.
# Usage: cmake -DINPUT_SPV=<path> -DOUTPUT_HPP=<path> -DSYMBOL_NAME=<name> -P EmbedSpv.cmake

if(NOT EXISTS "${INPUT_SPV}")
    message(FATAL_ERROR "EmbedSpv: Input SPIR-V file does not exist: ${INPUT_SPV}")
endif()

file(READ "${INPUT_SPV}" SPV_HEX HEX)
string(LENGTH "${SPV_HEX}" HEX_LEN)
math(EXPR WORD_COUNT "${HEX_LEN} / 8")

if(WORD_COUNT EQUAL 0)
    message(FATAL_ERROR "EmbedSpv: SPIR-V file is empty: ${INPUT_SPV}")
endif()

# Convert little-endian hex byte stream into 0xWWZZYYXX uint32 words using regex replacement
string(REGEX REPLACE "([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])" "0x\\4\\3\\2\\1u, " WORDS_STR "${SPV_HEX}")
# Wrap every 8 words onto a new line for readability
string(REGEX REPLACE "((0x[0-9a-f]+u, ){8})" "    \\1\n" WORDS_FORMATTED "${WORDS_STR}")

set(HEADER_TEXT "// Auto-generated from ${INPUT_SPV} -- DO NOT EDIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

namespace cyntc::shaders {

inline constexpr uint32_t k${SYMBOL_NAME}Spv[${WORD_COUNT}] = {
${WORDS_FORMATTED}
};

inline constexpr std::span<const uint32_t> get${SYMBOL_NAME}Spv() noexcept {
    return {k${SYMBOL_NAME}Spv, ${WORD_COUNT}};
}

} // namespace cyntc::shaders
")

file(WRITE "${OUTPUT_HPP}" "${HEADER_TEXT}")
