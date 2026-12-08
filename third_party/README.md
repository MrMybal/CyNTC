# Third-party code

Copied unmodified from the upstream releases below, each with its license file. CMake adds these
directories as `SYSTEM` include directories (`cmake/Dependencies.cmake`); the library sources that include
them wrap the inclusion in `#pragma clang diagnostic push/ignored/pop` (and `#pragma warning` under
MSVC alone), so CyNTC's own warning flags do not apply to them. Configuring downloads nothing. Each
directory can be replaced with `CYNTC_<NAME>_DIR`; a target defined before CyNTC
(`nlohmann_json::nlohmann_json`, `doctest::doctest`) is used as it is.

| Directory | Upstream | Version | License | Used by |
| --- | --- | --- | --- | --- |
| `nlohmann_json/` | [nlohmann/json](https://github.com/nlohmann/json) (`single_include/nlohmann/json.hpp`) | 3.11.3 | MIT (`LICENSE.MIT`) | `cyntc_encode`: configuration and reports |
| `stb/` | [nothings/stb](https://github.com/nothings/stb) (`stb_image.h` v2.34, `stb_image_write.h` v1.19) | commit `6b5799b` | MIT or public domain (`LICENSE`) | `cyntc_encode`: image I/O (`src/encode/common/image_codecs.cpp`) |
| `tinyexr/` | [syoyo/tinyexr](https://github.com/syoyo/tinyexr) (`tinyexr.h`) | 1.0.9 | BSD-3-Clause, with the OpenEXR notice (`LICENSE.txt`) | `cyntc_encode`: EXR input; `TINYEXR_USE_MINIZ=0`, `TINYEXR_USE_STB_ZLIB=1` |
| `doctest/` | [doctest/doctest](https://github.com/doctest/doctest) (`doctest/doctest.h`) | 2.4.11 | MIT (`LICENSE.txt`) | tests only |

Vulkan-Headers and volk come from CyNNL (`CyNNL/third_party`); the engine's copies replace them.
