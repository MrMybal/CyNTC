# Third-party components

CyNTC is licensed under [MIT](LICENSE). The following components retain their own copyrights and conditions. Source and binary redistributions must retain the notices applicable to the components they include. The full copied notices live in `licenses/`, with documentation notices in `Documentation/DocData/assets/notices/`.

| Component | Selected version | License and scope |
| --- | --- | --- |
| nlohmann/json | 3.11.3 | [MIT](licenses/nlohmann-json.txt); encoder configuration and reports |
| stb | Commit `6b5799b` | [MIT or public domain](licenses/stb.txt); image I/O |
| TinyEXR | 1.0.9 | [BSD-3-Clause, including its embedded OpenEXR notice](licenses/tinyexr-openexr.txt); EXR I/O |
| Vulkan-Headers | 1.4.350 (through CyNNL 0.4) | [Repository license inventory](licenses/vulkan-headers.txt); Apache-2.0/MIT per file; GPU headers |
| volk | 1.4.350 (through CyNNL 0.4) | [MIT](licenses/volk.txt); optional Vulkan function loader |
| Slang | 2026.23 by default | [Apache-2.0 with LLVM exception](licenses/slang.txt); build-time shader compiler |
| doctest | 2.4.11 | [MIT](licenses/doctest.txt); tests only |
| CyDoc library | 0.2.0 | [MIT](Documentation/DocData/assets/notices/cydoc.txt); generated manual and its generator |
| marked | 17.0.6 | [MIT](Documentation/DocData/assets/notices/marked.txt); Markdown compilation |
| PrismJS | 1.30.0 | [MIT](Documentation/DocData/assets/notices/prismjs.txt); build-time code highlighting |
| esbuild | 0.25.12 | [MIT](Documentation/DocData/assets/notices/esbuild.txt); documentation bundling |

The Slang package has additional [component notices](licenses/slang-components/), retained alongside its primary license. Keep its original package notices when redistributing the compiler. Vulkan headers keep their per-file SPDX identifiers; the referenced upstream inventory describes their license choices.

CyNTC's image I/O defines `TINYEXR_USE_MINIZ=0` and `TINYEXR_USE_STB_ZLIB=1`; TinyEXR's bundled miniz and optional ZFP are not compiled by this integration. nlohmann/json, stb, TinyEXR and doctest are vendored, unmodified, in `third_party/` with their license files (origins and versions in `third_party/README.md`); Vulkan-Headers and volk come from CyNNL, and Slang is the toolchain's `slangc` (or downloaded by CyNNL when `CYNTC_FETCH_SLANG=ON`).

The documentation generator is separate from application compilation. Its exact dependency versions and archive integrity are recorded in `.CyDocBuild/package-lock.json`. The offline reader does not run npm, marked or esbuild. No optional CyDoc media module is enabled, so Three.js is not part of this manual.
