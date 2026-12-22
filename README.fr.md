<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyNTC">GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNTC</strong><br>
      <sub>Cy Neural Texture Compression</sub>
    </td>
    <td width="300" align="right" valign="top">
      <sub>Licence de la bibliothèque</sub><br>
      <a href="LICENSE"><strong>MIT</strong></a><br>
      <a href="VERSION.fr.md"><strong>0.3.0</strong></a><br>
      <strong>VERSION SOURCE</strong><br>
      <sub>C++20 · CPU / Vulkan facultatif</sub>
    </td>
  </tr>
</table>

<h1 align="center">CyNTC</h1>

**CyNTC** est une bibliothèque de compression neuronale de textures indépendante du moteur, destinée aux applications C++ et aux moteurs de rendu. Encodez des images ou des regroupements de matériaux PBR dans une ressource `.cntc`, puis reconstruisez leurs canaux avec le décodeur de référence CPU ou le runtime Vulkan.

> **0.3.0 · Version source**
>
> Compilez les sources avec les instructions ci-dessous. Consultez les [notes de version et limites](VERSION.fr.md) et utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNTC/issues) pour vos retours. Le support matériel et la qualité de reconstruction dépendent de l’implémentation sélectionnée et de la charge.

## Fonctionnement

Chaque ressource stocke des grilles de caractéristiques latentes et un petit perceptron multicouche (MLP). Une texture ou plusieurs textures de matériau peuvent partager une représentation de **1 à 16 canaux au total**, avec des mipmaps, un stockage INT8/FP16 et des indications `BCH7` facultatives pour reconstruire le BC7. L’API C++ permet aussi l’entraînement conjoint d’un MLP partagé par plusieurs matériaux.

L’encodage utilise une implémentation CPU C++20 multithread ou le calcul Vulkan 1.3 facultatif, avec différentiation automatique Slang et optimisation Adam. Python, PyTorch et CUDA ne sont pas requis.

Le runtime Vulkan propose trois parcours de reconstruction :

- **Mode A :** évaluation neuronale dans un tampon de sortie avec FP16, DP4a ou `VK_NV_cooperative_vector` facultatif.
- **Mode B :** décodage neuronal et encodage de blocs BCn/ASTC fusionnés pour les tuiles de textures virtuelles, avec accélération facultative par matrices coopératives.
- **Mode C :** reconstruction complète dans des images Vulkan compressées natives, avec les niveaux de mip sélectionnés.

Le runtime emprunte le périphérique Vulkan du moteur. L’hôte gère l’intégration des files, la synchronisation et la durée de vie des ressources. Les opérations coopératives et l’échantillonnage ASTC natif exigent des fonctionnalités matérielles compatibles.

## Bibliothèques et outils

| Cible CMake | Vulkan | Fonction |
| --- | --- | --- |
| `CyNTC::core` | Non | Conteneur et CRC32, décodage CPU de référence, PSNR/SSIM, routines de référence BCn/ASTC |
| `CyNTC::encode` | Facultatif | Encodage CPU/GPU, entraînement MLP partagé, entrées PNG/TGA/HDR/EXR et rapports |
| `CyNTC::runtime` | Oui | Inférence neuronale, reconstruction de tuiles/images et outils de cache de textures virtuelles |
| `cyntc-encode` | Facultatif | Encodeur hors ligne en ligne de commande |
| `cyntc-tests-cpu`, `cyntc-tests-vulkan` | Selon la suite | Suites de validation CPU et Vulkan |
| `cyntc-bench` | Oui | Mesures temporelles GPU des modes A/B/C |

Les mesures enregistrées sur RTX 3090 figurent dans les [résultats de benchmark](benchmarks/RESULTS.md), avec les dimensions des charges, les métriques de qualité et les temps de reconstruction.

---

## Installation

Compilez les sources avec **CMake 3.24+**, **Ninja**, **Git** et un **compilateur C++20**. Sous Windows, utilisez un terminal de développement Visual Studio x64. Le code tiers (nlohmann/json, stb, TinyEXR, doctest) se trouve dans `third_party/` ; la configuration ne télécharge rien, sauf `slangc` si `CYNTC_FETCH_SLANG=ON` le demande.

```sh
git clone https://github.com/MrMybal/CyNTC.git
cd CyNTC
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Encodez votre première image :

```sh
build-cpu/cyntc-encode --input albedo.png --channels 4 --output albedo.cntc --backend cpu --preset fast --report-json report.json --decode-preview preview.png
```

Sous Windows, l’exécutable se nomme `build-cpu/cyntc-encode.exe`. Fournissez votre image et créez les dossiers de sortie. L’option `--help` affiche la liste complète des paramètres.

Le manuel bilingue est inclus dans le dépôt. Ouvrez [Documentation/Documentation.html](Documentation/Documentation.html#/fr/overview) depuis votre copie locale ou l’archive source extraite, avec son répertoire `DocData/` complet à côté. La lecture ne demande ni serveur ni connexion réseau.

## Compilation Vulkan et intégration

<details>
<summary>Compiler l’encodeur GPU, le runtime, les shaders et les benchmarks</summary>

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

`cmake/ImportCyNNL.cmake` demande **CyNNL 0.4.2 ou ultérieur**. Par défaut, il ajoute le checkout `CYNNL_DIR` avec `add_subdirectory` ; `-DCYNTC_FIND_CYNNL_PACKAGE=ON` utilise à la place un paquet installé via `find_package(CyNNL 0.4.2 CONFIG)`. CyNNL fournit `cynnl::core`, `cynnl::vk`, `cynnl::volk`, les en-têtes Vulkan, les modules Slang publics et `cynnl_add_slang_shader`, qui compile tous les shaders de CyNTC. `slangc` vient de CyNNL : `CYNTC_SLANGC_PATH` et `CYNTC_FETCH_SLANG` sont transmis à `CYNNL_SLANGC_PATH` et `CYNNL_FETCH_SLANG`. L’exécution demande un chargeur Vulkan 1.3 et un pilote/périphérique compatible.

Le SPIR-V de chaque programme de calcul est écrit dans `CYNTC_SPIRV_OUTPUT_DIR` (`<build>/spirv/CyNTC`) ; avec `CYNTC_EMBED_SPIRV=OFF`, il n’est pas intégré à `cyntc_runtime`, qui le lit alors par une `cyntc::runtime::ShaderLibrary` (un dossier, ou des octets fournis par l’hôte). `CYNTC_CYNGINE_TIER=<Debug|Development|Test|Shipping>` avec le fichier de chaîne du moteur reproduit un palier de Cyngine ; [docs/BuildManifest.md](docs/BuildManifest.md) liste les sources, définitions, programmes et les conditions que suit le code.

`CYNTC_BUILD_CLI`, `CYNTC_BUILD_TESTS` et `CYNTC_BUILD_BENCH` contrôlent les cibles facultatives ; `CYNTC_BUILD_IMAGE_CODECS=OFF` laisse stb et TinyEXR de côté quand l’hôte les définit déjà. Séparez les dossiers CPU et Vulkan. La CI existante définit des jobs CPU Windows/Linux et des tests Vulkan Linux Mesa Lavapipe ; les extensions disponibles dépendent du périphérique.

</details>

Pour intégrer la bibliothèque, ajoutez ses sources avec `add_subdirectory(external/CyNTC)` et liez `CyNTC::core`, `CyNTC::encode` ou `CyNTC::runtime`. Le runtime travaille sur le périphérique de l’hôte : `RuntimeCreateInfo::context` est le `cynnl::vk::VkContext` créé par l’hôte, et chaque opération par image a une forme enregistrée (`recordAssetUpload`, `recordFullPack`, `SvtPageCache::recordStreamTile`, `ModeAPipeline::cmdDispatch`) qui écrit dans le tampon de commandes de l’hôte, avec un staging qui lui appartient. Les shaders peuvent échantillonner un asset en ligne avec `shaders/public/cyntc_inline.slang` et `cyntc_inline_coopvec.slang`, depuis des tampons ou des adresses de périphérique (`VulkanRuntime::inlineAddresses`, `inlineFlags`). Aucun paquet installé `find_package(CyNTC)` n’est actuellement défini. Consultez le [manuel d’intégration C++](Documentation/Documentation.html#/fr/integration).

---

## Licence

CyNTC utilise la [licence MIT](LICENSE). Les copyrights et attributions tierces existants restent applicables.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [nlohmann/json 3.11.3](https://github.com/nlohmann/json/tree/v3.11.3) | [MIT](licenses/nlohmann-json.txt) | Configuration de l’encodeur et rapports JSON |
| [stb](https://github.com/nothings/stb) | [MIT ou domaine public](licenses/stb.txt) | Lecture/écriture d’images ; CMake fixe le commit `6b5799b` |
| [TinyEXR 1.0.9](https://github.com/syoyo/tinyexr/tree/v1.0.9) | [BSD-3-Clause et notice OpenEXR incluse](licenses/tinyexr-openexr.txt) | Entrées/sorties EXR ; utilise le zlib de stb dans cette compilation |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [Apache-2.0 / MIT selon le fichier](licenses/vulkan-headers.txt) | En-têtes GPU facultatifs |
| [volk 1.4.309.0](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](licenses/volk.txt) | Chargement des fonctions GPU facultatif |
| [Slang 2026.23](https://github.com/shader-slang/slang/releases/tag/v2026.23) | [Apache-2.0 avec exception LLVM](licenses/slang.txt) | Compilateur de shaders GPU à la compilation ; [notices des composants](licenses/slang-components/) |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](licenses/doctest.txt) | Tests uniquement |
| [Bibliothèque CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/notices/cydoc.txt) | Lecteur et génération du manuel hors ligne |
| [marked 17.0.6](https://github.com/markedjs/marked), [PrismJS 1.30.0](https://github.com/PrismJS/prism), [esbuild 0.25.12](https://github.com/evanw/esbuild) | MIT : [marked](Documentation/DocData/assets/notices/marked.txt), [PrismJS](Documentation/DocData/assets/notices/prismjs.txt), [esbuild](Documentation/DocData/assets/notices/esbuild.txt) | Génération documentaire uniquement |

Consultez [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) et conservez les notices complètes lors de la distribution des composants concernés. Ce tableau est un index de leurs conditions.

## Références

- [Manuel français](Documentation/Documentation.html#/fr/overview) · [English manual](Documentation/Documentation.html#/en/overview)
- [Notes de version](VERSION.fr.md) · [Benchmarks enregistrés](benchmarks/RESULTS.md)
- [Dépôt des sources](https://github.com/MrMybal/CyNTC) · [Suivi des problèmes](https://github.com/MrMybal/CyNTC/issues)

<details>
<summary><strong>AI Usage</strong></summary>

- [Guide d’intégration du projet](Documentation/DocAI.md) — cibles publiques, contrats d’encodage/décodage et principaux fichiers sources.

</details>
