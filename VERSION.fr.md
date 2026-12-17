# CyNTC 0.2.1

Cette version source reprend le numéro déclaré dans `CMakeLists.txt`. Elle est distribuée sous forme de sources ; le README ne renvoie à aucune distribution binaire et ce numéro n’établit aucun statut de stabilité.

## Changements de la 0.2.1

- **Barrières autour de la conversion des poids** (`VulkanRuntime::recordAssetUpload`, périphériques qui offrent la disposition optimale des vecteurs coopératifs) : `vkCmdConvertCooperativeVectorMatrixNV` s’exécute dans un étage de pipeline à lui, ni transfert ni calcul. La barrière d’avant visait l’étage de calcul, celle d’après ne citait que transfert et calcul comme sources ; les deux portent maintenant sur tous les étages, comme celles qui entourent la conversion de CyNNL. Signalé par Cyngine. Test : `test_record_forms.cpp`, « the barriers around the weight conversion cover its pipeline stage », qui lit les masques d’étages enregistrés au travers d’une table de fonctions enveloppée.
- Vérifiée sur **CyNNL 0.4.1** (CI fixée sur `7f047a55`) ; CyNNL 0.4.0 ou ultérieur reste accepté.

## Changements de la 0.2.0

- **CyNNL 0.4.0 ou ultérieur** est requis (`cmake/ImportCyNNL.cmake`, CI fixée sur CyNNL `4b3812b8`).
- **Un seul contexte Vulkan, celui de l’hôte** : `RuntimeCreateInfo` prend le `cynnl::vk::VkContext` créé par l’hôte (`ExternalVkContext`) au lieu de handles bruts ; le runtime ne crée ni instance, ni périphérique, ni contexte. Ses callbacks d’allocation et son cache de pipelines servent à chaque objet Vulkan, et la mémoire du périphérique est comptée dans `VkContext::deviceMemoryStats()`. `disableCooperativeVector` / `disableCooperativeMatrix` imposent le chemin commun.
- **Formes enregistrées** pour chaque opération par image, écrites dans le tampon de commandes de l’hôte avec un staging qui lui appartient (`cynnl::vk::StagingRange`), sans soumission ni attente : `createAsset` + `recordAssetUpload` ; `prepareFullPack` + `recordFullPack` + `releaseJob` (mode C) ; `SvtPageCache::beginFrame` + `recordStreamTile`, avec des régions de travail par image (`SvtCacheCreateInfo::frames_in_flight`, `max_tiles_per_frame`). Les fonctions synchrones (`uploadAsset`, `decompressFull*`, `streamTileAsync`) restent pour les outils, les tests et les benchmarks, et n’attendent que leur propre fence.
- **SPIR-V hors du binaire** : chaque programme de calcul est écrit dans `CYNTC_SPIRV_OUTPUT_DIR` ; avec `CYNTC_EMBED_SPIRV=OFF`, le runtime le lit par `cyntc::runtime::ShaderLibrary` (un dossier ou des octets fournis par l’hôte, vérifiés par nom et par contenu). La liste des programmes est dans `docs/BuildManifest.md`.
- **Échantillonnage en ligne** depuis les shaders de l’hôte : `shaders/public/cyntc_inline.slang` et `cyntc_inline_coopvec.slang` évaluent un asset depuis des tampons liés ou des adresses de périphérique (`VulkanRuntime::inlineAddresses`), avec la même interface pour les deux formes ; `VulkanRuntime::inlineFlags` indique si les poids CoopVec sont prêts. Le mode A passe lui-même par ces fonctions, et les tests vérifient la parité au bit près.
- Les programmes de tuiles FP16 ne déclarent plus la capacité de produit scalaire entier (l’évaluateur DP4a est choisi par type, non par un drapeau à l’exécution).
- La génération des indications BC7 et les chemins CPU exécutent leur travail parallèle par `cynnl::parallelFor` (l’exécuteur de l’hôte s’il en a installé un) ; CyNTC ne crée aucun fil.
- Le code tiers (nlohmann/json, stb, TinyEXR, doctest) est fourni dans `third_party/` ; la configuration ne télécharge rien (sauf `slangc` avec `CYNTC_FETCH_SLANG=ON`).
- `CYNTC_CYNGINE_TIER=<Debug|Development|Test|Shipping>` reproduit les paliers de compilation de Cyngine avec la chaîne du moteur (clang-cl/clang, avertissements en erreurs) ; `docs/BuildManifest.md` consigne les sources, définitions, programmes et les conditions que suit le code.

## Capacités incluses

- Encodeur CPU et décodeur de référence C++20, avec encodage GPU Vulkan 1.3/Slang facultatif.
- Conteneurs `.cntc` (format 1.1) de 1 à 16 canaux au total, mipmaps, stockage INT8/FP16, CRC32 de l’en-tête et des données, et indications BC7 facultatives.
- Inférence Vulkan en mode A, reconstruction de tuiles en mode B et d’images entières en mode C.
- Reconstruction BCn/ASTC, vecteurs et matrices coopératifs facultatifs et entraînement conjoint d’un MLP partagé.
- Encodage d’images en ligne de commande, rapports/aperçus, tests CPU/Vulkan et benchmarks GPU.
- Manuel hors ligne complet en anglais et français, généré avec la bibliothèque CyDoc 0.2.0.

## Robustesse et comportement

- Le chargement vérifie chaque taille, offset et dimension d’un fichier `.cntc` (grilles, couches du MLP, plages des chunks, tailles décompressées, tables d’indications BC7) et renvoie une erreur pour un fichier malformé ou forgé. Le format 1.1 ajoute un CRC32 des données ; les fichiers 1.0 qui n’en ont pas restent lisibles.
- `encodeTextures` et `encodeTextureCluster` valident la configuration et les images d’entrée (1 à 4 canaux par texture, tailles des buffers, valeurs finies) avant toute allocation.
- Les décodeurs renvoient du HDR linéaire pour les textures `HDR_Log` sur tous les chemins (CPU, modes A/B/C) ; l’encodage cluster applique la même normalisation HDR.
- Les mipmaps sont filtrés selon l’espace colorimétrique : sRGB en lumière linéaire, NormalXY en normales renormalisées.
- Les PNG 16 bits gardent leur précision ; les chemins de fichiers sont gérés en Unicode sous Windows.
- Le SSIM est le SSIM standard à fenêtre gaussienne 11×11.
- Les endpoints ASTC CEM 8/12 sont ordonnés pour que le matériel n’applique jamais la « blue contraction » par erreur ; le décodeur de référence suit la règle de la spécification.

## Limites

- Les opérations coopératives et l’échantillonnage natif des formats compressés dépendent des fonctionnalités activées et du support des formats.
- La reconstruction ASTC 6×6 utilise FP16/DP4a ; ce format n’emploie pas l’accélération par matrices coopératives.
- L’hôte possède le périphérique Vulkan, le contexte CyNNL, la synchronisation et la durée de vie du staging et des tampons de commandes passés aux formes enregistrées.
- L’encodeur GPU est un outil hors ligne : il crée encore son propre périphérique et son propre contexte Vulkan.
- Lavapipe (et tout pilote sans produit scalaire 4×8 bits accéléré) passe par le chemin FP16, pas par DP4a.
- CMake expose des alias de l’arbre de compilation ; aucun paquet installé `find_package(CyNTC)` n’est fourni.
- L’entraînement conjoint de matériaux est accessible par l’API C++, sans commande dédiée dans le CLI.
- Le chargeur JSON accepte un sous-ensemble de la configuration C++ complète ; consultez les champs pris en charge dans le manuel.

Les performances enregistrées sont conservées dans [benchmarks/RESULTS.md](benchmarks/RESULTS.md). Elles décrivent le matériel et la charge indiqués, sans garantir les mêmes résultats sur un autre système.

Cette version source ne contient aucune liste distincte de bugs confirmés. Consultez ou signalez les problèmes dans le [suivi du projet](https://github.com/MrMybal/CyNTC/issues).
