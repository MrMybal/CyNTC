# CyNTC 0.3.0

Cette version source reprend le numéro déclaré dans `CMakeLists.txt`. Elle est distribuée sous forme de sources ; le README ne renvoie à aucune distribution binaire et ce numéro n’établit aucun statut de stabilité.

## Changements de la 0.3.0

Fin de l’audit du 2026-12-22 (numéros entre crochets). **Nouveau format de fichier, 2.0.** Les fichiers au format 1.x se lisent comme avant, au bit près sur tous les chemins (vérifié sur le CPU et sur une RTX 3090) ; les versions antérieures à la 0.3.0 refusent les nouveaux fichiers.

**À réencoder, pour en profiter**

- Toute texture dont le bord gauche ou haut compte [B3] : les anciens fichiers gardent l’ancienne formule, et son défaut.
- Les textures répétées (sols, murs), avec `--wrap xy` [A1].

**Format de fichier**

- **Bords** [B3] : près des bords gauche et haut, les grilles latentes étaient lues avec une mauvaise seconde cellule, aux quatre endroits qui les lisent. Les nouveaux fichiers utilisent la bonne formule ; le décodeur et l’entraîneur CPU partagent désormais une seule définition, de même que les décodeurs et l’entraîneur GPU. Sur une image 64×64, la bande de 2 pixels à gauche et en haut passe de 24,8 à 29,0 dB, comme les deux autres bords.
- **Textures répétées** [A1] : un indicateur par axe (`kGridFlagWrapX`, `kGridFlagWrapY`). Les grilles et l’encodage positionnel se poursuivent d’un bord à l’autre dans les deux entraîneurs, dans le décodeur CPU et dans les modes A, B et C ; la bordure d’une tuile contient les pixels du bord opposé. Options `--wrap none|x|y|xy` (ligne de commande), `wrap_x` / `wrap_y` (JSON et `EncodeConfig`). Par défaut : pas de répétition, comme avant.
- Les règles sont dans `CntcGridHeader::flags` (anciennement `reserved`). Une ressource sans indicateur s’écrit toujours au format 1.1.

**HDR** [B4]

- `HDR_Log` avec un autre format de blocs que `BC6H` est refusé, avec un message, par l’encodeur et par les modes B et C : ces formats gardent [0, 1] et tout ce qui dépassait était perdu sans un mot. **Les valeurs par défaut d’`InputTextureSpec` sont concernées** : une texture `HDR_Log` demande `desktop_format` `BC6H` (ou `None`) et `arm_format` `None`.
- `toVkFormat` renvoie `VK_FORMAT_UNDEFINED` pour ces couples. Les anciens fichiers qui nomment un tel format se chargent toujours, et se décodent avec `format_override = BC6H`.

**API**

- `CntcGpuAssetInfo` passe de 48 à 64 octets (`grid_flags`) : recompilez les shaders de l’hôte qui importent les modules de CyNTC. `cyntcSampleGridBilinear` reçoit les indicateurs.
- Nouvel en-tête `cyntc/core/grid_sampling.hpp` ; `keepsHdr(format)` dans `format.hpp`.

## Changements de la 0.2.2

Corrections de l’audit du 2026-12-22 (numéros entre crochets). Le format `.cntc` ne change pas : tous les fichiers écrits par la 0.2.1 se lisent, avec la même formule.

**À réencoder, si vous êtes concerné**

- Les textures lues en 1 ou 2 canaux depuis un fichier PNG, TGA, JPG ou HDR [B1] : le fichier contenait la luminance (et l’alpha), pas le canal rouge (et le vert).
- Les textures dont un niveau a une taille impaire, par exemple 100×100 ou 1920×1080 [B5] : leurs mips étaient décalés, jusqu’à 0,7 texel.

**Résultats qui changent**

- **Canaux d’une image** [B1] : `channels: 1` ou `2` garde les premiers canaux du fichier, quel que soit son format. Nouveau choix par nom : `"swizzle": "rg"` (JSON), `--swizzle rg` (ligne de commande), `InputTextureSpec::swizzle` et une surcharge de `loadImageFile` (C++).
- **Encodeur BC6H** [B2] : les extrémités et les poids sont choisis sur l’échelle que le matériel interpole (les bits d’un demi-flottant), le long de l’axe principal du bloc. Erreur moyenne 1,05 % → 0,31 % sur un ciel, 22,8 % → 1,80 % sur des blocs contrastés ; +5 % de temps GPU.
- **Mips de taille impaire** [B5] : chaque texel fait la moyenne des trois qu’il couvre, avec leur poids. Les tailles paires donnent les mêmes bits.
- **BC7 opaque** [B6] : un alpha de 255 se décode en 255, et non plus en 254. Les indications des nouveaux fichiers peuvent différer ; les anciens fichiers ne demandent rien.
- **Décodeur BC7 de référence** [B7] : les modes 0 et 2 sont justes (trois sous-ensembles), et rien n’est lu au-delà des 16 octets d’un bloc.
- **`HDR_Log`** [B9] : les valeurs proches du plus grand flottant plafonnent à 2^127 au lieu de devenir infinies, sur CPU comme sur GPU.
- Le décodage CPU pixel par pixel (`decodePixelCpu`) additionne dans l’ordre de CyNNL 0.4.2 et redonne les mêmes bits que `decodeMipCpu`.

**Vitesse**

- **Encodeur CPU** [O1] : la fin de chaque étape (gradients des grilles, Adam, perte) est partagée entre les fils. Une étape en 4096² prend environ deux fois moins de temps avec 8 fils ; les octets encodés sont les mêmes quel que soit le nombre de fils.

**Nouveautés**

- **Échantillonnage en ligne filtré** [A2] (`shaders/public/cyntc_inline*.slang`) : `cyntcMipLevel` et `cyntcSampleInlineStochastic` donnent un filtrage trilinéaire pour une seule évaluation du réseau par échantillon. Un hôte qui a écrit son propre `ICyntcInlineAsset` doit y ajouter `cyntcInfo()` ; les deux types fournis par CyNTC l’ont.
- `CYNTC_BUILD_IMAGE_CODECS=OFF` laisse stb et TinyEXR de côté quand l’hôte les définit déjà.

**Fichiers**

- **L’enregistrement** [B8] passe par un fichier temporaire, renommé à la fin : un disque plein ou un arrêt laisse l’ancien fichier entier. Sous Windows, un fichier tenu ouvert par un autre programme ne peut pas être remplacé : l’enregistrement échoue avec un message.
- **Le chargement** [B9] refuse les valeurs non finies, les poids et biais qui dépassent un demi-flottant, les offsets de grille qui ne sont pas des multiples de 4 et un en-tête en désaccord avec les tables. L’encodeur n’a jamais écrit de tels fichiers.

**Dépendances**

- **CyNNL 0.4.2 ou ultérieur** (CI fixée sur `5efc128`) : `cynnl/core/file_io.hpp` et l’ordre des sommes CPU. Un moteur qui compile CyNNL lui-même ajoute `src/core/file_io.cpp`.
- `cyntc_hw_sample_verify.slang`, un programme de test, passe de `shaders/runtime` à `tests/vulkan/shaders`.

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

- Le chargement vérifie chaque taille, offset et dimension d’un fichier `.cntc` (grilles, couches du MLP, plages des chunks, tailles décompressées, tables d’indications BC7), refuse les valeurs non finies et renvoie une erreur pour un fichier malformé ou forgé. Le format 1.1 ajoute un CRC32 des données ; les fichiers 1.0 qui n’en ont pas restent lisibles.
- `encodeTextures` et `encodeTextureCluster` valident la configuration et les images d’entrée (1 à 4 canaux par texture, tailles des buffers, valeurs finies) avant toute allocation.
- Les décodeurs renvoient du HDR linéaire pour les textures `HDR_Log` sur tous les chemins (CPU, modes A/B/C) ; l’encodage cluster applique la même normalisation HDR.
- Les mipmaps sont filtrés selon l’espace colorimétrique : sRGB en lumière linéaire, NormalXY en normales renormalisées.
- Les PNG 16 bits gardent leur précision ; les chemins de fichiers sont gérés en Unicode sous Windows.
- Le SSIM est le SSIM standard à fenêtre gaussienne 11×11.
- Les endpoints ASTC CEM 8/12 sont ordonnés pour que le matériel n’applique jamais la « blue contraction » par erreur ; le décodeur de référence suit la règle de la spécification.

## Limites

- Les opérations coopératives et l’échantillonnage natif des formats compressés dépendent des fonctionnalités activées et du support des formats.
- L’hôte possède le périphérique Vulkan, le contexte CyNNL, la synchronisation et la durée de vie du staging et des tampons de commandes passés aux formes enregistrées.
- L’encodeur GPU est un outil hors ligne : il crée encore son propre périphérique et son propre contexte Vulkan.
- Lavapipe (et tout pilote sans produit scalaire 4×8 bits accéléré) passe par le chemin FP16, pas par DP4a.
- CMake expose des alias de l’arbre de compilation ; aucun paquet installé `find_package(CyNTC)` n’est fourni.
- L’entraînement conjoint de matériaux est accessible par l’API C++, sans commande dédiée dans le CLI.
- Le chargeur JSON accepte un sous-ensemble de la configuration C++ complète ; consultez les champs pris en charge dans le manuel.

Les performances enregistrées sont conservées dans [benchmarks/RESULTS.md](benchmarks/RESULTS.md). Elles décrivent le matériel et la charge indiqués, sans garantir les mêmes résultats sur un autre système.

Cette version source ne contient aucune liste distincte de bugs confirmés. Consultez ou signalez les problèmes dans le [suivi du projet](https://github.com/MrMybal/CyNTC/issues).
