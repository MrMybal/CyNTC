---
id: integration
title: Intégrer la bibliothèque C++
description: Lier les cibles CMake publiques et encoder des textures en mémoire.
section: API
kind: api
order: 40
sourceRevision: 1
---

## Intégration CMake {#cmake}

Ajoutez les sources de CyNTC à votre projet, puis liez la cible adaptée à votre usage :

```cmake
set(CYNTC_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNTC_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(CYNTC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNTC_BUILD_BENCH OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNTC)
target_link_libraries(my_app PRIVATE CyNTC::encode)
target_compile_features(my_app PRIVATE cxx_std_20)
```

`CyNTC::core` fournit la gestion des conteneurs et le décodage de référence. `CyNTC::encode` lie le cœur et ajoute l’encodage et les entrées/sorties d’images. Lorsque Vulkan est activé, `CyNTC::runtime` fournit la reconstruction GPU. Il s’agit d’alias de l’arbre de compilation ; le projet ne définit actuellement aucun paquet installé `find_package(CyNTC)`.

## Encoder une image en mémoire {#encode-memory}

Incluez `<cyntc/encode/encoder.hpp>`. `FloatImage` conserve les flottants entrelacés dans l’ordre `[y * width + x][channel]`. Fournissez un `InputTextureSpec` pour chaque image correspondante, avec le nombre de canaux et l’espace colorimétrique souhaités.

```cpp
#include <cyntc/encode/encoder.hpp>
#include <stdexcept>

cyntc::FloatImage image;
image.width = image.height = 16;
image.channels = 4;
image.pixels.resize(16 * 16 * 4, 0.5f);

cyntc::EncodeConfig config;
config.backend = cyntc::EncodeBackend::Cpu;
config.preset = cyntc::QualityPreset::Fast;
config.textures.emplace_back();
config.textures[0].channel_count = 4;
config.textures[0].color_space = cyntc::ColorSpace::Linear;

cyntc::CntcAsset asset;
const auto report = cyntc::encodeTextures(config, {image}, asset);
if (!report.ok) throw std::runtime_error(report.error);
const auto saved = cyntc::saveAssetToFile(asset, "example.cntc");
if (!saved) throw std::runtime_error(saved.error);
```

Pour charger des fichiers, renseignez plutôt `config.textures[i].file_path`, puis appelez `encodeFromFiles(config, asset, outputPath)`. Un chemin de sortie vide conserve le résultat encodé en mémoire.

## API publique de l’encodeur {#api}

| Fonction / type | Contrat |
| --- | --- |
| `isGpuEncoderAvailable(std::string*)` | Indique si l’entraînement GPU est disponible ; renvoie éventuellement le nom du périphérique |
| `encodeTextures(config, images, out_asset)` | Encode les entrées en mémoire ; vérifier `EncodeReport::ok` et `error` |
| `encodeFromFiles(config, out_asset, output_path)` | Charge les images configurées, les encode et écrit éventuellement la ressource |
| `EncodeReport` | Métriques d’implémentation, de temps, de taille et de qualité ; expose `toJsonString()` et `toHumanSummary()` |
| `encodeTextureCluster(config, materials, out_assets)` | Entraîne conjointement un MLP partagé par plusieurs matériaux |

Les définitions de `<cyntc/encode/config.hpp>` et `<cyntc/encode/encoder.hpp>` constituent le contrat public. Consultez le [décodage du conteneur](doc:container#decode) et l’[intégration Vulkan](doc:vulkan#device) pour exploiter le résultat.
