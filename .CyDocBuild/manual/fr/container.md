---
id: container
title: Conteneurs et décodage CPU
description: Charger des ressources neuronales, décoder des pixels et utiliser les références MLP partagées.
section: API
kind: api
parent: integration
order: 50
sourceRevision: 3
---

## Charger et valider une ressource {#load}

Utilisez `<cyntc/core/container.hpp>` pour les entrées/sorties sur disque et en mémoire. `IoResult` contient `ok` et un message explicatif `error`, et se convertit explicitement en `bool`.

```cpp
#include <cyntc/core/container.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <stdexcept>

cyntc::CntcAsset asset;
const auto loaded = cyntc::loadAssetFromFile("material.cntc", asset);
if (!loaded) throw std::runtime_error(loaded.error);
const auto pixels = cyntc::decodeMipCpu(
    asset, 0, cyntc::CpuDecodePrecision::Float32, true);
```

`serializeAsset(asset, bytes)` et `deserializeAsset(data, size, asset)` traitent les tampons en mémoire. `validateAsset(asset)` vérifie une ressource en mémoire. Le chargement, l’enregistrement et le téléversement refusent les tailles et offsets hors limites ainsi que les valeurs non finies. Le chargeur contrôle le format et l’intégrité CRC32 ; le CRC32 est une somme de contrôle d’intégrité, pas une authentification des données non fiables.

`saveAssetToFile` écrit un fichier temporaire à côté de la cible, puis le renomme : si le disque est plein ou si le programme s’arrête, l’ancien fichier reste entier. Sous Windows, un fichier tenu ouvert par un autre programme ne peut pas être remplacé ; l’enregistrement renvoie alors une erreur.

## Décoder des pixels et des mips {#decode}

`decodeMipCpu` renvoie des flottants entrelacés, avec `asset.header.num_channels` valeurs par pixel. Utilisez `first_channel` et `channel_count` de chaque texture pour extraire sa plage. Choisissez un indice de mip valide, inférieur à `asset.header.num_mips`.

`decodePixelCpu(asset, mip, u, v, out, precision, apply_denorm)` évalue un pixel. Allouez au moins `num_channels` flottants pour `out` et utilisez des coordonnées UV normalisées au centre du pixel. `apply_denorm` rétablit l’échelle et le biais enregistrés par texture.

`CpuDecodePrecision::Float32` fournit la référence déquantifiée ; `Float16` reproduit le calcul en demi-précision ; `Int8Dp4a` reproduit les produits scalaires quantifiés. Ces modes répondent à des comparaisons de précision différentes et ne produisent pas nécessairement les mêmes flottants.

## Contenu du conteneur {#layout}

`CntcAsset` contient l’en-tête du fichier, les descripteurs des textures regroupées, les métadonnées des mips et grilles, les en-têtes et données MLP, les données latentes et les blocs facultatifs. `findMlp(mlp_id)` recherche le modèle référencé par une ressource. `effectiveBpp()`, `equivalentDesktopBpp()` et `equivalentArmBpp()` fournissent les comparaisons de taille.

Utilisez le sérialiseur au lieu d’écrire directement la mémoire des objets C++. Préservez les blocs facultatifs et les métadonnées MLP et de canaux lorsque vous transformez les ressources. `BCH7` est un bloc facultatif d’indications pour la reconstruction BC7 ; il n’est pas requis pour le décodage neuronal de base.

## Versions du format {#versions}

`grid_header.flags` (`cyntc::GridFlags`) indique comment lire les grilles latentes : le réseau a été entraîné avec ces règles, et chaque décodeur les suit. L’encodeur écrit le format 2.0. Les fichiers au format 1.x se lisent toujours, avec les règles de leur entraînement, et `serializeAsset` réenregistre une telle ressource au format 1.1. Les lecteurs antérieurs à CyNTC 0.3.0 refusent les fichiers au format 2.0.

`kGridFlagWrapX` et `kGridFlagWrapY` signalent un axe sur lequel la texture [se répète](doc:encode#repeat). Ne changez pas les indicateurs d’une ressource encodée : encodez de nouveau la texture.

## Regroupements à MLP partagé {#cluster}

`encodeTextureCluster` reçoit un vecteur de matériaux, chacun composé de son vecteur de `FloatImage`. Il entraîne conjointement un MLP identifié par `config.mlp_id`, avec des grilles latentes propres à chaque matériau, et renvoie des objets `CntcAsset` distincts.

Vérifiez `ClusterEncodeReport::ok`, `error` et les rapports par ressource. L’intégration doit préserver la relation au modèle partagé ; l’entraînement conjoint ne prouve pas à lui seul que l’hôte déduplique la mémoire ou le stockage du modèle. La ligne de commande expose actuellement l’encodage individuel de regroupements de textures ; utilisez l’API C++ pour entraîner plusieurs matériaux ensemble.
