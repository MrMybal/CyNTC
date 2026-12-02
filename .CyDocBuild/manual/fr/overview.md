---
id: overview
title: CyNTC
description: Compression neuronale de textures pour applications C++ et moteurs de rendu.
section: Guides
order: 0
sourceRevision: 1
---

## À quoi sert CyNTC {#purpose}

CyNTC 0.1.0 encode des textures dans un conteneur `.cntc` composé de grilles latentes et d’un petit perceptron multicouche (MLP). Il rassemble une ou plusieurs textures, pour un total de 1 à 16 canaux, dans une représentation neuronale commune. Les mipmaps, les poids quantifiés et les indications BC7 facultatives accompagnent la ressource.

L’encodeur est écrit en C++20. L’encodage CPU et le décodage de référence fonctionnent sans Vulkan, Python, PyTorch ni CUDA. L’encodeur GPU facultatif utilise le calcul Vulkan 1.3 et la différentiation automatique de Slang.

## Choisir un parcours {#workflows}

| Objectif | Point de départ |
| --- | --- |
| Compiler l’encodeur sans GPU | [Compilation CPU](doc:build#cpu) |
| Convertir une image en ressource neuronale | [Encoder une texture](doc:encode#first-asset) |
| Regrouper les textures d’un matériau et choisir leurs formats | [Configuration](doc:configuration#textures) |
| Appeler l’encodeur en C++ | [Intégration de la bibliothèque](doc:integration#encode-memory) |
| Lire un conteneur ou décoder sur CPU | [Conteneur et décodage](doc:container#load) |
| Décoder dans un moteur Vulkan | [Intégration Vulkan](doc:vulkan#device) |

## Modes d’exécution GPU {#modes}

- **Mode A :** évalue la représentation neuronale dans un tampon de sortie. Les implémentations comprennent FP16, les produits scalaires INT8 (DP4a) et les vecteurs coopératifs NVIDIA facultatifs.
- **Mode B :** reconstruit une tuile de texture virtuelle et encode ses blocs de sortie en une passe de calcul. L’application hôte intègre ces blocs dans son cache de pages physiques.
- **Mode C :** reconstruit une texture complète, avec les niveaux de mip sélectionnés, dans une image Vulkan compressée native.

Les modes B/C disposent de chemins BCn et ASTC. Les matrices coopératives accélèrent les configurations compatibles. Les extensions matérielles et l’échantillonnage ASTC natif dépendent du périphérique ; interrogez ses capacités et choisissez une implémentation disponible.

```diagram
{"type":"flow","title":"Parcours d’une texture","description":"Encodez les images sources une fois, puis décodez la ressource neuronale sur CPU ou avec Vulkan.","nodes":[{"id":"images","label":"Textures sources","x":0,"y":0},{"id":"encode","label":"Encodeur CPU / GPU","x":240,"y":0},{"id":"asset","label":"Ressource .cntc","x":480,"y":0},{"id":"decode","label":"Décodeur CPU / Vulkan","x":720,"y":0}],"edges":[{"from":"images","to":"encode"},{"from":"encode","to":"asset"},{"from":"asset","to":"decode"}]}
```

## Composants et licence {#components}

`CyNTC::core` fournit les entrées/sorties du conteneur, le décodage CPU et les métriques. `CyNTC::encode` ajoute l’entraînement et les entrées/sorties d’images. `CyNTC::runtime` ajoute le runtime Vulkan facultatif. L’exécutable `cyntc-encode` permet l’encodage hors ligne.

CyNTC utilise la licence MIT. Les composants tiers conservent leurs licences ; consultez l’[inventaire des licences](https://github.com/MrMybal/CyNTC/blob/main/THIRD_PARTY_NOTICES.md) du dépôt. Ce manuel utilise la bibliothèque CyDoc 0.2.0 sous [licence MIT](https://github.com/MrMybal/CyDoc/blob/main/LICENSE). Sa notice est incluse dans le dossier `DocData/assets/notices/` du manuel.
