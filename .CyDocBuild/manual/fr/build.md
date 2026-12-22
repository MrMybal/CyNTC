---
id: build
title: Compiler CyNTC
description: Compiler l’encodeur CPU ou activer Vulkan et Slang.
section: Guides
parent: overview
order: 10
sourceRevision: 2
---

## Prérequis {#requirements}

Utilisez CMake 3.24+, Ninja, Git et un compilateur C++20. Sous Windows, travaillez dans un terminal de développement Visual Studio x64. CMake télécharge les dépendances depuis leurs dépôts officiels à la première configuration ; cette étape exige donc un accès réseau ou un cache de dépendances préparé.

```sh
git clone https://github.com/MrMybal/CyNTC.git
cd CyNTC
```

## Compilation CPU seule {#cpu}

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Ces commandes créent `cyntc-encode` et `cyntc-tests-cpu` dans `build-cpu/` (avec `.exe` sous Windows). Exécutez `build-cpu/cyntc-encode --help` pour afficher les options de l’encodeur. Cette configuration ne demande ni chargeur Vulkan, ni pilote, ni compilateur Slang.

## Compilation Vulkan {#gpu}

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Le runtime GPU demande un périphérique Vulkan 1.3 utilisable et un chargeur au moment de l’exécution. CMake récupère les en-têtes Vulkan et volk. Il détecte `slangc` sur le système ou télécharge la distribution officielle sélectionnée par `CYNTC_SLANG_VERSION` (`2026.23` par défaut). Les shaders sont compilés pendant la construction. Les opérations coopératives facultatives exigent des extensions compatibles et des fonctionnalités activées sur le périphérique.

## Options CMake {#options}

| Option | Valeur par défaut | Effet |
| --- | --- | --- |
| `CYNTC_ENABLE_VULKAN` | `ON` | Compiler l’encodage GPU, le runtime et les shaders |
| `CYNTC_FETCH_SLANG` | `ON` | Télécharger Slang s’il est absent |
| `CYNTC_SLANGC_PATH` | Vide | Indiquer explicitement le chemin de `slangc` |
| `CYNTC_SLANG_VERSION` | `2026.23` | Version Slang téléchargée automatiquement |
| `CYNTC_BUILD_CLI` | `ON` | Compiler `cyntc-encode` |
| `CYNTC_BUILD_TESTS` | `ON` | Compiler les tests CPU et les tests Vulkan facultatifs |
| `CYNTC_BUILD_BENCH` | `ON` | Compiler `cyntc-bench` si Vulkan est activé |
| `CYNTC_BUILD_IMAGE_CODECS` | `ON` | Compiler stb et TinyEXR ; `OFF` quand votre programme les définit déjà |

Utilisez des répertoires de sortie distincts pour les compilations CPU et Vulkan. Les applications qui intègrent CyNTC peuvent désactiver son exécutable, ses tests et ses benchmarks avant d’ajouter son sous-répertoire CMake. Poursuivez avec l’[intégration de la bibliothèque](doc:integration#cmake).
