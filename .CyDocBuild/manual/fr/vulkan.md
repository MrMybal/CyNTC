---
id: vulkan
title: Intégrer le runtime Vulkan
description: Gérer les périphériques empruntés, l’inférence neuronale et la reconstruction d’images compressées.
section: API
kind: api
parent: integration
order: 60
sourceRevision: 3
---

## Propriété du périphérique et capacités {#device}

Liez `CyNTC::runtime` et incluez `<cyntc/runtime/runtime.hpp>`. Créez d’abord votre instance Vulkan, périphérique physique, périphérique logique, files et pools de commandes. Renseignez `RuntimeCreateInfo` avec ces handles et les fonctions de résolution des procédures de l’instance et du périphérique, puis appelez `VulkanRuntime::init(info, &error)`.

Le runtime emprunte `VkInstance` et `VkDevice`. Il n’en est jamais propriétaire. Gardez-les actifs jusqu’à la libération de toutes les ressources GPU, pipelines, images compressées et allocations du runtime. Les indicateurs facultatifs (`enable_coop_matrix`, `enable_coop_vector`, `enable_subgroup_size_control`) décrivent des fonctionnalités déjà activées à la création du périphérique logique ; positionner un indicateur n’active pas une extension Vulkan.

Consultez `capabilities()` pour FP16, DP4a, les opérations coopératives et le support ASTC natif. `supportsBackend()` et `resolveBackend()` des pipelines indiquent les chemins utilisables. Préférez la sélection automatique sauf si un chemin particulier disponible est nécessaire.

## Téléversement et mode A {#mode-a}

`uploadAsset(asset, transferQueue, commandPool, gpuAsset, apply_denorm, &error)` crée la représentation GPU. Vérifiez le booléen renvoyé. Initialisez `ModeAPipeline`, allouez un jeu de descripteurs avec `allocateAndUpdateSet`, puis enregistrez `cmdDispatch` avec `ModeADispatchParams`.

Le mode A écrit dans un tampon de stockage fourni par l’appelant. Définissez les dimensions de sortie, le niveau de mip et le pas de sortie en accord avec l’allocation du tampon et le nombre de canaux regroupés. Le chemin des vecteurs coopératifs utilise la variante correspondante du jeu de descripteurs (`for_coopvec = true`). Gérez la soumission des commandes et les barrières nécessaires avant de lire la sortie.

## Reconstruction par tuiles ou texture entière {#tiles}

`TileDecompressor` fusionne l’échantillonnage latent, l’inférence neuronale et l’encodage des blocs. Sa primitive `cmdDecompressTileToBlocks` enregistre le travail dans le tampon de commandes de l’appelant. `TileDecompressParams` sélectionne texture et mip, origine en pixels, nombres de blocs, offsets et pas de destination, formats imposés, implémentation et utilisation des indications. Les blocs dépendent du format : 4×4 pour BCn et ASTC 4×4, 6×6 pour ASTC 6×6. Une tuile peut commencer avant la texture ou finir après, pour contenir une bordure : les pixels y sont ceux du bord, ou ceux du bord opposé pour une texture qui [se répète](doc:encode#repeat). Les textures `HDR_Log` ne s’écrivent qu’en `BC6H` ; les autres formats sont refusés.

Pour le mode C, appelez `decompressFullTextureToImage(gpuAsset, options, queue, pool, image, &time_ms, &error)`. `FullDecompressOptions` sélectionne la texture, la plage de mips et les formats et implémentations imposés. `decompressMipToBlockBuffer` renvoie des blocs lisibles par le CPU pour une région donnée, ce qui aide à valider une sortie ASTC sur un périphérique sans échantillonnage ASTC.

Les matrices coopératives sont facultatives ; chaque format, ASTC 6×6 compris, possède aussi un chemin FP16 et un chemin DP4a. La génération d’un format et son échantillonnage natif sont deux capacités distinctes.

## Échantillonner depuis vos shaders {#inline}

Importez `shaders/public/cyntc_inline.slang` (tout GPU Vulkan 1.3) ou `cyntc_inline_coopvec.slang` (vecteurs coopératifs) et appelez `cyntcSampleInline(asset, flags, mip, uv, values)` : la fonction renvoie les canaux d’un texel, avec les mêmes bits que le mode A. `asset` est soit un ensemble de tampons que vous liez, soit les adresses données par `VulkanRuntime::inlineAddresses` ; `flags` vient de `VulkanRuntime::inlineFlags`.

Pour un résultat filtré, obtenez le niveau avec `cyntcMipLevel(asset, duvdx, duvdy)` et appelez `cyntcSampleInlineStochastic(asset, flags, addressMode, uv, lod, rnd, values)`. Le réseau n’est évalué qu’une fois, sur un texel tiré au sort dans l’empreinte trilinéaire. Un échantillon seul est bruité : moyennez-les d’une image à l’autre, par exemple avec l’anticrénelage temporel, et la moyenne est la valeur trilinéaire. Donnez trois nouveaux nombres aléatoires dans [0, 1) à chaque fois.

## Durée de vie et synchronisation {#lifetime}

L’hôte gère la propriété des files, les tampons de commandes, les barrières, les dispositions des images et la synchronisation avec le rendu. Une file de calcul asynchrone dédiée est facultative et doit s’intégrer aux transferts entre familles de files de l’hôte si nécessaire.

Attendez la fin du travail en cours avant de libérer les descripteurs ou ressources. Libérez les pipelines et décompresseurs, appelez `destroyAsset`, `destroyCompressedImage` et `destroyBuffer` pour les allocations concernées, puis arrêtez le runtime avant de détruire le périphérique emprunté. Les en-têtes publics et `tests/vulkan/` proposent des séquences d’appels concrètes.
