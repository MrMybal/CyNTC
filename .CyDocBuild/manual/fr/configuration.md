---
id: configuration
title: Configurer un regroupement de matériaux
description: Définir les canaux, espaces colorimétriques et paramètres d’encodage en JSON.
section: Guides
parent: encode
order: 30
sourceRevision: 3
---

## Configuration des textures {#textures}

Enregistrez cet exemple dans `material.json`. Les chemins d’entrée sont résolus depuis le répertoire de travail du processus : lancez la commande dans le dossier contenant les images ou utilisez des chemins absolus.

```json
{
  "backend": "auto",
  "preset": "balanced",
  "profile": "standard64",
  "max_mips": 0,
  "generate_bc7_hints": true,
  "textures": [
    { "name": "albedo", "path": "albedo.png", "channels": 4, "color_space": "sRGB", "desktop_format": "BC7", "arm_format": "ASTC_4x4", "loss_weight": 1.0 },
    { "name": "normal", "path": "normal.png", "channels": 2, "color_space": "NormalXY", "desktop_format": "BC5", "arm_format": "ASTC_4x4", "loss_weight": 1.0 }
  ]
}
```

```sh
build/cyntc-encode --config material.json --output material.cntc
```

Chaque source fournit de 1 à 4 canaux : les `channels` premiers du fichier, ou ceux que nomme `"swizzle"`, une lettre parmi `r`, `g`, `b` et `a` par canal. Par exemple, `"channels": 1, "swizzle": "b"` lit le métal d’une carte ORM regroupée. Les entrées regroupées doivent avoir des dimensions compatibles et totaliser de 1 à 16 canaux. La ligne de commande traite les arguments dans l’ordre ; un `--config` placé plus tard peut remplacer les paramètres ou textures déjà indiqués. Placez `--config` d’abord, puis les options qui doivent le remplacer.

## Couleur et formats cibles {#formats}

Utilisez `sRGB` pour la couleur, `Linear` pour les données linéaires, `NormalXY` pour les normales à deux canaux et `HDR_Log` pour la transformation HDR. Les formats de bureau comprennent `BC1`, `BC3`, `BC4`, `BC5`, `BC6H`, `BC7` et `None`. Les cibles ARM comprennent `ASTC_4x4`, `ASTC_6x6` et `None`.

Les textures `HDR_Log` contiennent des valeurs supérieures à 1, que seul `BC6H` conserve : réglez `desktop_format` sur `BC6H` et `arm_format` sur `None`, ou les deux sur `None` pour l’échantillonnage direct. L’encodeur refuse les autres combinaisons, tout comme les modes B et C à l’exécution. Les valeurs par défaut, `BC7` et `ASTC_4x4`, sont donc refusées pour `HDR_Log`.

Ces paramètres décrivent les textures regroupées et les formats de reconstruction visés. Ils ne prouvent pas que le GPU courant peut échantillonner tous ces formats. Interrogez le support matériel avant de créer ou d’échantillonner une image compressée.

## Réseau et entraînement {#training}

| Champs JSON | Signification |
| --- | --- |
| `latent_format`, `weight_format` | Stockage `int8` ou `fp16` |
| `grid0_channels`, `grid1_channels` | Nombres de caractéristiques latentes ; utiliser des multiples de quatre dans la plage prise en charge de 4 à 16 |
| `grid0_scale_log2`, `grid1_scale_log2` | Puissances de réduction des grilles ; valeurs par défaut 2 et 4 |
| `pos_encoding_dims` | Caractéristiques positionnelles : 8 ou 16 |
| `wrap_x`, `wrap_y` | `true` si la texture [se répète](doc:encode#repeat) sur cet axe ; `false` par défaut |
| `num_steps`, `batch_size` | Budgets explicites ; zéro sélectionne les préréglages |
| `lr_latent`, `lr_mlp` | Taux d’apprentissage des grilles et du MLP |
| `seed` | Graine d’entraînement ; 1337 par défaut |
| `mlp_id` | Référence du MLP enregistrée dans le conteneur |

La structure C++ `EncodeConfig` expose aussi `cpu_threads`, `verbose`, `generate_mipmaps`, `activation` et `qat_start_fraction` ; le chargeur JSON actuel n’importe pas ces champs. Consultez `include/cyntc/encode/config.hpp` pour la structure publique complète. Utilisez l’[API C++ de regroupement](doc:container#cluster) pour entraîner conjointement un MLP partagé.
