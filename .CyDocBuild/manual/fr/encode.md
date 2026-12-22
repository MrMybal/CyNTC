---
id: encode
title: Encoder des textures
description: Produire une ressource .cntc, un rapport de qualité et un aperçu décodé.
section: Guides
parent: overview
order: 20
sourceRevision: 3
---

## Première ressource {#first-asset}

Compilez l’[encodeur CPU](doc:build#cpu), puis fournissez une image PNG, TGA, HDR ou EXR. Depuis la racine du dépôt :

```sh
build-cpu/cyntc-encode --input albedo.png --channels 4 --output albedo.cntc --backend cpu --preset fast --report-json report.json --decode-preview preview.png
```

Sous Windows, l’exécutable se nomme `build-cpu/cyntc-encode.exe`. Remplacez `albedo.png` par le chemin de votre image. Créez les répertoires de sortie au préalable. Un encodage réussi écrit la ressource `.cntc`, affiche son résumé et produit, sur demande, les métriques JSON et un aperçu PNG de la première texture regroupée au mip 0.

Vérifiez le code de sortie et comparez l’aperçu à l’original. L’entraînement entraîne des pertes ; la qualité dépend de l’image, de la résolution latente, du profil du réseau, de la quantification et du budget d’entraînement.

## Implémentation et qualité {#quality}

`--backend auto` privilégie un GPU utilisable et se replie sur le CPU. `gpu` demande l’encodeur Vulkan ; `cpu` sélectionne explicitement l’encodeur C++. Une compilation CPU seule ne peut pas encoder sur GPU.

Les préréglages `--preset fast`, `balanced` et `high` choisissent des budgets de 400, 1200 et 2500 étapes. Utilisez `--steps N` et `--batch N` pour remplacer le nombre d’étapes et la taille du mini-lot. Le profil par défaut est `tiny32` ; au-delà de quatre canaux au total, les configurations qui utilisent ce profil par défaut sélectionnent automatiquement `standard64`.

## Regrouper les textures et les mipmaps {#packing}

Répétez `--input` et placez `--channels` immédiatement après l’entrée concernée. Le total doit rester limité à 16 canaux.

```sh
build/cyntc-encode --input albedo.png --channels 4 --input normal.png --channels 2 --output material.cntc --backend auto --mips 0 --bc7-hints
```

`--channels N` garde les N premiers canaux du fichier, quel que soit son format : 1 lit le rouge, 2 lisent le rouge et le vert. Pour en garder d’autres, nommez-les avec `--swizzle` après l’entrée : `--swizzle a` pour l’alpha, `--swizzle bg` pour le bleu puis le vert. L’option fixe aussi le nombre de canaux.

Utilisez une [configuration JSON](doc:configuration#textures) pour définir l’espace colorimétrique, les formats cibles et le poids dans la fonction de perte de chaque texture. `--mips 1` conserve le niveau de base (valeur par défaut) ; `--mips 0` génère la chaîne complète prise en charge jusqu’à 4×4. Une valeur positive limite le nombre de niveaux.

## Textures qui se répètent {#repeat}

Ajoutez `--wrap xy` pour une texture faite pour être répétée, comme un sol ou un mur ; `--wrap x` ou `--wrap y` si elle ne se répète que sur un axe. Les bords opposés sont alors entraînés comme des voisins : une surface carrelée ne montre pas de couture, et la bordure d’une tuile de texture virtuelle contient les pixels du bord opposé. En JSON, utilisez `wrap_x` et `wrap_y` ; en C++, `EncodeConfig::wrap_x` et `wrap_y`.

Gardez la valeur par défaut, `none`, pour une texture qui n’est pas répétée : ses bords opposés n’ont rien en commun. Le choix est enregistré dans le fichier ; échantillonnez le résultat avec un échantillonneur qui répète, ou avec `CYNTC_ADDRESS_REPEAT` pour l’échantillonnage en ligne filtré.

## Stockage et rapports {#reports}

`--latent-format int8|fp16` et `--weight-format int8|fp16` choisissent le stockage des grilles latentes et des poids. INT8 est la valeur par défaut. `--bc7-hints` ajoute des indications facultatives `BCH7` de mode et de partition, en échange d’un fichier plus volumineux.

Le rapport contient l’implémentation utilisée, les dimensions, les nombres de canaux et de mips, le temps d’entraînement, la taille du conteneur, les bits effectifs par pixel et les métriques de qualité du décodage CPU FP32 et DP4a. Les ratios de compression utilisent les formats cibles équivalents configurés. Vérifiez ces paramètres avant de comparer des regroupements de matériaux différents.

Exécutez `cyntc-encode --help` pour consulter toutes les options. En cas d’échec, suivez le [guide de dépannage](doc:troubleshooting#encoding).
