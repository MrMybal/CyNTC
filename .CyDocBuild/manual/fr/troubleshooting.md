---
id: troubleshooting
title: Dépannage
description: Résoudre les problèmes de compilation, de GPU, d’entrées et de qualité.
section: Guides
parent: overview
order: 70
sourceRevision: 1
---

## Échec de configuration ou de compilation {#build-errors}

Si Ninja ne trouve pas de compilateur C++ sous Windows, ouvrez un terminal de développement Visual Studio x64 et configurez un nouveau dossier de compilation. Vérifiez le support de C++20 et une version de CMake au moins égale à 3.24.

Si une dépendance ne se télécharge pas, vérifiez l’accès à l’URL officielle indiquée, puis relancez la configuration. Pour `slangc`, fournissez `-DCYNTC_SLANGC_PATH=/path/to/slangc` ou laissez le téléchargement automatique activé. Une compilation CPU seule évite entièrement les outils de shaders.

Ne réutilisez pas un cache CMake avec plusieurs générateurs ou environnements de compilation. Conservez des [dossiers CPU et Vulkan](doc:build#cpu) distincts.

## Échec d’encodage ou sélection du CPU {#encoding}

Utilisez `--backend cpu` pour isoler les problèmes d’entrée ou d’encodage de l’initialisation GPU. Avec `auto`, la sélection du CPU peut signifier que l’encodage GPU n’a pas été compilé ou qu’aucun périphérique Vulkan 1.3 utilisable n’a été trouvé. Réservez une demande explicite `gpu` à une compilation GPU avec un pilote compatible.

Vérifiez les chemins depuis le répertoire de travail, les dimensions des images, le nombre de canaux par entrée et la limite totale de 16 canaux. Créez les répertoires de sortie et lisez le message d’erreur. En JSON, placez `--config` avant les options qui doivent le remplacer.

Si l’aperçu ou le rapport manque, vérifiez séparément son chemin de destination. Contrôlez le code de sortie et les fichiers demandés ; la présence du conteneur ne prouve pas que toutes les sorties facultatives ont été écrites.

## Qualité ou vitesse inattendue {#quality}

Comparez les bons canaux de la texture regroupée et son espace colorimétrique. Une carte de normales ne doit pas être traitée comme une image sRGB ordinaire. Essayez davantage d’étapes, un autre profil ou un stockage FP16, puis comparez qualité et taille. Au-delà de quatre canaux, vérifiez le profil retenu et les poids dans la fonction de perte.

Mesurez l’implémentation et la charge que vous comptez distribuer. Les dimensions des tuiles incluent les bordures, le nombre de mips change le travail total et les extensions GPU déterminent les chemins disponibles. Les [résultats de benchmark](https://github.com/MrMybal/CyNTC/blob/main/benchmarks/RESULTS.md) du dépôt décrivent leur charge enregistrée ; ils ne promettent pas les mêmes performances sur un autre périphérique.

## Échec de reconstruction Vulkan {#runtime}

Consultez le résultat et l’erreur de l’initialisation, du téléversement et de la reconstruction. Vérifiez l’activation des fonctionnalités facultatives sur le périphérique logique, le support du format pour l’usage prévu et la durée de vie des ressources jusqu’à la fin du travail GPU. Contrôlez les tailles de tampons, dimensions des blocs et synchronisations de l’intégration hôte.

Si un chemin coopératif n’est pas disponible, choisissez la sélection automatique ou une implémentation FP16/DP4a disponible. La génération ASTC se vérifie avec des blocs lisibles par le CPU même si le périphérique ne peut pas échantillonner ASTC nativement. Consultez l’[intégration Vulkan](doc:vulkan#tiles).
