# CyNTC 0.1.0

Cette version source reprend le numéro déclaré dans `CMakeLists.txt`. Elle est distribuée sous forme de sources ; le README ne renvoie à aucune distribution binaire et ce numéro n’établit aucun statut de stabilité.

## Capacités incluses

- Encodeur CPU et décodeur de référence C++20, avec encodage GPU Vulkan 1.3/Slang facultatif.
- Conteneurs `.cntc` de 1 à 16 canaux au total, mipmaps, stockage INT8/FP16, CRC32 et indications BC7 facultatives.
- Inférence Vulkan en mode A, reconstruction de tuiles en mode B et d’images entières en mode C.
- Reconstruction BCn/ASTC, vecteurs et matrices coopératifs facultatifs et entraînement conjoint d’un MLP partagé.
- Encodage d’images en ligne de commande, rapports/aperçus, tests CPU/Vulkan et benchmarks GPU.
- Manuel hors ligne complet en anglais et français, généré avec la bibliothèque CyDoc 0.2.0.

## Limites

- Les opérations coopératives et l’échantillonnage natif des formats compressés dépendent des fonctionnalités activées et du support des formats.
- La reconstruction ASTC 6×6 utilise FP16/DP4a ; ce format n’emploie pas l’accélération par matrices coopératives.
- L’intégration gère la propriété du périphérique Vulkan, la synchronisation et la durée de vie des ressources.
- CMake expose des alias de l’arbre de compilation ; aucun paquet installé `find_package(CyNTC)` n’est fourni.
- L’entraînement conjoint de matériaux est accessible par l’API C++, sans commande dédiée dans le CLI.
- Le chargeur JSON accepte un sous-ensemble de la configuration C++ complète ; consultez les champs pris en charge dans le manuel.
- `stb` suit actuellement la branche officielle `master` ; une nouvelle configuration peut récupérer une autre révision.

Les performances enregistrées sont conservées dans [benchmarks/RESULTS.md](benchmarks/RESULTS.md). Elles décrivent le matériel et la charge indiqués, sans garantir les mêmes résultats sur un autre système.

Cette version source ne contient aucune liste distincte de bugs confirmés. Consultez ou signalez les problèmes dans le [suivi du projet](https://github.com/MrMybal/CyNTC/issues).
