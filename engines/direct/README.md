# WebAssembly direct

[compile_direct.py](compile_direct.py) vérifie la topologie ONNX attendue et réutilise le plan de [TinyNet-C](../c/compile_model.py). [wasm_binary.py](wasm_binary.py) écrit les sections, types, instructions et indices du module. [wasm_kernels.py](wasm_kernels.py) construit les boucles SIMD pour les convolutions, les activations et les réductions.

Depuis la racine du dépôt, avec les dépendances Python, cette commande produit le binaire sans Clang ni éditeur de liens.

```sh
python -m engines.direct.compile_direct --out build/direct
```

La version chronométrée utilise une taille fixe de bloc. [Les tests](../../tests/test_direct.py) contrôlent le format binaire, les poids et la parité avec la référence C. Les options expérimentales de la ligne de commande restent séparées du module [direct.wasm](direct.wasm) distribué.

## Profilage par couche

```sh
python -m engines.direct.compile_direct --profile --out build/profile
```

Le module [profile.wasm](profile.wasm) exporte les mêmes fonctions et des fonctions `layer0()`, `layer1()`… sans arguments. Après `init()` et l’écriture de l’entrée, les appeler dans l’ordre de [layers.json](layers.json) pour mesurer chaque opération. `run()` exécute la séquence complète.

Pour les sorties spatiales, `map.offset` est une adresse en octets dans la mémoire WASM. Les `side × side` pixels sont stockés ligne par ligne, à raison de `stride` valeurs Float32 par pixel, dont les `channels` premières sont utiles. Lire la carte après sa couche, lors d’un passage distinct du chronométrage. Les couches suivantes peuvent réutiliser le même tampon.
