# WebAssembly direct

[compile_direct.py](compile_direct.py) vérifie la topologie ONNX attendue et réutilise le plan de [TinyNet-C](../c/compile_model.py). [wasm_binary.py](wasm_binary.py) écrit les sections, types, instructions et indices du module. [wasm_kernels.py](wasm_kernels.py) construit les boucles SIMD pour les convolutions, les activations et les réductions.

Depuis la racine du dépôt, avec les dépendances Python, cette commande produit le binaire sans Clang ni éditeur de liens.

```sh
python -m engines.direct.compile_direct --out build/direct
```

La version chronométrée utilise une taille fixe de bloc. [Les tests](../../tests/test_direct.py) contrôlent le format binaire, les poids et la parité avec la référence C. Les options expérimentales de la ligne de commande restent séparées du module [direct.wasm](direct.wasm) distribué.
