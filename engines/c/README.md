# C compilé en WebAssembly

[compile_model.py](compile_model.py) lit l’export TinyNet-C, construit le plan partagé par les trois variantes CPU et organise les poids INT8. Il génère deux en-têtes temporaires, puis compile [kernels.c](kernels.c) avec Clang et lie le module avec wasm-ld. Les valeurs sont déquantifiées à l’initialisation. Le calcul utilise les vecteurs SIMD de 128 bits.

Depuis la racine du dépôt, après installation des dépendances Python et de la chaîne LLVM, lancez la commande suivante.

```sh
python -m engines.c.compile_model --out build/c
```

Le module [c.wasm](c.wasm) fournit la référence numérique du comparateur. Les tests de parité vérifient aussi les vecteurs intermédiaires de 288 valeurs utilisés par le filtre.
