# WebGPU

[gpu.mjs](gpu.mjs) vérifie le SHA-256 de [adaptive.wasm](../adaptive/adaptive.wasm) et extrait ses paramètres. Les [shaders WGSL](gpu-kernels.mjs) calculent le réseau sur le GPU. Les activations intermédiaires restent dans des tampons GPU. La lecture finale récupère les scores et les 288 caractéristiques nécessaires au [filtre de refus](../../runtime/tiny.mjs).

Le [worker](../../web/bench.mjs) sélectionne la variante traitant deux ou quatre pixels selon cinq mesures par variante. Il inclut dans le chrono l’envoi de l’image normalisée et la récupération des résultats. Le chemin par [texture](gpu-input.mjs) sert à une entrée caméra et reste hors de ce test sur photo.

WebGPU nécessite un navigateur compatible et un contexte sécurisé, dont localhost. Après `python3 build.py` et `npm ci`, lancez `npm run test:gpu` dans un environnement Chrome avec accélération matérielle. Un second scénario simule une perte du GPU en cours de course et vérifie le retour au classement CPU.
