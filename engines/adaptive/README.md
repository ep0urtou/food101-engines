# WASM adaptatif

Le [générateur direct](../direct/compile_direct.py) produit trois points d’entrée SIMD partageant la même mémoire. Ils traitent un, deux ou quatre canaux d’entrée à la fois pour les convolutions 1 × 1. Le module embarque aussi une variante facultative en SIMD relâché dans la section `tiny.fast`.

```sh
python -m engines.direct.compile_direct --adaptive --fast-math --out build/adaptive
```

Le [chargeur](../../runtime/tiny.mjs) vérifie la prise en charge de la variante facultative. Le [sélecteur](cpu-tuner.mjs) compare les prédictions, puis les temps médians de trois passages par variante. Il conserve le chemin de base si le gain ne dépasse pas 5 %. Ce choix se fait pendant l’échauffement et ne persiste pas entre deux courses.

WebGPU lit les poids contenus dans [adaptive.wasm](adaptive.wasm). Si vous modifiez leur disposition, vérifiez aussi le lecteur et le contrôle d’empreinte du moteur GPU.
