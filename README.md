<p align="center">
  <a href="https://inference.baptiste-avert.fr/"><img src="web/partage.png" width="640" alt="CPU vs GPU · Lancer une course Food-101"></a>
</p>

<h1 align="center">Food-101 · Quatre moteurs d’inférence</h1>
<p align="center">
  <a href="https://inference.baptiste-avert.fr/"><strong>Lancer la course</strong></a> ·
  <a href="https://github.com/ep0urtou/food101-tinynet">Télécharger les modèles</a> ·
  <a href="https://platflash.baptiste-avert.fr/">Essayer la caméra</a>
</p>

Sur votre appareil, quel moteur reconnaît une pizza le plus vite ? Les quatre partent avec la même photo et les mêmes poids de TinyNet-C. Le navigateur mesure leurs temps et construit le podium sur place. Vous pouvez aussi importer votre propre photo. Elle reste sur votre appareil.

## Les quatre moteurs

| Moteur | Calcul | Où regarder |
| --- | --- | --- |
| [C compilé en WASM](engines/c) | CPU · Clang compile les convolutions SIMD écrites en C. Cette version fournit les scores de référence. | [Kernels C](engines/c/kernels.c) |
| [WASM direct](engines/direct) | CPU · Python génère directement les instructions WebAssembly pour les dimensions de chaque couche. | [Émetteur binaire](engines/direct/wasm_binary.py) |
| [WASM adaptatif](engines/adaptive) | CPU · Le navigateur chronomètre plusieurs variantes SIMD et sélectionne celle qui convient à cet appareil. | [Sélection locale](engines/adaptive/cpu-tuner.mjs) |
| [WebGPU](engines/webgpu) | GPU · Des shaders WGSL traitent deux ou quatre pixels par calcul. Les couches intermédiaires restent sur le GPU. | [Shaders](engines/webgpu/gpu-kernels.mjs) |

Ces implémentations ciblent [l’export ultra-léger](model/ultra.onnx) de 704 642 octets. Les trois modules WASM contiennent chacun les mêmes 629 348 octets de paramètres réorganisés. WebGPU les lit dans le module adaptatif. Le [filtre commun](runtime/tiny.mjs) permet au modèle de répondre « Je ne sais pas » en plus des 101 plats.

## Essayer en local

Python 3.10+ suffit pour assembler les fichiers fournis. Le site fonctionne en local sans téléchargement supplémentaire.

```sh
git clone https://github.com/ep0urtou/food101-engines.git
cd food101-engines
python3 build.py
python3 -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Ouvrez [localhost:8080](http://127.0.0.1:8080/) dans un navigateur récent compatible avec WebAssembly SIMD. Cliquez sur **Lancer la course**. Si WebGPU est indisponible ou si ses prédictions divergent, seuls les trois moteurs CPU participent au classement. Un clic sur le nom d’un moteur dans le tableau ouvre ses sources.

## Lire les résultats

1. **Premier calcul** — initialisation du moteur et première prédiction, fichiers déjà en mémoire.
2. **Podium** — après échauffement, le [worker](web/bench.mjs) alterne l’ordre des moteurs pendant 20 tours. La plus petite médiane gagne. Deux temps identiques au centième de milliseconde partagent le même rang. Le tableau conserve aussi la quatrième place.
3. **Duel** — les deux pistes comparent le WASM adaptatif à WebGPU, ou au C compilé quand le GPU manque. Un écart inférieur à 5 % donne une égalité dans ce duel. Le WASM direct peut gagner le podium même s’il ne figure sur aucune piste.
4. **P90** — la 18ᵉ mesure sur 20, une fois les temps triés. Elle aide à repérer un moteur rapide en moyenne mais irrégulier.

Le chrono inclut le calcul et le retour des scores, y compris les transferts WebGPU. Le téléchargement, la préparation du carré RGB de 224 × 224 et l’affichage sont exclus. Ces latences sur photo ne donnent pas la cadence vidéo. Le navigateur, sa charge et la température de l’appareil influencent les résultats.

Le [contrôle de concordance](web/measure.mjs) exige la même première classe et la même décision de refus. Chaque score et la marge du filtre doivent rester à moins de 0,003 de la référence. Les comparaisons portent sur la photo de la course.

## Recompiler et tester

La recompilation a été vérifiée sous Linux avec Python 3.12, Node.js 22, Clang 18.1.3 et LLD 23.1.1. Le compilateur C cherche `wasm-ld` dans le PATH, puis dans la chaîne Rust. Une autre version de l’outil peut produire un binaire C différent.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python build.py --recompile
python -m unittest discover -s tests
node --test tests/measure.test.mjs
```

Le script compare chaque module régénéré dans `build/` à celui distribué, octet par octet. Les [empreintes SHA-256](SHA256SUMS) couvrent le modèle et les trois modules. Pour modifier un moteur, suivez le guide de son dossier. Les tests de navigateur utilisent Chrome installé sur la machine.

```sh
npm ci
npm run test:browser
# Sur un poste compatible WebGPU, y compris une perte de périphérique simulée
npm run test:gpu
```

[Apache 2.0](LICENSE) · [Origine du modèle et licences des ressources](NOTICE) · [Baptiste Avert](https://baptiste-avert.fr/)
