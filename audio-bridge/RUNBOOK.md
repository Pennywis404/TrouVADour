# RUNBOOK : de l'audio à « Qwen entend » (C3 → C4)

Tout se lance depuis la racine du projet (`voice-cad/`). Ordinateur **ouvert et branché**.
Chaque script peut être relancé : il reprend là où il s'est arrêté.

## État au 2026-10-19

- Audio ElevenLabs v3 : **2 180 phrases**, 25 voix anglaises, `data/audio/eleven_v3/` (443 Mo).
  Coût total : 72 002 crédits utilisés sur 244 189.
- Trames déjà calculées : 155 sur 2 180 (tests).
- C4 testé en petit (20 pas) : la loss descend (6,47 → 6,05).
- C4 vérifié par surapprentissage (8 phrases, 150 pas, lr 1e-3) : **WER 0 %** sur ces 8 phrases dès le pas 50 → l'alignement entrée/cible, le masque et le décodage sont justes. Vitesse mesurée : ~1,4 s par pas (batch 8).

## Étape 0 : avant de lancer, écris ta question et ta prédiction

> Question : « Est-ce que Qwen arrive à transcrire l'audio à travers le projector ? »
> Si WER valid < ~30 % → Qwen entend, on passe au Stage 2. Sinon → on lit les erreurs avant de changer quoi que ce soit.
> Ma prédiction de WER finale : ____ %

## Étape 1 : rattacher chaque audio à train / valid / test (quelques secondes)

```
.venv/bin/python audio-bridge/splits.py
```
Attendu : `('test', True): 150, ('train', True): 1897, ('valid', True): 50, ('unused', True): 83`.

## Étape 2 : C3, trames de l'encodeur (local, gratuit ; durée non mesurée, quelques dizaines de min max)

```
cd encoder-test && PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i uv run python ../audio-bridge/c3_frames.py; cd ..
```
Attendu à la fin : `2025/2025` (les 155 déjà faites sont sautées).
Contrôle : `wc -l data/audio/eleven_v3_frames/index.jsonl` doit donner **2180**.

## Étape 3 : C4, test rapide (~1 min)

```
.venv/bin/python audio-bridge/c4_hear.py --steps 20 --eval-n 5 --out /tmp/hear_smoke
```
Attendu : `train 1897 | valid 50`, la valid loss qui baisse un peu. La transcription est encore du charabia (normal).

Vérif optionnelle (~3 min) : `.venv/bin/python audio-bridge/c4_hear.py --overfit 8 --steps 150 --eval-every 50 --eval-n 8 --lr 1e-3 --out /tmp/hear_overfit` → doit finir à WER 0 %.

## Étape 4 : C4, le vrai entraînement (~712 pas × ~1,4 s ≈ 17 min, + les évals ≈ 20–30 min)

```
caffeinate -i .venv/bin/python audio-bridge/c4_hear.py
```
Par défaut : 3 époques, batch 8, lr 5e-4, éval toutes les 100 étapes (WER sur 10 phrases),
WER finale sur les 49 premières phrases du valid.
Sorties : `adapters/projector-hear/` → `projector.safetensors` (meilleure valid loss), `config.json`, `log.txt`.

## Étape 5 : lire le résultat

```
cat adapters/projector-hear/log.txt
```
Ce qu'il faut regarder, dans cet ordre :
1. **train loss** : elle doit descendre nettement sous la valeur du début (~6,5).
2. **valid loss** : si elle remonte alors que la train loss baisse → surapprentissage (le fichier gardé est le meilleur point).
3. **WER** sur le valid, et les exemples « said → heard » en bas du log : quelles erreurs ? chiffres ? « um » ? mots rares ?
4. Compare à ta prédiction de l'étape 0. Écris la conclusion dans `docs/JOURNAL.md`.

## Si ça plante

| Message | Quoi faire |
|---|---|
| `No such file ... splits.json` | relancer l'étape 1 |
| `train 0` ou très peu | les trames ne sont pas faites : étape 2 |
| mémoire (`[METAL] ... out of memory`) | relancer avec `--batch 4` |
| la loss reste ~6,5 après 200 pas | relancer avec `--lr 1e-3` (et noter le changement dans le journal) |

## Schéma

```
data/audio/eleven_v3/*.wav ──(C3, FastConformer 480 ms, MPS)──► data/audio/eleven_v3_frames/*.npy
                                                                       │
splits.json (train 1897 · valid 50 · test 150)                         │
                                                                       ▼
"<audio>" + projector(trames) + "</audio>\n" ──► Qwen3-4B GELÉ ──► transcription
             ▲ seul le projector apprend (9,2 M param)                  │
             └─────────────── loss sur la transcription ◄───────────────┘
```

---

# Stage 2 (C5) : audio → `<wait>` / éditions

Fait : `projector-hear` entraîné (WER valid 3,8 %). Découpage vérifié (`c5_data.py` : 2 097 exemples, 0 erreur).
Vérif surapprentissage (8 exemples, 150 pas) : **100 % des réponses mot par mot justes** ; l'adaptateur se recharge avec `mlx_lm.load`.
Vitesse mesurée : ~1,45 s par pas (batch 4).

## C5c : le vrai entraînement (~950 pas × 1,45 s ≈ 23 min + évals, estimation 30–40 min)

Prédiction à écrire avant : edit recall sur le valid = ____ %  (repère : la v0.1 texte retrouve ~31 % des éditions au texte exact)

```
cd audio-bridge && caffeinate -i ../.venv/bin/python c5_build.py; cd ..
```
Suivi en direct : `uv run python data-gen/watch.py` (W&B) ou `tail -f adapters/audio-build/log.txt`.
Sorties : `adapters/audio-build/` (LoRA `adapters.safetensors` + `adapter_config.json`, `projector.safetensors`, `log.txt`).

À lire dans le log : valid loss, **word acc** (réponses justes mot par mot), **edit recall** (éditions retrouvées
au texte exact, au bon mot), exact (exemples entièrement justes), et l'exemple mot par mot en bas.

---

# Démo live à la voix

Le serveur audio tourne peut-être déjà (`pgrep -f live_server_audio.py`). Sinon, terminal 1 :
```
.venv/bin/python audio-bridge/live_server_audio.py
```
1. Ouvre http://127.0.0.1:8765/viewer/ et clique **● live** (« audio model ready » doit s'afficher).
2. Terminal 2 :
```
cd encoder-test && PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python ../audio-bridge/live_mic.py
```
3. Parle en anglais. Les mots et les éditions s'affichent dans le terminal 2 et la scène se construit dans le viewer.
4. Nouvelle phrase / nouvelle scène : re-clique **● live** deux fois (off/on) → la scène et le contexte du modèle repartent de zéro,
   et relance `live_mic.py` (Ctrl+C puis la même commande).

Test sans micro (rejoue un audio du test) : `... live_mic.py ../data/audio/eleven_v3/0175db35692d8eae.wav`
(scène de départ : les 3 boîtes jaunes de l'exemple 34 ; choisir « start from this example's scene » sur l'exemple 34 du dataset « Test set · gold »).

Limites connues : les fins de mots viennent du CTC (« um » souvent non écrit → son audio part avec le mot suivant) ;
le modèle n'a entendu que des voix ElevenLabs ; ~1 objet sur 4-5 juste (F1 22 %).
