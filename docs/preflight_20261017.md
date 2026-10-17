# Preflight — 2026-10-17

Revue avant le premier entraînement LoRA (Qwen3-4B-Instruct-2507-4bit, données `data/train/20261017-174314`).
Réglages retenus : [`data-gen/lora_v1.json`](../data-gen/lora_v1.json).

```
uv run python -m mlx_lm lora --config data-gen/lora_v1.json
```

## 1. Les deux crashs du Mac

Deux workflows de revue ont fait geler le Mac (redémarrage forcé).

- **Cause :** des agents lançaient des mini-entraînements MLX **en parallèle**. Un seul run à batch 8 sans grad-checkpoint prend ~15 Go ; avec un 2e process sur 24 Go → swap → gel.
- **Règles appliquées ensuite (et à garder) :**
  - 1 seul process MLX à la fois, jamais en parallèle ;
  - vérifier avant chaque run : `ps -eo pid,command | grep -E 'mlx|\.venv/bin/python'` vide et `sysctl vm.swapusage` à ~0 ;
  - batch ≤ 4 **avec** `--grad-checkpoint` ;
  - pas de commande `timeout` sur macOS → `perl -e 'alarm 600; exec @ARGV' -- <cmd>`.

## 2. Vérif « mesures faussées par les autres process MLX » — réfutée

Re-mesure sur Mac vide, 20 itérations, batch 4, grad-checkpoint, 16 couches, lr 1e-4, seq 512 :

| | Relecteur (Mac occupé) | Mac vide |
|---|---|---|
| s / itération | 1,73 | ~1,67–1,72 |
| tokens / s | ~500 | ~494 |
| mémoire max | 4,1 Go | 4,1 Go (4,4 au pic) |
| swap | — | 0 Mo |

- Les chiffres du relecteur étaient bons pour cette config.
- Batch 4 + grad-checkpoint ≈ 4 Go : peut tourner à côté du viewer ou d'une évaluation.
- Le vrai danger était le batch 8 (non re-testé, interdit).

## 3. Vérif « réglages recommandés » — confirmée

3 mini-runs, un par un, 20 itérations, batch 4, grad-checkpoint, validation complète (`--val-batches -1`), swap 0 :

| Config | val @0 | val @10 | val @20 | s / it | mémoire max |
|---|---|---|---|---|---|
| **16 couches, lr 1e-4** (retenu) | 2,357 | 0,791 | 0,673 | 1,72 | 4,11 Go (4,41) |
| 36 couches, lr 1e-4 | 2,357 | 0,728 | 0,625 | 2,70 | 4,36 Go (4,68) |
| 16 couches, lr 2e-4 | 2,357 | **3,989** (remonte) | 0,840 | 1,70 | 4,11 Go (4,41) |

- **lr 1e-4 confirmé.** lr 2e-4 est instable. (Mesure plus ancienne, sur Mac occupé : lr 1e-5 apprend ~2× plus lentement.)
- **36 couches** : ~7 % de loss en moins pour 1,6× le temps. Option pour une v2.
- **max_seq_length 512 suffit** : plus longue séquence = 409 tokens (train), 350 (valid), 353 (test).
- **Durée attendue** : 500 it × 1,72 s ≈ 14,3 min + 11 évaluations ≈ 1,8 min → **~16 min**. 500 it × 4 = 2000 exemples ≈ 2,1 epochs.
- **Toutes les options existent** dans mlx-lm 0.32.0 (`lora.py:88-218`). LoRA : rank 8, scale 20.
- Attention : les anciennes valeurs de val loss (2,614 → 0,650) étaient sur une validation partielle, pas comparables.

## 4. Comment marche le streaming (code actuel)

Le modèle complète **une ligne par mot** :

```
<scene>
+ buoy1: sphere r=0.5 color=orange
</scene>
| another -> <wait>
| buoy -> + buoy2: copy of=buoy1
| it -> buoy2.at=near(buoy1)
| smaller -> buoy2.scale=0.8 ; commit buoy2
```

Chaîne live :

```
micro → Chrome SpeechRecognition (viewer/app.js:363), mots « stables » seulement
      → POST /api/feed {"word": ...}  (data-gen/live_server.py)
      → StreamModel.feed (data-gen/stream_model.py:22)
          ajoute "| mot ->", génère jusqu'au retour à la ligne, garde la réponse
      → {"edits": [...]} → viewer/interpreter.js → three.js (fantôme → solide au commit)
```

- Un mot = un aller-retour, **~0,26–0,32 s / mot** sur Mac vide (modèle de base). Les 1–4 s vus avant venaient du swap et des autres entraînements.
- Évaluer les 150 exemples de test (2549 mots) ≈ 11–14 min.

## 5. Problèmes de streaming confirmés (pas encore corrigés)

| Problème | Détail |
|---|---|
| Ligne qui part en vrille | `feed()` ne s'arrête qu'au `\n` : jusqu'à 160 tokens (7–13 s) et le texte raté reste dans le contexte. Fix proposé : `max_tokens=128`, et si pas de `\n` → `<wait>`. |
| Format recopié ≠ entraînement | La réponse est re-stockée sans l'espace après `->`. Fix : stocker la ligne canonique. |
| Pas de cache KV | Tout le texte est relu à chaque mot. Acceptable pour l'instant, cache possible plus tard. |
| Commit sur le dernier mot | 1006/1023 exemples : le modèle doit deviner la fin de phrase. |
| Micro ≠ données | Données avec ponctuation (990 virgules isolées) et majuscules ; Chrome n'en renvoie pas pareil. Fix proposé : minuscules sans ponctuation dans `make_streaming.py`. |
| Loss sur tous les tokens | Seuls ~17 % des tokens de loss sont des éditions. La val loss est donc un signal faible ; juger avec `data-gen/evaluate.py`. |

## 6. Décisions ouvertes (à Théo)

- [ ] Commit en fin de phrase : ajouter un pseudo-mot `<end>` (option A) ou autre ?
- [ ] Normaliser ponctuation / majuscules avant d'entraîner (→ regénérer le split) ?
- [ ] Loss sur tous les tokens : accepter pour v1, ou entraîner seulement sur les réponses (pas possible avec une option CLI de mlx-lm) ?
- [ ] v1 à 16 couches, puis 36 couches si la qualité manque ?

## 7. Autres constats confirmés (workflow 1, non détaillés ici)

- Live : caméra jamais cadrée sur la scène live ; compteur `live.sent` désynchronisé avec le micro ; `renderLive()` après `await` ; `select()/refresh()` actifs en live ; la racine du projet est servie (dont `data-gen/` et le fichier de clé API).
- Interpréteur : placer/déplacer le template après un repeat ; `rep.base` périmé après mirror ; changement de taille du template ; `rep.color=` ne colore pas l'original ; template partagé par deux repeats ; `at=` sur un repeat ancre le 1er élément.
- Plan : `live_server.py` sur le port 8765 ; comparaison exacte du texte sous-estime les bonnes réponses ; phrases live hors distribution ; pas de baseline à battre.
- Entraînement : `load()` ne lit que `adapters.safetensors` (choisir le meilleur checkpoint à la main).

Les logs des runs étaient dans des scratchpads temporaires, effacés depuis.
