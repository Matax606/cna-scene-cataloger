#!/usr/bin/env bash
# Relance tout le projet d'un coup, dans le bon ordre.
#
#   conda activate ada               # ton environnement
#   caffeinate -i bash run_all.sh    # caffeinate : empêche le Mac de se mettre en veille pendant le calcul
#
# Tout s'affiche à l'écran ET est enregistré dans logs/run_<date>.log.
# Le script s'arrête à la première erreur (et dit laquelle).
# Les étapes déjà faites sont sautées quand c'est possible (images et features déjà extraites).
# Features utilisées : CLIP ViT-B-16, ResNet-50, basic (réglé dans les scripts eux-mêmes).
# Pour ne relancer qu'une partie : mettre 0 devant l'étape dans « Étapes à lancer ».

set -euo pipefail
cd "$(dirname "$0")"

# ---------- Réglages -----------------------------------------------------------------
PY=${PY:-python}
CLASSIFIERS="logreg mlp"                    # ajouter rf si tu veux le tableau complet (lent)
C_GRID="0.001 0.003 0.01 0.03 0.1"          # valeurs de C testées (0,01 était au bord de l'ancienne grille)

# ---------- Étapes à lancer (1 = oui, 0 = non) ---------------------------------------
RUN_FRAMES=1        # extract_frames.py      images des scènes (saute celles qui existent)
RUN_FEATURES=1      # extract_features.py    vecteurs CLIP, ResNet-50, basic
RUN_TRAIN_VIDEO=1   # train_classifiers.py   plis groupés par vidéo          -> results/
RUN_TRAIN_EMISSION=1 # train_classifiers_kfold.py  plis par émission       -> results_kfold_emission/
RUN_FRAMES_PLOT=1   # frames_vs_accuracy.py  mAP selon le nombre d'images   -> results/frames_vs_map.png
RUN_SAMPLING=1      # frames_sampling.py     façons de choisir les images   -> results/frames_sampling.png
RUN_SPLITS=1        # compare_splits.py      4 découpages avec barres d'erreur -> results_split/

# ---------- Journal ------------------------------------------------------------------
mkdir -p logs
LOG="logs/run_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1
START=$SECONDS
echo "Début : $(date '+%d.%m.%Y %H:%M')   journal : $LOG"
echo "Python : $(command -v "$PY")"

step() {   # step "nom" commande...
  local name="$1"; shift
  echo
  echo "════════════════════════════════════════════════════════════════════════"
  echo "▶ $name      ($(date +%H:%M))"
  echo "════════════════════════════════════════════════════════════════════════"
  local t0=$SECONDS
  if ! "$@"; then
    echo
    echo "✗ ARRÊT à l'étape « $name » : voir le message d'erreur juste au-dessus (aussi dans $LOG)."
    echo "  Les étapes précédentes sont terminées ; corrige puis relance (mettre 0 devant les étapes déjà faites)."
    exit 1
  fi
  echo "✓ $name terminé en $(( (SECONDS - t0) / 60 )) min $(( (SECONDS - t0) % 60 )) s"
}

# ---------- Pipeline -----------------------------------------------------------------
if [ "$RUN_FRAMES" = 1 ]; then step "1/7 Extraction des images" \
  $PY extract_frames.py --manifest processed/scenes_manifest.csv; fi

if [ "$RUN_FEATURES" = 1 ]; then step "2/7 Extraction des features" \
  $PY extract_features.py --workers 0; fi

if [ "$RUN_TRAIN_VIDEO" = 1 ]; then step "3/7 Classifieurs, plis par vidéo" \
  $PY train_classifiers.py --classifiers $CLASSIFIERS --c-grid $C_GRID; fi

if [ "$RUN_TRAIN_EMISSION" = 1 ]; then step "4/7 Classifieurs, plis par émission" \
  $PY train_classifiers_kfold.py --classifiers $CLASSIFIERS --c-grid $C_GRID; fi

# Les figures prennent le meilleur modèle logreg de results/metrics_summary.csv (étape 3)
if [ "$RUN_FRAMES_PLOT" = 1 ]; then step "5/7 Figure : nombre d'images par scène" \
  $PY frames_vs_accuracy.py --classifier logreg; fi

if [ "$RUN_SAMPLING" = 1 ]; then step "6/7 Figure : façons de choisir les images" \
  $PY frames_sampling.py --classifier logreg; fi

if [ "$RUN_SPLITS" = 1 ]; then step "7/7 Comparaison des découpages" \
  $PY compare_splits.py --classifiers logreg; fi

echo
echo "Tout est terminé en $(( (SECONDS - START) / 60 )) min.   Journal : $LOG"
echo "Résultats : results/  results_kfold_emission/  results_split/"
