# -*- coding: utf-8 -*-
"""
Version allégée de OCR7SD : AUCUNE fenêtre, aucun clic, aucun trackbar.
Elle réutilise les fonctions de OCRauxiliar.py mais fige toute la
configuration en dur, puis imprime directement le résultat.

>>> À placer dans le dossier OCR7SD, à côté de OCRauxiliar.py et du dossier img/.
"""

import cv2
import numpy as np
import OCRauxiliar as ocraux

# Image à lire (change ce chemin pour tester une autre)
IMG_PATH  = "./img/img_1.png"
BASE_PATH = "./img/numeros_base.png"

# Les 6 coordonnées que tu avais cliquées :
#   1) coin inf. gauche 2) coin sup. gauche 3) coin sup. droit
#   4) coin inf. droit 5) bord chiffre 6) bord chiffre adjacent
c_t = [[235, 196],
       [237, 116],
       [322, 123],
       [317, 198],
       [273, 157],
       [283, 158]]

N = 2            # nombre de chiffres

# Réglages qui étaient faits via les trackbars (Brightness/Contrast + binarisation)
alpha  = 1.0     # contraste
beta   = 0       # luminosité
size   = 51      # taille du bloc adaptatif (DOIT être impair)
offset = 10      # offset C de la binarisation
FLIP_POLARITE = False   # passe à True si les chiffres sortent en négatif

SAUVER_DEBUG = True      # écrit debug_roieee.png et debug_roi_bin.png (sans fenêtre)

# ----------------------------------------------------------------------
# 2) PIPELINE
# ----------------------------------------------------------------------

fotoDif = cv2.imread(IMG_PATH, cv2.IMREAD_GRAYSCALE)
if fotoDif is None:
    raise SystemExit(f"Image introuvable : {IMG_PATH}")

# a) Redressement du ROI (warp perspective)
imROI = ocraux.cutROI(fotoDif, c_t, mostrar=False)

# b) Luminosité / contraste
imROIbc = np.clip(alpha * imROI.astype('float32') + beta, 0, 255).astype('uint8')

# c) Binarisation adaptative
imROI_bin = ocraux.binarizarUnaImagen(imROIbc, size=size, C=offset, mostrar=False)
if FLIP_POLARITE:
    imROI_bin = 255 - imROI_bin

if SAUVER_DEBUG:
    cv2.imwrite("debug_roieee.png", imROI)
    cv2.imwrite("debug_roi_bin.png", imROI_bin)
    print("[debug] images écrites : debug_roieee.png, debug_roi_bin.png")

# d) Segmentation des chiffres
digitos_bin = ocraux.setupROI(imROI_bin, N, c_t, mostrar=False)

# e) Base de référence, rescalée à la taille des chiffres
num_base = ocraux.CargarBaseReescalar(BASE_PATH, digitos_bin, mostrar=False)

# f) Comparaison (template matching pixel à pixel)
res_posibles, confianzas = ocraux.comparar(digitos_bin, num_base, mostrar=False)



lecture = res_posibles[:, -1]                       # chiffre le plus probable par position
conf    = (confianzas[:, -1] * 100).astype(int)     # écart au 2e choix (= confiance)

print("Chiffres lus :", "".join(str(int(d)) for d in lecture))
print("Confiance    :", list(conf))
print("Top 3 par position (du + au - probable) :")
print(res_posibles[:, ::-1][:, :3])