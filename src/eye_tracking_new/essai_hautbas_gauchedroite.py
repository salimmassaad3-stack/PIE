import cv2
import mediapipe as mp
import time
import numpy as np
import math
from collections import deque
import matplotlib.pyplot as plt


# Importation des modules officiels de la nouvelle API MediaPipe Tasks
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = 'face_landmarker.task'
dernier_resultat = None

def reception_resultat(result: FaceLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global dernier_resultat
    dernier_resultat = result

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_faces=1,
    min_face_detection_confidence=0.6, #seuil de détection du visage
    min_face_presence_confidence=0.5,  # seuil de conservation du visage
    min_tracking_confidence=0.7,   #détection complète si sous le seuil, sinon suivi rapide des points
    output_face_blendshapes=True, # donne aussi la direction du regard à explorer
    output_facial_transformation_matrixes=False, #donne entre autre l'orientation de la tête à explorer
    result_callback=reception_resultat
)

# Indices des points d'interêt
PUPILLE_GAUCHE = 468
PUPILLE_DROITE = 473

COIN_EXT_GAUCHE = 33
COIN_INT_GAUCHE = 133
COIN_INT_DROITE = 362
COIN_EXT_DROITE = 263

PAIRES_PAUPIERES_GAUCHE = [(160, 144), (159, 145), (158, 153)] # couple de points paupière du haut paupière du bas 
PAIRES_PAUPIERES_DROITE = [(385, 380), (386, 374), (387, 373)]

# region PARAMETRES

SEUIL_ECART_MAX = 0.20      # seuil de différence entre la largeur des deux yeux (rotation de la tête)
SEUIL_CLIGNEMENT = 0.20    # ratio hauteur/largeur de l'oeil pour éviter les clignements


N_IMAGES_X = 15 # nombre d'images prises pour la moyenne sur x
historique_ratio_x = deque(maxlen=N_IMAGES_X)
MARGE_SEUIL_X = 0.04 # après calibration enlève la marge pour définir les zones

N_IMAGES_Y = 10
historique_ratio_y = deque(maxlen=N_IMAGES_Y)
MARGE_SEUIL_Y_HAUT = 0.03
MARGE_SEUIL_Y_BAS = 0.02

DUREE_CALIBRATION = 5.0

## tests
MODE_TEST = False   # True = lance l'évaluation sur 5 points | False = grille 9 zones normale
DUREE_PAR_CIBLE = 5.0       # Temps de fixation par cible (en secondes)
TEMPS_STABILISATION = 1.5   # Ignore les 1.5 premières secondes (temps que l'œil bouge)

CIBLES_TEST = [
    {"nom": "CENTRE", "pos": (450, 325), "couleur": (255, 255, 255)}, # Blanc
    {"nom": "HAUT",   "pos": (450, 70),  "couleur": (255, 100, 100)}, # Bleu clair
    {"nom": "BAS",    "pos": (450, 580), "couleur": (100, 100, 255)}, # Rouge clair
    {"nom": "GAUCHE", "pos": (80,  325), "couleur": (100, 255, 100)}, # Vert
    {"nom": "DROITE", "pos": (820, 325), "couleur": (0, 215, 255)}    # Jaune
]


#endregion

def calcul_distance(pt1, pt2): # distance euclidienne entre 2 points
    return math.hypot(pt2[0][0] - pt1[0][0], pt2[0][1] - pt1[0][1])

#Interface faite par IA 
def creer_interface_9_zones(rx, ry, seuil_g, seuil_d, seuil_b, seuil_h, dir_h, dir_v, zone_active):
    largeur_fenetre, hauteur_fenetre = 900,650
    toile = np.zeros((hauteur_fenetre, largeur_fenetre, 3), dtype=np.uint8)

    marge_x, marge_y = 60, 70
    w_utile = largeur_fenetre - 2 * marge_x
    h_utile = hauteur_fenetre - 2 * marge_y

    # Bornes d'affichage des axes
    min_x, max_x = 0.30, 0.70
    min_y, max_y = 0.10, 0.50

    def vers_x(val):
        val_b = max(min_x, min(max_x, val))
        return int(marge_x + ((val_b - min_x) / (max_x - min_x)) * w_utile)

    def vers_y(val):
        val_b = max(min_y, min(max_y, val))
        return int((hauteur_fenetre - marge_y) - ((val_b - min_y) / (max_y - min_y)) * h_utile)

    # Coordonnées des 4 lignes de seuils
    x_g = vers_x(seuil_g)
    x_d = vers_x(seuil_d)
    y_h = vers_y(seuil_h)
    y_b = vers_y(seuil_b)

    # Découpage des colonnes et lignes
    cols_x = [(marge_x, x_g), (x_g, x_d), (x_d, largeur_fenetre - marge_x)]
    lignes_y = [(marge_y, y_h), (y_h, y_b), (y_b, hauteur_fenetre - marge_y)]

    # 1. Dessin des 9 cases
    for ligne in range(3):
        for col in range(3):
            num_zone = ligne * 3 + col + 1
            x1, x2 = cols_x[col]
            y1, y2 = lignes_y[ligne]

            if num_zone == zone_active:
                cv2.rectangle(toile, (x1, y1), (x2, y2), (40, 110, 40), -1)
                couleur_txt = (150, 255, 150)
            else:
                cv2.rectangle(toile, (x1, y1), (x2, y2), (30, 30, 35), -1)
                couleur_txt = (150, 150, 150)

            cv2.rectangle(toile, (x1, y1), (x2, y2), (120, 120, 120), 1)
            cv2.putText(toile, f"Z{num_zone}", ((x1 + x2) // 2 - 20, (y1 + y2) // 2 + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur_txt, 2)

    # 2. Lignes de seuils colorées
    cv2.line(toile, (x_g, marge_y), (x_g, hauteur_fenetre - marge_y), (0, 165, 255), 2)
    cv2.line(toile, (x_d, marge_y), (x_d, hauteur_fenetre - marge_y), (255, 100, 0), 2)
    cv2.line(toile, (marge_x, y_h), (largeur_fenetre - marge_x, y_h), (255, 100, 0), 2)
    cv2.line(toile, (marge_x, y_b), (largeur_fenetre - marge_x, y_b), (0, 165, 255), 2)

    # 3. Point curseur 2D (Ratio X, Ratio Y)
    cx = vers_x(rx)
    cy = vers_y(ry)
    cv2.circle(toile, (cx, cy), 12, (0, 255, 255), -1)
    cv2.circle(toile, (cx, cy), 12, (255, 255, 255), 2)

    # 4. Bandeau d'informations
    texte_haut = f"Zone : Z{zone_active} ({dir_v} - {dir_h}) | X:{rx:.3f} Y:{ry:.3f}"
    cv2.putText(toile, texte_haut, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(toile, "Appuyez sur 'q' pour quitter", (20, hauteur_fenetre - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    return toile

def afficher_plots_matplotlib(mesures):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Évaluation en pixels de la fenêtre (900x650) : Mesures vs Vraies Cibles", fontsize=14, fontweight='bold')
    axes = axes.flatten()

    couleurs_mpl = {
        "CENTRE": "black",
        "HAUT":   "blue",
        "BAS":    "red",
        "GAUCHE": "green",
        "DROITE": "orange"
    }

    # 1. Récupération des vraies coordonnées pixels de chaque cible dans la fenêtre
    vraies_cibles_px = {c["nom"]: c["pos"] for c in CIBLES_TEST}

    # 2. Calibration de la projection (Ratios -> Pixels fenêtre) à partir des mesures réelles
    # On associe la moyenne mesurée au CENTRE -> (450, 325), GAUCHE -> 80, DROITE -> 820, HAUT -> 70, BAS -> 580
    def moy_axe(nom, idx):
        pts = mesures[nom]
        return np.mean([p[idx] for p in pts]) if len(pts) > 0 else (0.50 if idx == 0 else 0.28)

    rx_g, rx_d = moy_axe("GAUCHE", 0), moy_axe("DROITE", 0)
    ry_h, ry_b = moy_axe("HAUT", 1),   moy_axe("BAS", 1)

    # Évite la division par zéro si les mesures sont identiques
    span_x = (rx_d - rx_g) if abs(rx_d - rx_g) > 1e-4 else 0.10
    span_y = (ry_h - ry_b) if abs(ry_h - ry_b) > 1e-4 else 0.08

    def ratio_vers_fenetre_px(rx, ry):
        # Projection linéaire entre GAUCHE (80 px) et DROITE (820 px)
        px = 80 + ((rx - rx_g) / span_x) * (820 - 80)
        # Projection linéaire entre HAUT (70 px) et BAS (580 px)
        py = 580 - ((ry - ry_b) / span_y) * (580 - 70)
        return px, py

    print("\n--- RÉSULTATS EN PIXELS DE LA FENÊTRE (900x650) ---")

    # 3. Un plot individuel par cible avec les vraies coordonnées pixels
    for i, cible in enumerate(CIBLES_TEST):
        nom = cible["nom"]
        ax = axes[i]
        vrai_x, vrai_y = vraies_cibles_px[nom]
        pts_ratios = mesures[nom]

        if len(pts_ratios) > 2:
            # Conversion de chaque ratio mesuré en pixels de la fenêtre
            pts_px = np.array([ratio_vers_fenetre_px(rx, ry) for rx, ry in pts_ratios])
            x_px, y_px = pts_px[:, 0], pts_px[:, 1]

            moy_x, moy_y = np.mean(x_px), np.mean(y_px)
            std_x, std_y = np.std(x_px), np.std(y_px)
            erreur_px = math.hypot(moy_x - vrai_x, moy_y - vrai_y)

            # Nuage de points, moyenne et VRAIE cible fixée à l'écran
            ax.scatter(x_px, y_px, color=couleurs_mpl[nom], alpha=0.55, label="Points détectés")
            ax.scatter([moy_x], [moy_y], color="black", marker="X", s=90, label="Moyenne détectée")
            ax.scatter([vrai_x], [vrai_y], color="red", marker="*", s=200, zorder=5, label=f"Vrai point ({vrai_x}, {vrai_y})")

            ax.plot([vrai_x, moy_x], [vrai_y, moy_y], color="red", linestyle=":", linewidth=1.5)

            ax.set_title(f"{nom} | Erreur: {erreur_px:.1f} px\nDispersion: Std X={std_x:.1f}px, Std Y={std_y:.1f}px", fontsize=9.5)
            ax.set_xlabel("X fenêtre (pixels)")
            ax.set_ylabel("Y fenêtre (pixels)")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=7.5)

            # Cadrage +/- 150 pixels autour du vrai point (Y inversé comme dans OpenCV : 0 en haut)
            ax.set_xlim(vrai_x - 150, vrai_x + 150)
            ax.set_ylim(vrai_y + 150, vrai_y - 150)

            print(f"{nom:6s} | Vrai: ({vrai_x:3d}, {vrai_y:3d}) | Moy: ({moy_x:5.1f}, {moy_y:5.1f}) | Erreur: {erreur_px:5.1f} px | Std: ({std_x:4.1f}, {std_y:4.1f}) px")

    # 4. Le 6ème plot : La fenêtre complète 900x650 avec les 5 vraies cibles et tous les nuages
    ax_global = axes[5]
    for cible in CIBLES_TEST:
        nom = cible["nom"]
        vx, vy = vraies_cibles_px[nom]
        pts_ratios = mesures[nom]
        if len(pts_ratios) > 2:
            pts_px = np.array([ratio_vers_fenetre_px(rx, ry) for rx, ry in pts_ratios])
            ax_global.scatter(pts_px[:, 0], pts_px[:, 1], color=couleurs_mpl[nom], alpha=0.5, label=nom)
            ax_global.scatter([vx], [vy], color="red", marker="*", s=140, zorder=5)

    ax_global.set_title("Vue globale de la fenêtre (900x650)", fontsize=10, fontweight='bold')
    ax_global.set_xlabel("X (0 à 900 px)")
    ax_global.set_ylabel("Y (0 à 650 px)")
    ax_global.set_xlim(0, 900)
    ax_global.set_ylim(650, 0)  # Repère écran OpenCV (0 en haut, 650 en bas)
    ax_global.grid(True, linestyle="--", alpha=0.5)
    ax_global.legend(fontsize=8)

    plt.tight_layout()
    plt.show()




cap = cv2.VideoCapture(0)

with FaceLandmarker.create_from_options(options) as landmarker:
    print("Interface 9 zones activee. Appuyez sur 'q' pour quitter.")

    temps_debut_calib = time.time()
    mesures_calib_x = []
    mesures_calib_y = []
    calibration_terminee = False

    ratio_x_lisse = 0.50 # Initialisation des valeurs pour pas que ca plante avant que mediapipe ne détecte vraiment le visage
    ratio_y_lisse = 0.28

    dir_h = "CENTRE"
    dir_v = "CENTRE"
    zone_active = 5

    index_cible_test = 0
    debut_cible_test = time.time()
    mesures_test = {c["nom"]: [] for c in CIBLES_TEST}
    test_termine = False


    


    while cap.isOpened(): # tant que on recoit une image
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1) #effet miroir !!
        h, w, _ = frame.shape # récupération de l'image car mediapipe normalise les positions (calcul des distances en pixels)

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        landmarker.detect_async(mp_image, int(time.time() * 1000))

        visage_detecte = False

        if dernier_resultat and dernier_resultat.face_landmarks:
            liste_visages = dernier_resultat.face_landmarks[0]

            if len(liste_visages) >= 478:
                visage_detecte = True

                def obtenir_pts(indices):
                    return np.array([(int(liste_visages[idx].x * w), int(liste_visages[idx].y * h)) for idx in indices], dtype=np.int32) # donne la position des points en picels 

            
                largeur_g = calcul_distance(obtenir_pts([COIN_EXT_GAUCHE]), obtenir_pts([COIN_INT_GAUCHE]))
                largeur_d = calcul_distance(obtenir_pts([COIN_INT_DROITE]), obtenir_pts([COIN_EXT_DROITE]))

                largeur_max = max(largeur_g, largeur_d)
                largeur_min = min(largeur_g, largeur_d)
                ecart_relatif = (largeur_max - largeur_min) / largeur_max if largeur_max > 0 else 0

                if ecart_relatif <= SEUIL_ECART_MAX:
                    oeil_g_valide = True
                    oeil_d_valide = True
                else:
                    oeil_g_valide = largeur_g > largeur_d # on prend l'oeil le plus large donc face à la caméra
                    oeil_d_valide = not oeil_g_valide

                
                ratios_x = []
                if oeil_g_valide and largeur_g > 0:
                    dist_iris_g = calcul_distance(obtenir_pts([COIN_EXT_GAUCHE]), obtenir_pts([PUPILLE_GAUCHE]))
                    ratios_x.append(dist_iris_g / largeur_g)

                if oeil_d_valide and largeur_d > 0:
                    dist_iris_d = calcul_distance(obtenir_pts([COIN_INT_DROITE]), obtenir_pts([PUPILLE_DROITE]))
                    ratios_x.append(dist_iris_d / largeur_d)

                if ratios_x:
                    ratio_inst_x = sum(ratios_x) / len(ratios_x) #moyenne des distances entre coin gauche et pupille 
                    historique_ratio_x.append(ratio_inst_x)
                    ratio_x_lisse = sum(historique_ratio_x) / len(historique_ratio_x) #moyenne des distances sur plusieurs images

                # calcul y idem x
                ratios_y = []
                if oeil_g_valide and largeur_g > 0:
                    distances_g = [calcul_distance(obtenir_pts([h_idx]), obtenir_pts([b_idx])) for h_idx, b_idx in PAIRES_PAUPIERES_GAUCHE]
                    ratio_g = max(distances_g) / largeur_g #on prend la distance max entre le spaupières
                    if ratio_g > SEUIL_CLIGNEMENT:
                        ratios_y.append(ratio_g)

                if oeil_d_valide and largeur_d > 0:
                    distances_d = [calcul_distance(obtenir_pts([h_idx]), obtenir_pts([b_idx])) for h_idx, b_idx in PAIRES_PAUPIERES_DROITE]
                    ratio_d = max(distances_d) / largeur_d
                    if ratio_d > SEUIL_CLIGNEMENT:
                        ratios_y.append(ratio_d)

                if ratios_y:
                    ratio_inst_y = sum(ratios_y) / len(ratios_y)
                    historique_ratio_y.append(ratio_inst_y)
                    ratio_y_lisse = sum(historique_ratio_y) / len(historique_ratio_y)

    
               # --- MODE TEST DE DISPERSION (5 CIBLES) ---
        if MODE_TEST:
            if not test_termine:
                cible = CIBLES_TEST[index_cible_test]
                t_cible = time.time() - debut_cible_test
                restant = max(0, int(DUREE_PAR_CIBLE - t_cible) + 1)

                toile_test = np.zeros((650, 900, 3), dtype=np.uint8)
                cv2.circle(toile_test, cible["pos"], 20, cible["couleur"], 2)
                cv2.circle(toile_test, cible["pos"], 6, (0, 0, 255), -1)

                if t_cible >= TEMPS_STABILISATION and visage_detecte:
                    mesures_test[cible["nom"]].append((ratio_x_lisse, ratio_y_lisse))
                    statut = "ENREGISTREMENT..."
                else:
                    statut = "Fixez la cible..."

                cv2.putText(toile_test, f"Test {index_cible_test + 1}/5 : {cible['nom']} ({restant}s)",
                            (280, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(toile_test, statut, (340, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cible["couleur"], 2)
                cv2.imshow('Suivi du Regard - 9 Zones', toile_test)

                if t_cible >= DUREE_PAR_CIBLE:
                    index_cible_test += 1
                    debut_cible_test = time.time()
                    if index_cible_test >= len(CIBLES_TEST):
                        break  # Sort de la boucle caméra pour afficher Matplotlib

            else:
                cv2.imshow('Suivi du Regard - 9 Zones', image_bilan)

        # --- MODE NORMAL (CALIBRATION + GRILLE 9 ZONES) ---
        else:
            temps_ecoule = time.time() - temps_debut_calib

            if not calibration_terminee:
                secondes_restantes = max(0, int(DUREE_CALIBRATION - temps_ecoule) + 1)

                if temps_ecoule > 2.0 and visage_detecte:
                    mesures_calib_x.append(ratio_x_lisse)
                    mesures_calib_y.append(ratio_y_lisse)

                if temps_ecoule >= DUREE_CALIBRATION:
                    centre_x = sum(mesures_calib_x) / len(mesures_calib_x) if mesures_calib_x else 0.50
                    centre_y = sum(mesures_calib_y) / len(mesures_calib_y) if mesures_calib_y else 0.28

                    SEUIL_GAUCHE = centre_x - MARGE_SEUIL_X
                    SEUIL_DROITE = centre_x + MARGE_SEUIL_X
                    SEUIL_BAS = centre_y - MARGE_SEUIL_Y_BAS 
                    SEUIL_HAUT = centre_y + MARGE_SEUIL_Y_HAUT
                    calibration_terminee = True

                toile_calib = np.zeros((650, 900, 3), dtype=np.uint8)
                cv2.circle(toile_calib, (450, 325), 16, (0, 0, 255), -1)
                cv2.putText(toile_calib, f"Fixez le point rouge au centre : {secondes_restantes}s", (200, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                cv2.imshow('Suivi du Regard - 9 Zones', toile_calib)

            else:
                if not visage_detecte:
                    dir_h, dir_v = "PERDU", "VISAGE"
                    zone_active = 0
                else:
                    if ratio_x_lisse < SEUIL_GAUCHE:
                        col, dir_h = 0, "GAUCHE"
                    elif ratio_x_lisse > SEUIL_DROITE:
                        col, dir_h = 2, "DROITE"
                    else:
                        col, dir_h = 1, "CENTRE"

                    if ratio_y_lisse > SEUIL_HAUT:
                        ligne, dir_v = 0, "HAUT"
                    elif ratio_y_lisse < SEUIL_BAS:
                        ligne, dir_v = 2, "BAS"
                    else:
                        ligne, dir_v = 1, "CENTRE"

                    zone_active = ligne * 3 + col + 1

                image_graphe = creer_interface_9_zones(ratio_x_lisse, ratio_y_lisse, SEUIL_GAUCHE, SEUIL_DROITE, SEUIL_BAS, SEUIL_HAUT, dir_h, dir_v, zone_active)
                cv2.imshow('Suivi du Regard - 9 Zones', image_graphe)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

if MODE_TEST:
    afficher_plots_matplotlib(mesures_test)
else : 
    print("on est pas en test")
