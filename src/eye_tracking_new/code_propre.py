import cv2
import mediapipe as mp
import time
import statistics
import numpy as np
from collections import deque

# ==============================================================================
#  PARAMÈTRES DU MOTEUR EYE TRACKER
# ==============================================================================
MODEL_PATH = 'face_landmarker.task'
SEUIL_CLIGNEMENT = 0.65

# Double filtrage : Médiane (étage 1) + Moyenne pondérée par récence (étage 2)
N_MEDIANE_X, N_MOYENNE_X = 5, 5
N_MEDIANE_Y, N_MOYENNE_Y = 5, 5

# Pondération œil directeur ("DROIT", "GAUCHE", ou "NON")
OEIL_DIRECTEUR = "DROIT"
P_OEIL_DIRECT = 0.80

# Marges autour du centre calibré et zone morte d'hystérésis
MARGE_X = 0.055
MARGE_Y_HAUT = 0.050
MARGE_Y_BAS = 0.030
HYSTERESIS = 0.008  # Empêche le clignotement sur les frontières


def moyenne_ponderee_recence(valeurs):
    """Calcule une moyenne donnant plus de poids aux valeurs les plus récentes (poids 1, 2, ..., n)."""
    n = len(valeurs)
    if n == 0:
        return 0.50
    poids = range(1, n + 1)
    return sum(v * p for v, p in zip(valeurs, poids)) / sum(poids)


class EyeTracker:
    def __init__(self, camera_id=0):
        self.dernier_resultat = None

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.LIVE_STREAM,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.7,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            result_callback=self._reception_resultat
        )

        self.landmarker = FaceLandmarker.create_from_options(options)
        self.cap = cv2.VideoCapture(camera_id)

        # Files de filtrage (Médiane puis Moyenne pondérée)
        self.hist_brut_x = deque(maxlen=N_MEDIANE_X)
        self.hist_moy_x = deque(maxlen=N_MOYENNE_X)
        self.hist_brut_y = deque(maxlen=N_MEDIANE_Y)
        self.hist_moy_y = deque(maxlen=N_MOYENNE_Y)

        # État interne du regard et mémoire d'hystérésis
        self.ratio_x_lisse = 0.50
        self.ratio_y_lisse = 0.50
        self.centre_x = 0.50
        self.centre_y = 0.50
        self.col_actuelle = 1    # 0 = Gauche, 1 = Centre, 2 = Droite
        self.ligne_actuelle = 1  # 0 = Haut, 1 = Centre, 2 = Bas

    def _reception_resultat(self, result, output_image, timestamp_ms):
        self.dernier_resultat = result

    def lire_regard(self):
        """
        Lit une image caméra, applique le filtre médian + moyenne pondérée et renvoie :
        (ratio_x_lisse, ratio_y_lisse, zone_1_a_9, visage_detecte)
        """
        success, frame = self.cap.read()
        if not success:
            return self.ratio_x_lisse, self.ratio_y_lisse, 0, False

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        self.landmarker.detect_async(mp_image, int(time.time() * 1000))

        visage_detecte = False

        if self.dernier_resultat and self.dernier_resultat.face_blendshapes:
            visage_detecte = True
            blendshapes = self.dernier_resultat.face_blendshapes[0]
            scores = {b.category_name: b.score for b in blendshapes}

            clignement = (scores['eyeBlinkLeft'] + scores['eyeBlinkRight']) / 2.0

            if clignement < SEUIL_CLIGNEMENT:
                if OEIL_DIRECTEUR == "DROIT":
                    p_d, p_g = P_OEIL_DIRECT, 1.0 - P_OEIL_DIRECT
                elif OEIL_DIRECTEUR == "GAUCHE":
                    p_g, p_d = P_OEIL_DIRECT, 1.0 - P_OEIL_DIRECT
                else:
                    p_d, p_g = 0.5, 0.5

                # 1. Axe Horizontal : Médiane (anti-sauts) puis Moyenne pondérée (réactivité)
                vers_gauche = p_g * scores['eyeLookOutLeft'] + p_d * scores['eyeLookInRight']
                vers_droite = p_g * scores['eyeLookInLeft'] + p_d * scores['eyeLookOutRight']
                ratio_inst_x = 0.50 + 0.50 * (vers_droite - vers_gauche)

                self.hist_brut_x.append(ratio_inst_x)
                self.hist_moy_x.append(statistics.median(self.hist_brut_x))
                self.ratio_x_lisse = moyenne_ponderee_recence(self.hist_moy_x)

                # 2. Axe Vertical : Médiane (anti-sauts) puis Moyenne pondérée (réactivité)
                vers_haut = p_g * scores['eyeLookUpLeft'] + p_d * scores['eyeLookUpRight']
                vers_bas = p_g * scores['eyeLookDownLeft'] + p_d * scores['eyeLookDownRight']
                ratio_inst_y = 0.50 + 0.50 * (vers_haut - vers_bas)

                self.hist_brut_y.append(ratio_inst_y)
                self.hist_moy_y.append(statistics.median(self.hist_brut_y))
                self.ratio_y_lisse = moyenne_ponderee_recence(self.hist_moy_y)

        zone = self._calculer_zone_hysteresis() if visage_detecte else 0
        return self.ratio_x_lisse, self.ratio_y_lisse, zone, visage_detecte

    def _calculer_zone_hysteresis(self):
        """Calcule la zone (1 à 9) avec hystérésis pour éviter tout clignotement."""
        seuil_g = self.centre_x - MARGE_X
        seuil_d = self.centre_x + MARGE_X
        seuil_h = self.centre_y + MARGE_Y_HAUT
        seuil_b = self.centre_y - MARGE_Y_BAS

        # --- Hystérésis Horizontale ---
        if self.col_actuelle == 0:
            if self.ratio_x_lisse > seuil_g + HYSTERESIS:
                self.col_actuelle = 1
        elif self.col_actuelle == 2:
            if self.ratio_x_lisse < seuil_d - HYSTERESIS:
                self.col_actuelle = 1
        else:
            if self.ratio_x_lisse < seuil_g - HYSTERESIS:
                self.col_actuelle = 0
            elif self.ratio_x_lisse > seuil_d + HYSTERESIS:
                self.col_actuelle = 2

        # --- Hystérésis Verticale ---
        if self.ligne_actuelle == 0:
            if self.ratio_y_lisse < seuil_h - HYSTERESIS:
                self.ligne_actuelle = 1
        elif self.ligne_actuelle == 2:
            if self.ratio_y_lisse > seuil_b + HYSTERESIS:
                self.ligne_actuelle = 1
        else:
            if self.ratio_y_lisse > seuil_h + HYSTERESIS:
                self.ligne_actuelle = 0
            elif self.ratio_y_lisse < seuil_b - HYSTERESIS:
                self.ligne_actuelle = 2

        return self.ligne_actuelle * 3 + self.col_actuelle + 1

    def fermer(self):
        self.cap.release()
        self.landmarker.close()


# ==============================================================================
#  MINI-INTERFACE DE TEST UNIQUEMENT (NE S'EXÉCUTE PAS QUAND IMPORTÉ)
# ==============================================================================
if __name__ == "__main__":
    tracker = EyeTracker()
    debut_calib = time.time()
    xs, ys = [], []
    calib_ok = False

    while True:
        rx, ry, zone, ok = tracker.lire_regard()
        toile = np.zeros((600, 900, 3), dtype=np.uint8)

        if not calib_ok:
            restant = max(0, int(4.0 - (time.time() - debut_calib)) + 1)
            if ok and (time.time() - debut_calib) > 1.0:
                xs.append(rx)
                ys.append(ry)
            cv2.circle(toile, (450, 300), 15, (0, 0, 255), -1)
            cv2.putText(toile, f"Fixez le point rouge ({restant}s)", (280, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if time.time() - debut_calib >= 4.0:
                if xs and ys:
                    tracker.centre_x = statistics.median(xs)
                    tracker.centre_y = statistics.median(ys)
                calib_ok = True
        else:
            # Dessin simple des 9 cases sans curseur mobile (pour ne pas attirer l'œil)
            for l in range(3):
                for c in range(3):
                    num = l * 3 + c + 1
                    x1, y1 = c * 300, l * 200
                    couleur = (40, 120, 40) if num == zone else (30, 30, 35)
                    cv2.rectangle(toile, (x1 + 5, y1 + 5), (x1 + 295, y1 + 195), couleur, -1)
                    cv2.putText(toile, f"Z{num}", (x1 + 125, y1 + 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        cv2.imshow("Test Ressenti EyeTracker ('q' pour quitter)", toile)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    tracker.fermer()
    cv2.destroyAllWindows()
