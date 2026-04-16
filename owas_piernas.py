# owas_piernas.py - Analisis OWAS de piernas en tiempo real
import cv2
import math
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# ----------------- Utilidades geométricas -----------------
def angle_3pts(a, b, c):
    """
    Calcula el ángulo formado por tres puntos (a, b, c) donde 'b' es el vértice.
    
    Args:
        a: Primer punto (ej: cadera)
        b: Punto vértice (ej: rodilla)
        c: Segundo punto (ej: tobillo)
    
    Returns:
        Ángulo en grados (0-180°)
    """
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    ba, bc = a - b, c - b
    den = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-9
    x = float(np.dot(ba, bc) / den)
    x = max(-1.0, min(1.0, x))
    return math.degrees(math.acos(x))

def knee_angle(hip, knee, ankle):
    """
    Calcula el ángulo de la rodilla usando tres puntos.
    
    Args:
        hip: Coordenadas de la cadera (x, y)
        knee: Coordenadas de la rodilla (x, y) - vértice del ángulo
        ankle: Coordenadas del tobillo (x, y)
    
    Returns:
        Ángulo de la rodilla en grados (0-180°)
        - ~180° = pierna extendida/recta
        - ~90° = pierna flexionada 90 grados
        - < 90° = pierna muy flexionada o sentado
    """
    return angle_3pts(hip, knee, ankle)

def put_text(im, txt, org, s=0.6, col=(255, 255, 255)):
    """
    Función auxiliar para dibujar texto en una imagen OpenCV.
    
    Args:
        im: Imagen donde dibujar (frame)
        txt: Texto a mostrar
        org: Posición (x, y) donde colocar el texto
        s: Escala del texto (default: 0.6)
        col: Color en formato BGR (default: blanco)
    """
    cv2.putText(im, txt, org, cv2.FONT_HERSHEY_SIMPLEX, s, col, 2, cv2.LINE_AA)

# ----------------- Extracción landmarks 2D -----------------
LANDMARKS = [23, 24, 25, 26, 27, 28]  # Solo landmarks necesarios para piernas

def get_points(result, w, h):
    """
    Extrae los puntos clave (landmarks) de piernas de la detección de pose de MediaPipe
    y los convierte a coordenadas de píxeles en la imagen.
    
    Args:
        result: Resultado del procesamiento de MediaPipe Pose
        w: Ancho de la imagen en píxeles
        h: Alto de la imagen en píxeles
    
    Returns:
        Diccionario con los landmarks convertidos a coordenadas (x, y) en píxeles,
        o None si no se detectó pose.
        
        Landmarks incluidos:
        - 23, 24: Caderas izquierda y derecha
        - 25, 26: Rodillas izquierda y derecha
        - 27, 28: Tobillos izquierdo y derecho
    """
    if not result.pose_landmarks:
        return None
    lm = result.pose_landmarks.landmark
    return {i: (lm[i].x * w, lm[i].y * h) for i in LANDMARKS}

# ----------------- Clasificador OWAS de piernas -----------------
def draw_legs_analysis(frame, pts, w, h):
    """
    Dibuja el análisis visual de las piernas en el frame.
    
    Muestra líneas, círculos, ángulos y estado de las piernas:
    - Líneas de cada pierna (cadera-rodilla-tobillo)
    - Ángulos de las rodillas
    - Estado de postura (sentado, arrodillado, rectas, flexionadas, etc.)
    - Información de debug (diferencia cadera-rodilla, ángulo promedio)
    
    Args:
        frame: Imagen donde dibujar (se modifica in-place)
        pts: Diccionario con los landmarks de pose
        w: Ancho de la imagen
        h: Alto de la imagen
    """
    try:
        required = [23, 24, 25, 26, 27, 28]
        if not all(k in pts for k in required):
            return
        
        hips = [pts[23], pts[24]]
        knees = [pts[25], pts[26]]
        ankles = [pts[27], pts[28]]
        
        # Calcular ángulos
        lk = knee_angle(hips[0], knees[0], ankles[0])
        rk = knee_angle(hips[1], knees[1], ankles[1])
        
        # Dibujar piernas
        for i in range(2):
            h = (int(hips[i][0]), int(hips[i][1]))
            k = (int(knees[i][0]), int(knees[i][1]))
            a = (int(ankles[i][0]), int(ankles[i][1]))
            
            cv2.line(frame, h, k, (0, 255, 0), 4)
            cv2.line(frame, k, a, (0, 255, 0), 4)
            cv2.circle(frame, h, 8, (255, 255, 0), -1)
            cv2.circle(frame, k, 9, (255, 0, 255), -1)
            cv2.circle(frame, a, 7, (0, 255, 255), -1)
            
            angle = lk if i == 0 else rk
            cv2.putText(frame, f"{angle:.0f}°", (k[0] + 10, k[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        
        # Detección de postura
        straight, bent = 165.0, 140.0
        hip_y = (pts[23][1] + pts[24][1]) / 2
        knee_y_min = min(pts[25][1], pts[26][1])
        
        kneel = (abs(pts[25][1] - pts[27][1]) < 0.03 * h) or (abs(pts[26][1] - pts[28][1]) < 0.03 * h)
        hip_knee_diff = abs(hip_y - knee_y_min)
        sitting_threshold = 0.08 * h
        avg_knee_angle = (lk + rk) / 2
        very_bent = avg_knee_angle < 100.0
        sitting = (hip_knee_diff < sitting_threshold) or (very_bent and hip_y > knee_y_min - 0.05 * h)
        
        Ls, Rs, Lb, Rb = lk >= straight, rk >= straight, lk <= bent, rk <= bent
        
        # Estado
        if kneel:
            status_text = "ARRODILLADO (P=6)"
            status_color = (0, 165, 255)
        elif sitting:
            status_text = "SENTADO (P=1)"
            status_color = (0, 200, 255)
        elif Ls and Rs:
            status_text = "AMBAS RECTAS (P=2)"
            status_color = (0, 255, 0)
        elif Lb and Rb:
            status_text = "AMBAS FLEXIONADAS (P=4)"
            status_color = (0, 255, 255)
        elif Ls and Rb:
            status_text = "IZQ RECTA, DER FLEX (P=3)"
            status_color = (255, 200, 0)
        elif Lb and Rs:
            status_text = "IZQ FLEX, DER RECTA (P=5)"
            status_color = (255, 200, 0)
        else:
            status_text = "AMBAS RECTAS (P=2)"
            status_color = (0, 255, 0)
        
        cv2.putText(frame, status_text, (10, h - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        # Debug info
        debug_color = (0, 255, 255) if sitting else (200, 200, 200)
        cv2.putText(frame, f"Diff cadera-rodilla: {hip_knee_diff:.0f}px", (10, h - 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, debug_color, 1)
        cv2.putText(frame, f"Angulo promedio: {avg_knee_angle:.0f}°", (10, h - 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, debug_color, 1)
    except Exception:
        pass

def classify_legs(pts, w, h):
    """
    Clasifica posición de piernas según OWAS:
    1 = sentado
    2 = de pie ambas rectas
    3 = una recta y una flexionada (apoyo en recta)
    4 = ambas flexionadas
    5 = una flexionada y una recta (apoyo en flexionada)
    6 = arrodillado
    """
    LH, RH, LK, RK, LA, RA = 23, 24, 25, 26, 27, 28
    lk = knee_angle(pts[LH], pts[LK], pts[LA])
    rk = knee_angle(pts[RH], pts[RK], pts[RA])
    straight, bent = 165.0, 140.0
    hip_y = (pts[LH][1] + pts[RH][1]) / 2
    knee_y_min = min(pts[LK][1], pts[RK][1])
    
    # Arrodillado (prioridad)
    kneel = (abs(pts[LK][1] - pts[LA][1]) < 0.03 * h) or (abs(pts[RK][1] - pts[RA][1]) < 0.03 * h)
    if kneel:
        return 6
    
    # Sentado
    hip_knee_diff = abs(hip_y - knee_y_min)
    sitting_threshold = 0.08 * h
    avg_knee_angle = (lk + rk) / 2
    very_bent = avg_knee_angle < 100.0
    sitting = (hip_knee_diff < sitting_threshold) or (very_bent and hip_y > knee_y_min - 0.05 * h)
    if sitting:
        return 1
    
    # Otras posturas
    Ls, Rs, Lb, Rb = lk >= straight, rk >= straight, lk <= bent, rk <= bent
    if Ls and Rs:
        return 2
    if Lb and Rb:
        return 4
    if Ls and Rb:
        return 3
    if Lb and Rs:
        return 5
    return 2

# ----------------- UI de código P -----------------
def draw_ui(frame, P):
    """
    Dibuja la interfaz de usuario con el código P (piernas) de OWAS.
    
    Muestra un panel semitransparente con:
    - Título "OWAS Piernas (P)"
    - Caja mostrando el código P
    - Texto del código
    
    Args:
        frame: Imagen donde dibujar (se modifica in-place)
        P: Código de piernas (1-6)
    """
    h, w = frame.shape[:2]
    x, y = 10, 10
    box_size = 100
    
    # Panel semitransparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + box_size + 30, y + box_size + 60), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (x, y), (x + box_size + 30, y + box_size + 60), (100, 100, 100), 2)
    
    # Texto y código
    cv2.putText(frame, "OWAS Piernas (P)", (x, y + 22),
               cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.rectangle(frame, (x, y + 38), (x + box_size, y + 38 + box_size), (40, 40, 40), -1)
    cv2.rectangle(frame, (x, y + 38), (x + box_size, y + 38 + box_size), (200, 200, 200), 2)
    cv2.putText(frame, str(P), (x + 35, y + 106),
               cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 2)
    cv2.putText(frame, f"Codigo P: {P}", (x, y + box_size + 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(frame, "[q] salir  [f] pantalla completa", (10, h - 12),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

# ----------------- Main -----------------
def main():
    """
    Función principal que ejecuta el análisis OWAS de piernas en tiempo real.
    
    Inicializa la cámara, configura MediaPipe Pose, y procesa cada frame para:
    - Detectar la pose del usuario
    - Analizar las piernas
    - Clasificar según sistema OWAS (código P)
    - Mostrar resultados en pantalla
    
    Controles:
    - 'q': Salir del programa
    - 'f': Alternar entre pantalla completa y ventana normal
    """
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    window_name = "OWAS - Analisis de Piernas"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    with mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5,
                     min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            result = pose.process(rgb)
            
            P = 1
            if result.pose_landmarks:
                mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                pts = get_points(result, w, h)
                if pts:
                    draw_legs_analysis(frame, pts, w, h)
                    P = classify_legs(pts, w, h)
            
            draw_ui(frame, P)
            cv2.imshow(window_name, frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('f'):
                fullscreen = cv2.getWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN)
                new_mode = cv2.WINDOW_NORMAL if fullscreen == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, new_mode)
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

