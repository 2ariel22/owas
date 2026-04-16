# owas.py - Analisis OWAS en tiempo real
import cv2
import math
import numpy as np
from collections import deque
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# ----------------- Utilidades geométricas -----------------
def angle_3pts(a, b, c):
    """
    Calcula el ángulo formado por tres puntos (a, b, c) donde 'b' es el vértice.
    
    Ejemplo: si tienes cadera(b) -> rodilla(a) -> tobillo(c), calcula el ángulo
    de la rodilla (el ángulo entre los segmentos ba y bc).
    
    Args:
        a: Primer punto (ej: rodilla)
        b: Punto vértice (ej: cadera o rodilla)
        c: Segundo punto (ej: tobillo)
    
    Returns:
        Ángulo en grados (0-180°)
    """
    # Convertir puntos a arrays numpy para operaciones vectoriales
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    
    # Calcular vectores desde el vértice 'b' hacia los otros puntos
    ba = a - b  # Vector de b hacia a
    bc = c - b  # Vector de b hacia c
    
    # Calcular el producto punto normalizado (coseno del ángulo)
    # Usa la fórmula: cos(θ) = (a·b) / (|a| * |b|)
    # El 1e-9 evita división por cero
    den = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-9
    x = float(np.dot(ba, bc) / den)
    
    # Limitar el valor entre -1 y 1 para evitar errores en arccos
    x = max(-1.0, min(1.0, x))
    
    # Calcular el ángulo en grados usando arccos
    return math.degrees(math.acos(x))

def line_angle(p, q):
    """
    Calcula el ángulo de una línea formada por dos puntos respecto al eje horizontal.
    
    Args:
        p: Punto inicial (x, y)
        q: Punto final (x, y)
    
    Returns:
        Ángulo en grados (0-90°) desde la horizontal
    """
    # Convertir puntos a arrays numpy
    p, q = np.array(p, float), np.array(q, float)
    
    # Calcular el vector de dirección de p a q
    v = q - p
    
    # Calcular el ángulo usando atan2 (devuelve el ángulo del vector)
    # atan2(y, x) da el ángulo en radianes, luego se convierte a grados
    # abs() para obtener el valor absoluto del ángulo
    return abs(math.degrees(math.atan2(v[1], v[0])))

def knee_angle(hip, knee, ankle):
    """
    Calcula el ángulo de la rodilla usando tres puntos.
    
    El ángulo de la rodilla es el ángulo formado por:
    - Segmento: cadera -> rodilla
    - Segmento: rodilla -> tobillo
    Donde la rodilla es el vértice.
    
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
LANDMARKS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

def get_pts(res, w, h):
    """
    Extrae los puntos clave (landmarks) de la detección de pose de MediaPipe
    y los convierte a coordenadas de píxeles en la imagen.
    
    Args:
        res: Resultado del procesamiento de MediaPipe Pose
        w: Ancho de la imagen en píxeles
        h: Alto de la imagen en píxeles
    
    Returns:
        Diccionario con los landmarks convertidos a coordenadas (x, y) en píxeles,
        o None si no se detectó pose.
        
        Landmarks incluidos:
        - 11, 12: Hombros izquierdo y derecho
        - 13, 14: Codos izquierdo y derecho
        - 15, 16: Muñecas izquierda y derecha
        - 23, 24: Caderas izquierda y derecha
        - 25, 26: Rodillas izquierda y derecha
        - 27, 28: Tobillos izquierdo y derecho
    """
    if not res.pose_landmarks:
        return None
    lm = res.pose_landmarks.landmark
    return {i: (lm[i].x * w, lm[i].y * h) for i in LANDMARKS}

# ----------------- Clasificadores OWAS -----------------
def draw_back_analysis(frame, pts, w, h):
    """
    Dibuja el análisis visual de la espalda/tronco en el frame.
    
    Muestra líneas, círculos y ángulos para visualizar:
    - Línea principal del tronco (desde caderas hasta hombros)
    - Línea de referencia vertical (90°)
    - Líneas horizontales entre hombros y entre caderas (para detectar inclinación)
    - Ángulo del tronco y su desviación respecto a 90°
    
    Args:
        frame: Imagen donde dibujar (se modifica in-place)
        pts: Diccionario con los landmarks de pose
        w: Ancho de la imagen
        h: Alto de la imagen
    """
    LSH, RSH, LH, RH = 11, 12, 23, 24
    
    shoulders = [pts[LSH], pts[RSH]]
    hips = [pts[LH], pts[RH]]
    shm = ((pts[LSH][0] + pts[RSH][0]) / 2, (pts[LSH][1] + pts[RSH][1]) / 2)
    him = ((pts[LH][0] + pts[RH][0]) / 2, (pts[LH][1] + pts[RH][1]) / 2)
    
    shm_int = (int(shm[0]), int(shm[1]))
    him_int = (int(him[0]), int(him[1]))
    
    # Línea principal del tronco
    cv2.line(frame, him_int, shm_int, (0, 255, 0), 3)
    
    # Línea de referencia vertical
    ref_end = (him_int[0], him_int[1] - 100)
    cv2.line(frame, him_int, ref_end, (100, 100, 100), 2)
    
    # Líneas horizontales
    cv2.line(frame, (int(shoulders[0][0]), int(shoulders[0][1])),
             (int(shoulders[1][0]), int(shoulders[1][1])), (255, 0, 0), 2)
    cv2.line(frame, (int(hips[0][0]), int(hips[0][1])),
             (int(hips[1][0]), int(hips[1][1])), (255, 0, 0), 2)
    
    # Círculos
    for s in shoulders:
        cv2.circle(frame, (int(s[0]), int(s[1])), 6, (0, 255, 255), -1)
    for h in hips:
        cv2.circle(frame, (int(h[0]), int(h[1])), 6, (255, 255, 0), -1)
    cv2.circle(frame, shm_int, 5, (0, 255, 0), -1)
    cv2.circle(frame, him_int, 5, (0, 255, 0), -1)
    
    # Ángulo
    trunk = line_angle(him, shm)
    dev = abs(trunk - 90)
    cv2.putText(frame, f"Angulo: {trunk:.1f}°", (shm_int[0] + 10, shm_int[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(frame, f"Desv: {dev:.1f}°", (shm_int[0] + 10, shm_int[1] + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

def cls_back(pts, w, h):
    """
    Clasifica la postura de la espalda según el sistema OWAS.
    
    Evalúa el ángulo del tronco y las inclinaciones laterales (tilt) de hombros y caderas
    para determinar el código E (espalda) del sistema OWAS.
    
    Args:
        pts: Diccionario con los landmarks de pose
        w: Ancho de la imagen
        h: Alto de la imagen
    
    Returns:
        Código E de OWAS:
        - 1: Espalda recta (ángulo vertical, sin inclinación)
        - 2: Espalda flexionada o inclinada (ángulo > 12°, sin tilt significativo)
        - 3: Espalda con inclinación lateral (tilt en hombros o caderas, ángulo moderado)
        - 4: Espalda con inclinación lateral y gran flexión (tilt + ángulo > 24°)
    """
    LSH, RSH, LH, RH = 11, 12, 23, 24
    shm = ((pts[LSH][0] + pts[RSH][0]) / 2, (pts[LSH][1] + pts[RSH][1]) / 2)
    him = ((pts[LH][0] + pts[RH][0]) / 2, (pts[LH][1] + pts[RH][1]) / 2)
    trunk = line_angle(him, shm)
    dev = abs(trunk - 90)
    s_tilt = abs(pts[LSH][1] - pts[RSH][1])
    h_tilt = abs(pts[LH][1] - pts[RH][1])
    v_th, tilt_th = 12.0, 0.02 * h
    
    if dev <= v_th and s_tilt < tilt_th and h_tilt < tilt_th:
        return 1
    if dev > v_th and s_tilt < 2 * tilt_th and h_tilt < 2 * tilt_th:
        return 2
    if (s_tilt >= tilt_th) or (h_tilt >= tilt_th):
        return 4 if dev > 2 * v_th else 3
    return 2

def draw_arms_analysis(frame, pts, w, h):
    """
    Dibuja el análisis visual de los brazos en el frame.
    
    Muestra líneas, círculos y estado de cada brazo:
    - Línea de referencia al nivel de los hombros
    - Líneas de cada brazo (hombro-codo-muñeca)
    - Estado de cada brazo (ARRIBA/ABAJO)
    - Clasificación general (B=1, B=2, o B=3)
    
    Args:
        frame: Imagen donde dibujar (se modifica in-place)
        pts: Diccionario con los landmarks de pose
        w: Ancho de la imagen
        h: Alto de la imagen
    """
    shoulders = [pts[11], pts[12]]
    elbows = [pts[13], pts[14]]
    wrists = [pts[15], pts[16]]
    sh_y = int((pts[11][1] + pts[12][1]) / 2)
    
    # Línea de referencia
    cv2.line(frame, (0, sh_y), (w, sh_y), (255, 255, 0), 2)
    cv2.putText(frame, "Nivel hombros", (10, sh_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    # Dibujar brazos
    colors = [(0, 255, 255), (255, 165, 0), (255, 0, 255)]
    for i in range(2):
        s = (int(shoulders[i][0]), int(shoulders[i][1]))
        e = (int(elbows[i][0]), int(elbows[i][1]))
        w_p = (int(wrists[i][0]), int(wrists[i][1]))
        
        cv2.line(frame, s, e, (0, 255, 255), 2)
        cv2.line(frame, e, w_p, (0, 255, 255), 2)
        cv2.circle(frame, s, 6, colors[0], -1)
        cv2.circle(frame, e, 5, colors[1], -1)
        cv2.circle(frame, w_p, 5, colors[2], -1)
        
        up = min(elbows[i][1], wrists[i][1]) <= sh_y
        status = "ARRIBA" if up else "ABAJO"
        color = (0, 255, 0) if up else (100, 100, 100)
        cv2.putText(frame, status, (w_p[0] + 10, w_p[1]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if up:
            cv2.circle(frame, w_p, 8, (0, 255, 0), 2)
    
    # Clasificación
    B = cls_arms(pts, w, h)
    statuses = ["AMBOS ABAJO (B=1)", "UNO ARRIBA (B=2)", "AMBOS ARRIBA (B=3)"]
    colors_arm = [(100, 100, 100), (0, 200, 255), (0, 255, 0)]
    cv2.putText(frame, statuses[B - 1], (10, sh_y + 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors_arm[B - 1], 2)

def cls_arms(pts, w, h):
    """
    Clasifica la posición de los brazos según el sistema OWAS.
    
    Determina si los brazos están por encima o por debajo del nivel de los hombros
    comparando la posición de los codos y muñecas con el nivel medio de los hombros.
    
    Args:
        pts: Diccionario con los landmarks de pose
        w: Ancho de la imagen
        h: Alto de la imagen
    
    Returns:
        Código B de OWAS:
        - 1: Ambos brazos abajo (por debajo del nivel de hombros)
        - 2: Un brazo arriba (izquierdo o derecho por encima del nivel de hombros)
        - 3: Ambos brazos arriba (ambos por encima del nivel de hombros)
    """
    sh_y = (pts[11][1] + pts[12][1]) / 2
    L_up = min(pts[13][1], pts[15][1]) <= sh_y
    R_up = min(pts[14][1], pts[16][1]) <= sh_y
    if L_up and R_up:
        return 3
    if L_up or R_up:
        return 2
    return 1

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

def cls_legs(pts, w, h):
    """
    Clasifica la postura de las piernas según el sistema OWAS.
    
    Evalúa los ángulos de las rodillas, la posición relativa de caderas y rodillas,
    y la posición de rodillas y tobillos para determinar la postura.
    
    Args:
        pts: Diccionario con los landmarks de pose
        w: Ancho de la imagen
        h: Alto de la imagen
    
    Returns:
        Código P de OWAS:
        - 1: Sentado (caderas cerca de rodillas o rodillas muy flexionadas)
        - 2: De pie ambas piernas rectas (ángulo >= 165°)
        - 3: Una pierna recta y una flexionada (apoyo en la recta)
        - 4: Ambas piernas flexionadas (ángulo <= 140°)
        - 5: Una pierna flexionada y una recta (apoyo en la flexionada)
        - 6: Arrodillado (rodilla y tobillo a la misma altura)
    """
    LH, RH, LK, RK, LA, RA = 23, 24, 25, 26, 27, 28
    lk = knee_angle(pts[LH], pts[LK], pts[LA])
    rk = knee_angle(pts[RH], pts[RK], pts[RA])
    straight, bent = 165.0, 140.0
    hip_y = (pts[LH][1] + pts[RH][1]) / 2
    knee_y_min = min(pts[LK][1], pts[RK][1])
    
    # Arrodillado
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

def owas_cat(E, B, P, C):
    """
    Calcula la categoría de riesgo ergonómico OWAS basada en los códigos E-B-P-C.
    
    Suma los puntajes de cada código según la tabla OWAS y determina
    la categoría de acción requerida según el puntaje total.
    
    Args:
        E: Código de espalda (1-4)
        B: Código de brazos (1-3)
        P: Código de piernas (1-6)
        C: Código de carga (1-3)
    
    Returns:
        Categoría de riesgo OWAS:
        - 1: Postura normal, no requiere acción inmediata
        - 2: Postura requiere atención en el futuro
        - 3: Postura requiere corrección pronto
        - 4: Postura requiere corrección inmediata
    """
    scores = {1: 0, 2: 1, 3: 2, 4: 3}
    s = scores.get(E, 0) + {1: 0, 2: 1, 3: 2}.get(B, 0) + \
        {1: 1, 2: 0, 3: 1, 4: 2, 5: 1, 6: 2}.get(P, 0) + \
        {1: 0, 2: 1, 3: 2}.get(C, 0)
    
    if s <= 1:
        return 1
    elif s <= 3:
        return 2
    elif s <= 5:
        return 3
    return 4

# ----------------- UI -----------------
def draw_code_boxes(frame, E, B, P, C, cat):
    """
    Dibuja la interfaz de usuario con los códigos OWAS y la categoría de riesgo.
    
    Muestra un panel semitransparente con:
    - Título "OWAS (E-B-P-C)"
    - Cuatro cajas mostrando los códigos E, B, P, C
    - Código combinado (ej: "1231")
    - Categoría de riesgo con color según severidad
    
    Args:
        frame: Imagen donde dibujar (se modifica in-place)
        E: Código de espalda
        B: Código de brazos
        P: Código de piernas
        C: Código de carga
        cat: Categoría de riesgo (1-4)
    """
    h, w = frame.shape[:2]
    box_w, box_h, gap = 70, 70, 10
    x0, y0 = 10, 10
    panel_w = 4 * box_w + 3 * gap + 2 * x0
    panel_h = box_h + 80
    
    # Panel semitransparente
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (0, 0), (panel_w, panel_h), (100, 100, 100), 2)
    
    put_text(frame, "OWAS (E-B-P-C)", (x0, y0 + 22), 0.65, (255, 255, 255))
    yb = y0 + 38
    
    # Cajas de códigos
    for i, v in enumerate([E, B, P, C]):
        x = x0 + i * (box_w + gap)
        cv2.rectangle(frame, (x, yb), (x + box_w, yb + box_h), (40, 40, 40), -1)
        cv2.rectangle(frame, (x, yb), (x + box_w, yb + box_h), (200, 200, 200), 2)
        put_text(frame, str(v), (x + 25, yb + 48), 1.3, (0, 255, 255))
    
    # Código y categoría
    code = f"{E}{B}{P}{C}"
    colors = [(0, 255, 0), (0, 200, 255), (0, 165, 255), (0, 0, 255)]
    cat_color = colors[cat - 1] if 1 <= cat <= 4 else (255, 255, 255)
    
    put_text(frame, f"Codigo: {code}", (x0, yb + box_h + 22), 0.75, (255, 255, 255))
    put_text(frame, f"Categoria: {cat}", (x0, yb + box_h + 45), 0.75, cat_color)
    put_text(frame, "[q] salir  [f] pantalla completa  [1-3] carga",
             (10, h - 12), 0.5, (255, 255, 255))

# ----------------- Main -----------------
def main():
    """
    Función principal que ejecuta el análisis OWAS en tiempo real.
    
    Inicializa la cámara, configura MediaPipe Pose, y procesa cada frame para:
    - Detectar la pose del usuario
    - Analizar espalda, brazos y piernas
    - Clasificar según sistema OWAS
    - Mostrar resultados en pantalla
    
    Controles:
    - 'q': Salir del programa
    - 'f': Alternar entre pantalla completa y ventana normal
    - '1', '2', '3': Cambiar código de carga (C) manualmente
    """
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    window_name = "OWAS - Analisis en Tiempo Real"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    load_c = 1
    cat_hist = deque(maxlen=5)
    
    with mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5,
                     min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            res = pose.process(rgb)
            
            E = B = P = 1
            if res.pose_landmarks:
                mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                      mp_draw.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                                      mp_draw.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))
                pts = get_pts(res, w, h)
                if pts:
                    draw_back_analysis(frame, pts, w, h)
                    draw_arms_analysis(frame, pts, w, h)
                    draw_legs_analysis(frame, pts, w, h)
                    E = cls_back(pts, w, h)
                    B = cls_arms(pts, w, h)
                    P = cls_legs(pts, w, h)
            
            cat = owas_cat(E, B, P, load_c)
            cat_hist.append(cat)
            cat_s = int(np.median(cat_hist)) if len(cat_hist) else cat
            
            draw_code_boxes(frame, E, B, P, load_c, cat_s)
            cv2.imshow(window_name, frame)
            
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            if k == ord('f'):
                fullscreen = cv2.getWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN)
                new_mode = cv2.WINDOW_NORMAL if fullscreen == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, new_mode)
            if k == ord('1'):
                load_c = 1
            elif k == ord('2'):
                load_c = 2
            elif k == ord('3'):
                load_c = 3
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
