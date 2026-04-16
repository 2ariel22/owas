# owas_espalda.py - Analisis OWAS de espalda en tiempo real
import cv2, math
import numpy as np

# ====== MediaPipe Pose ======
import mediapipe as mp
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# ----------------- Utilidades geométricas -----------------
def line_angle(p,q):
    """
    Calcula el ángulo de una línea formada por dos puntos respecto al eje horizontal.
    
    Args:
        p: Punto inicial (x, y)
        q: Punto final (x, y)
    
    Returns:
        Ángulo en grados (0-90°) desde la horizontal
    """
    p,q = np.array(p,float), np.array(q,float)
    v = q-p
    return abs(math.degrees(math.atan2(v[1], v[0])))

def put_text(im, txt, org, s=0.6, col=(255,255,255)):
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
LMS = [11,12,23,24]  # Solo landmarks necesarios para espalda
def get_pts(res, w, h):
    """
    Extrae los puntos clave (landmarks) de espalda de la detección de pose de MediaPipe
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
        - 23, 24: Caderas izquierda y derecha
    """
    if not res.pose_landmarks: return None
    lm = res.pose_landmarks.landmark
    return {i:(lm[i].x*w, lm[i].y*h) for i in LMS}

# ----------------- Clasificador OWAS de espalda -----------------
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
    LSH,RSH,LH,RH = 11,12,23,24
    
    # Puntos de referencia
    left_shoulder = (int(pts[LSH][0]), int(pts[LSH][1]))
    right_shoulder = (int(pts[RSH][0]), int(pts[RSH][1]))
    left_hip = (int(pts[LH][0]), int(pts[LH][1]))
    right_hip = (int(pts[RH][0]), int(pts[RH][1]))
    
    # Puntos medios
    shm = (int((pts[LSH][0]+pts[RSH][0])/2), int((pts[LSH][1]+pts[RSH][1])/2))
    him = (int((pts[LH][0]+pts[RH][0])/2), int((pts[LH][1]+pts[RH][1])/2))
    
    # Línea principal del tronco (cadera -> hombros)
    cv2.line(frame, him, shm, (0, 255, 0), 3)
    
    # Línea de referencia vertical (90°) desde caderas
    ref_line_len = 100
    ref_end = (him[0], him[1] - ref_line_len)
    cv2.line(frame, him, ref_end, (100, 100, 100), 2, cv2.LINE_4)
    
    # Línea horizontal entre hombros (para mostrar tilt)
    cv2.line(frame, left_shoulder, right_shoulder, (255, 0, 0), 2)
    
    # Línea horizontal entre caderas (para mostrar tilt)
    cv2.line(frame, left_hip, right_hip, (255, 0, 0), 2)
    
    # Círculos en puntos clave
    cv2.circle(frame, left_shoulder, 6, (0, 255, 255), -1)  # Hombro izquierdo
    cv2.circle(frame, right_shoulder, 6, (0, 255, 255), -1)  # Hombro derecho
    cv2.circle(frame, left_hip, 6, (255, 255, 0), -1)  # Cadera izquierda
    cv2.circle(frame, right_hip, 6, (255, 255, 0), -1)  # Cadera derecha
    cv2.circle(frame, shm, 5, (0, 255, 0), -1)  # Punto medio hombros
    cv2.circle(frame, him, 5, (0, 255, 0), -1)  # Punto medio caderas
    
    # Calcular y mostrar ángulo
    trunk = line_angle(him, shm)
    dev = abs(trunk-90)
    cv2.putText(frame, f"Angulo: {trunk:.1f}°", (shm[0]+10, shm[1]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(frame, f"Desv: {dev:.1f}°", (shm[0]+10, shm[1]+15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

def cls_back(pts,w,h):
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
    LSH,RSH,LH,RH = 11,12,23,24
    shm = ((pts[LSH][0]+pts[RSH][0])/2, (pts[LSH][1]+pts[RSH][1])/2)
    him = ((pts[LH][0]+pts[RH][0])/2, (pts[LH][1]+pts[RH][1])/2)
    trunk = line_angle(him, shm); dev = abs(trunk-90)
    s_tilt = abs(pts[LSH][1]-pts[RSH][1]); h_tilt = abs(pts[LH][1]-pts[RH][1])
    v_th = 12.0; tilt_th = 0.02*h
    if dev<=v_th and s_tilt<tilt_th and h_tilt<tilt_th: return 1
    if dev>v_th and s_tilt<2*tilt_th and h_tilt<2*tilt_th: return 2
    if (s_tilt>=tilt_th) or (h_tilt>=tilt_th): return 4 if dev>2*v_th else 3
    return 2

# ----------------- UI de código E -----------------
def draw_code_box(frame, E):
    """
    Dibuja la interfaz de usuario con el código E (espalda) de OWAS.
    
    Muestra un panel semitransparente con:
    - Título "OWAS Espalda (E)"
    - Caja mostrando el código E
    - Texto del código
    
    Args:
        frame: Imagen donde dibujar (se modifica in-place)
        E: Código de espalda (1-4)
    """
    h,w = frame.shape[:2]
    box_w, box_h = 100, 100
    x0, y0 = 10, 10

    overlay = frame.copy()
    alpha = 0.75
    cv2.rectangle(overlay, (0, 0), (box_w+40, box_h+60), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
    cv2.rectangle(frame, (0, 0), (box_w+40, box_h+60), (100, 100, 100), 2)

    put_text(frame, "OWAS Espalda (E)", (x0, y0+22), 0.65, (255, 255, 255))
    yb = y0+38

    cv2.rectangle(frame, (x0, yb), (x0+box_w, yb+box_h), (40, 40, 40), -1)
    cv2.rectangle(frame, (x0, yb), (x0+box_w, yb+box_h), (200, 200, 200), 2)
    put_text(frame, str(E), (x0+35, yb+68), 1.3, (0, 255, 255))

    put_text(frame, f"Codigo E: {E}", (x0, yb+box_h+22), 0.75, (255, 255, 255))
    put_text(frame, "[q] salir  [f] pantalla completa",
             (10, h-12), 0.5, (255, 255, 255))

# ----------------- Main -----------------
def main():
    """
    Función principal que ejecuta el análisis OWAS de espalda en tiempo real.
    
    Inicializa la cámara, configura MediaPipe Pose, y procesa cada frame para:
    - Detectar la pose del usuario
    - Analizar la espalda/tronco
    - Clasificar según sistema OWAS (código E)
    - Mostrar resultados en pantalla
    
    Controles:
    - 'q': Salir del programa
    - 'f': Alternar entre pantalla completa y ventana normal
    """
    cap = cv2.VideoCapture(0)
    
    # Configurar resolución de la cámara para pantalla completa
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    # Crear ventana y configurarla en pantalla completa
    window_name = "OWAS - Analisis de Espalda"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      enable_segmentation=False, min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok: break
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h,w = rgb.shape[:2]
            res = pose.process(rgb)

            E = 1
            if res.pose_landmarks:
                mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                       mp_draw.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                       mp_draw.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))
                pts = get_pts(res, w, h)
                if pts:
                    # Dibujar líneas de análisis de espalda
                    draw_back_analysis(frame, pts, w, h)
                    E = cls_back(pts, w, h)

            draw_code_box(frame, E)
            cv2.imshow(window_name, frame)

            k = cv2.waitKey(1) & 0xFF
            if k==ord('q'): break
            if k==ord('f'):  # Alternar pantalla completa
                current_prop = cv2.getWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN)
                if current_prop == cv2.WINDOW_FULLSCREEN:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                else:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cap.release(); cv2.destroyAllWindows()

if __name__=="__main__": main()

