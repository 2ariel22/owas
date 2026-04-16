# owas_brazos.py - Analisis OWAS de brazos en tiempo real
import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# Landmarks: hombros, codos, muñecas
LANDMARKS = [11, 12, 13, 14, 15, 16]

def get_points(result, w, h):
    """
    Extrae los puntos clave (landmarks) de brazos de la detección de pose de MediaPipe
    y los convierte a coordenadas de píxeles en la imagen.
    
    Args:
        result: Resultado del procesamiento de MediaPipe Pose
        w: Ancho de la imagen en píxeles
        h: Alto de la imagen en píxeles
    
    Returns:
        Diccionario con los landmarks convertidos a coordenadas (x, y) en píxeles,
        o None si no se detectó pose.
        
        Landmarks incluidos:
        - 11, 12: Hombros izquierdo y derecho
        - 13, 14: Codos izquierdo y derecho
        - 15, 16: Muñecas izquierda y derecha
    """
    if not result.pose_landmarks:
        return None
    lm = result.pose_landmarks.landmark
    return {i: (int(lm[i].x * w), int(lm[i].y * h)) for i in LANDMARKS}

def classify_arms(pts, w, h):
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
    sh_y = (pts[11][1] + pts[12][1]) / 2  # Nivel medio hombros
    left_up = min(pts[13][1], pts[15][1]) <= sh_y   # Codo o muñeca izquierda arriba
    right_up = min(pts[14][1], pts[16][1]) <= sh_y  # Codo o muñeca derecha arriba
    
    if left_up and right_up: return 3
    if left_up or right_up: return 2
    return 1

def draw_arms(frame, pts, w, h):
    """
    Dibuja el análisis visual de los brazos en el frame y retorna el código B.
    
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
    
    Returns:
        Código B de OWAS (1-3)
    """
    # Definir puntos clave
    shoulders = [pts[11], pts[12]]
    elbows = [pts[13], pts[14]]
    wrists = [pts[15], pts[16]]
    colors = [(0, 255, 255), (255, 165, 0), (255, 0, 255)]  # Hombro, codo, muñeca
    
    # Línea de referencia (nivel hombros)
    sh_y = int((pts[11][1] + pts[12][1]) / 2)
    cv2.line(frame, (0, sh_y), (w, sh_y), (255, 255, 0), 2)
    
    # Dibujar brazos (izquierdo y derecho)
    for i in range(2):
        # Líneas
        cv2.line(frame, shoulders[i], elbows[i], (0, 255, 255), 2)
        cv2.line(frame, elbows[i], wrists[i], (0, 255, 255), 2)
        # Círculos
        cv2.circle(frame, shoulders[i], 6, colors[0], -1)
        cv2.circle(frame, elbows[i], 5, colors[1], -1)
        cv2.circle(frame, wrists[i], 5, colors[2], -1)
        
        # Estado arriba/abajo
        up = min(elbows[i][1], wrists[i][1]) <= sh_y
        status = "ARRIBA" if up else "ABAJO"
        color = (0, 255, 0) if up else (100, 100, 100)
        cv2.putText(frame, status, (wrists[i][0] + 10, wrists[i][1]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if up:
            cv2.circle(frame, wrists[i], 8, (0, 255, 0), 2)
    
    # Clasificación general
    B = classify_arms(pts, w, h)
    status_text = ["AMBOS ABAJO (B=1)", "UNO ARRIBA (B=2)", "AMBOS ARRIBA (B=3)"][B-1]
    status_color = [(100, 100, 100), (0, 200, 255), (0, 255, 0)][B-1]
    cv2.putText(frame, status_text, (10, sh_y + 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    return B

def draw_ui(frame, B):
    """
    Dibuja la interfaz de usuario con el código B (brazos) de OWAS.
    
    Muestra un panel semitransparente con:
    - Título "OWAS Brazos (B)"
    - Caja mostrando el código B
    - Texto del código
    
    Args:
        frame: Imagen donde dibujar (se modifica in-place)
        B: Código de brazos (1-3)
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
    cv2.putText(frame, "OWAS Brazos (B)", (x, y + 22),
               cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.rectangle(frame, (x, y + 38), (x + box_size, y + 38 + box_size), (40, 40, 40), -1)
    cv2.rectangle(frame, (x, y + 38), (x + box_size, y + 38 + box_size), (200, 200, 200), 2)
    cv2.putText(frame, str(B), (x + 35, y + 106),
               cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 2)
    cv2.putText(frame, f"Codigo B: {B}", (x, y + box_size + 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(frame, "[q] salir  [f] pantalla completa", (10, h - 12),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

def main():
    """
    Función principal que ejecuta el análisis OWAS de brazos en tiempo real.
    
    Inicializa la cámara, configura MediaPipe Pose, y procesa cada frame para:
    - Detectar la pose del usuario
    - Analizar los brazos
    - Clasificar según sistema OWAS (código B)
    - Mostrar resultados en pantalla
    
    Controles:
    - 'q': Salir del programa
    - 'f': Alternar entre pantalla completa y ventana normal
    """
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    window_name = "OWAS - Analisis de Brazos"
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
            
            B = 1
            if result.pose_landmarks:
                mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                pts = get_points(result, w, h)
                if pts:
                    B = draw_arms(frame, pts, w, h)
            
            draw_ui(frame, B)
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
