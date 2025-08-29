import cv2
from ultralytics import YOLO
import numpy as np
from collections import deque
import os


# --- Modelo YOLO ---
MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)


# --- CLASE CONTROLADOR AGV SIMPLIFICADA ---
class SimpleAGVController:
   def __init__(self):
       self.kp = 0.6
       self.ki = 0.01
       self.kd = 0.08
       self.max_steering_angle = 25
       self.smoothing_window = 5
      
       # Variables PID
       self.integral_error = 0.0
       self.previous_error = 0.0
       self.steering_history = []
      
       # Variables para suavizado avanzado
       self.alpha = 0.3  # Factor de filtro exponencial (0 = más suave, 1 = más reactivo)
       self.last_smooth_steering = 0.0
       self.velocity_limit = 5.0  # Máximo cambio por frame en grados
      
       print("✅ Controlador AGV inicializado correctamente")
  
   def reset(self):
       """Reinicia el controlador"""
       self.integral_error = 0.0
       self.previous_error = 0.0
       self.steering_history = []
       self.last_smooth_steering = 0.0
       print("🔄 Controlador reiniciado")
  
   def update_params(self, kp=None, ki=None, kd=None, max_angle=None, alpha=None, vel_limit=None):
       """Actualiza parámetros del controlador"""
       if kp is not None: self.kp = kp
       if ki is not None: self.ki = ki
       if kd is not None: self.kd = kd
       if max_angle is not None: self.max_steering_angle = max_angle
       if alpha is not None: self.alpha = alpha
       if vel_limit is not None: self.velocity_limit = vel_limit
       self.reset()
       print(f"✅ Parámetros actualizados: Kp={self.kp}, Ki={self.ki}, Kd={self.kd}")
  
   def smooth_steering(self, raw_steering):
       """Suaviza el comando de dirección con múltiples técnicas"""
       # 1. Filtro exponencial (suavizado principal)
       exponential_smooth = self.alpha * raw_steering + (1 - self.alpha) * self.last_smooth_steering
      
       # 2. Limitador de velocidad (evita cambios bruscos)
       max_change = self.velocity_limit
       change = exponential_smooth - self.last_smooth_steering
      
       if abs(change) > max_change:
           limited_steering = self.last_smooth_steering + np.sign(change) * max_change
       else:
           limited_steering = exponential_smooth
      
       # 3. Media móvil adicional para casos extremos
       self.steering_history.append(limited_steering)
       if len(self.steering_history) > self.smoothing_window:
           self.steering_history.pop(0)
      
       moving_average = np.mean(self.steering_history) if self.steering_history else limited_steering
      
       # 4. Combinación final (70% limitado + 30% media móvil)
       final_steering = 0.7 * limited_steering + 0.3 * moving_average
      
       # Actualizar para siguiente iteración
       self.last_smooth_steering = final_steering
      
       return final_steering
  
   def extract_road_centerline_advanced(self, image, results):
       """Extrae línea central más robusta usando múltiples puntos"""
       try:
           if not results.boxes or len(results.boxes) == 0:
               return None, 0, {"error": "No detections", "confidence": 0}
          
           # Tomar todas las detecciones con buena confianza
           good_boxes = []
           for box in results.boxes:
               conf = float(box.conf[0])
               if conf > 0.6:  # Solo cajas muy confiables
                   good_boxes.append((box, conf))
          
           if not good_boxes:
               print("❌ No hay detecciones confiables")
               return None, 0, {"error": "Low confidence", "confidence": 0}
          
           # Ordenar por confianza
           good_boxes.sort(key=lambda x: x[1], reverse=True)
          
           # Usar las mejores detecciones
           centers_x = []
           confidences = []
           for box, conf in good_boxes[:3]:  # Máximo 3 mejores
               x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
               center_x = (x1 + x2) // 2
               centers_x.append(center_x)
               confidences.append(conf)
          
           # Calcular centro promedio ponderado
           if len(centers_x) == 1:
               final_center_x = centers_x[0]
               best_conf = confidences[0]
           else:
               # Eliminar outliers
               centers_x = np.array(centers_x)
               median = np.median(centers_x)
               # Solo usar centros que estén cerca de la mediana
               valid_centers = centers_x[np.abs(centers_x - median) < 50]
               final_center_x = int(np.mean(valid_centers)) if len(valid_centers) > 0 else int(median)
               best_conf = np.mean(confidences)
          
           # Centro de la imagen
           img_center = image.shape[1] // 2
           lateral_error = final_center_x - img_center
          
           # Crear línea central
           h, w = image.shape[:2]
           centerline = [(final_center_x, h//4), (final_center_x, h//2), (final_center_x, 3*h//4)]
          
           debug_info = {
               "confidence": best_conf,
               "boxes_used": len(centers_x),
               "center_x": final_center_x,
               "img_center": img_center,
               "lateral_error": lateral_error
           }
          
           print(f"📊 Boxes: {len(centers_x)}, Conf: {best_conf:.2f}, Centro: {final_center_x}, Error: {lateral_error}")
          
           return centerline, lateral_error, debug_info
          
       except Exception as e:
           print(f"❌ Error en extract_road_centerline_advanced: {e}")
           return None, 0, {"error": str(e), "confidence": 0}
  
   def compute_steering(self, image, results):
       """Calcula el comando de steering"""
       try:
           # Usar algoritmo avanzado
           centerline, lateral_error, debug_info = self.extract_road_centerline_advanced(image, results)
          
           if centerline is None:
               return 0, None, debug_info
          
           # Normalizar error
           img_width = image.shape[1]
           normalized_error = lateral_error / (img_width / 2)
          
           # Control PID simple
           proportional = self.kp * normalized_error
          
           self.integral_error += normalized_error
           integral = self.ki * self.integral_error
          
           derivative = self.kd * (normalized_error - self.previous_error)
           self.previous_error = normalized_error
          
           # Limitar integral para evitar windup
           if abs(self.integral_error) > 50:
               self.integral_error = 50 * np.sign(self.integral_error)
          
           # Salida PID
           pid_output = proportional + integral + derivative
          
           # Convertir a ángulo
           raw_steering_angle = np.clip(pid_output * self.max_steering_angle,
                                      -self.max_steering_angle,
                                      self.max_steering_angle)
          
           # Suavizar
           smooth_steering = self.smooth_steering(raw_steering_angle)
          
           # Actualizar debug info
           debug_info.update({
               "normalized_error": normalized_error,
               "raw_steering": raw_steering_angle,
               "smooth_steering": smooth_steering,
               "pid_components": {
                   "proportional": proportional,
                   "integral": integral,
                   "derivative": derivative
               }
           })
          
           print(f"🎯 Raw: {raw_steering_angle:.1f}°, Smooth: {smooth_steering:.1f}°, Error: {normalized_error:.2f}")
          
           return smooth_steering, centerline, debug_info
          
       except Exception as e:
           print(f"❌ Error en compute_steering: {e}")
           import traceback
           traceback.print_exc()
           return 0, None, {"error": str(e), "confidence": 0}


# --- INSTANCIA DEL CONTROLADOR ---
try:
   agv_controller = SimpleAGVController()
   print("✅ Controlador creado exitosamente")
except Exception as e:
   print(f"❌ Error creando controlador: {e}")
   agv_controller = None


# --- VARIABLES GLOBALES ---
agv_mode = True  # Siempre en modo AGV para esta versión
steering_angle_var = None
last_steering_angle = 0


# --- FUNCIONES ---
def visualize_agv_control(image, centerline, steering_angle):
   """Visualiza el control del AGV"""
   if centerline is None:
       return image
  
   try:
       # Crear copia de la imagen
       overlay = image.copy()
       h, w = overlay.shape[:2]
      
       # Dibujar línea central (verde)
       for i in range(len(centerline) - 1):
           cv2.line(overlay, centerline[i], centerline[i+1], (0, 255, 0), 4)
      
       # Dibujar centro de imagen (azul)
       cv2.line(overlay, (w//2, 0), (w//2, h), (255, 0, 0), 2)
      
       # Dibujar dirección steering (rojo)
       center_bottom = (w//2, h - 60)
       steering_length = 80
       angle_rad = np.radians(steering_angle)
       steering_x = int(center_bottom[0] + steering_length * np.sin(angle_rad))
       steering_y = int(center_bottom[1] - steering_length * np.cos(angle_rad))
      
       cv2.arrowedLine(overlay, center_bottom, (steering_x, steering_y), (0, 0, 255), 5)
      
       # Textos informativos
       cv2.putText(overlay, f'Steering: {steering_angle:.1f}°',
                  (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
      
       # Velocidades de motor simuladas
       left_speed = 0.5 - (steering_angle / 30.0) * 0.3
       right_speed = 0.5 + (steering_angle / 30.0) * 0.3
       cv2.putText(overlay, f'Motor L: {left_speed:.2f} R: {right_speed:.2f}',
                  (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
      
       # Información adicional
       cv2.putText(overlay, f'Mode: AGV Control',
                  (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
       cv2.putText(overlay, f'Kp:{agv_controller.kp} Ki:{agv_controller.ki} Kd:{agv_controller.kd}',
                  (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
      
       return overlay
      
   except Exception as e:
       print(f"❌ Error en visualización: {e}")
       return image


def show_menu():
   """Muestra el menú principal"""
   print("\n" + "="*50)
   print("🚗 AGV NAVIGATION CONTROL - macOS")
   print("="*50)
   print("1. 📷 Procesar imagen")
   print("2. 🎥 Procesar video")
   print("3. 📹 Usar webcam")
   print("4. ⚙️  Ajustar parámetros PID")
   print("5. 📊 Mostrar estado actual")
   print("6. ❌ Salir")
   print("="*50)


def adjust_parameters():
   """Permite ajustar parámetros del controlador"""
   print("\n🎛️  AJUSTE DE PARÁMETROS PID")
   print("-" * 30)
   print(f"Valores actuales:")
   print(f"Kp: {agv_controller.kp}")
   print(f"Ki: {agv_controller.ki}")
   print(f"Kd: {agv_controller.kd}")
   print(f"Max Angle: {agv_controller.max_steering_angle}°")
   print(f"Alpha: {agv_controller.alpha}")
   print(f"Vel Limit: {agv_controller.velocity_limit}°/frame")
  
   print("\nIngresa nuevos valores (Enter para mantener actual):")
  
   try:
       kp_input = input(f"Kp [{agv_controller.kp}]: ").strip()
       kp = float(kp_input) if kp_input else None
      
       ki_input = input(f"Ki [{agv_controller.ki}]: ").strip()
       ki = float(ki_input) if ki_input else None
      
       kd_input = input(f"Kd [{agv_controller.kd}]: ").strip()
       kd = float(kd_input) if kd_input else None
      
       max_angle_input = input(f"Max Angle [{agv_controller.max_steering_angle}]: ").strip()
       max_angle = float(max_angle_input) if max_angle_input else None
      
       alpha_input = input(f"Alpha [{agv_controller.alpha}]: ").strip()
       alpha = float(alpha_input) if alpha_input else None
      
       vel_limit_input = input(f"Vel Limit [{agv_controller.velocity_limit}]: ").strip()
       vel_limit = float(vel_limit_input) if vel_limit_input else None
      
       agv_controller.update_params(kp, ki, kd, max_angle, alpha, vel_limit)
      
   except ValueError:
       print("❌ Error: Valores inválidos")


def show_status():
   """Muestra el estado actual del sistema"""
   print("\n📊 ESTADO DEL SISTEMA AGV")
   print("-" * 40)
   print(f"🤖 Modo AGV: {'✅ ACTIVO' if agv_mode else '❌ INACTIVO'}")
   print(f"🎯 Último Steering: {last_steering_angle:.1f}°")
   print(f"⚙️  Parámetros PID:")
   print(f"   Kp: {agv_controller.kp}")
   print(f"   Ki: {agv_controller.ki}")
   print(f"   Kd: {agv_controller.kd}")
   print(f"🎚️  Suavizado:")
   print(f"   Alpha: {agv_controller.alpha}")
   print(f"   Vel Limit: {agv_controller.velocity_limit}°/frame")
   print(f"📏 Max Steering: {agv_controller.max_steering_angle}°")
   print(f"🧠 Modelo: {MODEL_PATH}")


def process_image():
   """Procesa una imagen individual"""
   print("\n📷 PROCESAMIENTO DE IMAGEN")
   print("Puedes arrastrar la imagen a la terminal o escribir la ruta")
  
   image_path = input("Ruta de la imagen: ").strip().replace("'", "").replace('"', '')
  
   if not os.path.exists(image_path):
       print(f"❌ Archivo no encontrado: {image_path}")
       return
  
   try:
       print("🔍 Cargando imagen...")
       img = cv2.imread(image_path)
       if img is None:
           print("❌ No se pudo cargar la imagen")
           return
      
       print("🤖 Procesando con YOLO...")
       results = model(img)[0]
      
       print("🎯 Calculando control AGV...")
       steering_angle, centerline, debug_info = agv_controller.compute_steering(img, results)
      
       global last_steering_angle
       last_steering_angle = steering_angle
      
       # Crear visualización
       annotated = results.plot()
       if centerline:
           annotated = visualize_agv_control(annotated, centerline, steering_angle)
      
       # Mostrar resultado
       cv2.imshow("AGV Navigation - Imagen", annotated)
       print("👀 Presiona cualquier tecla para cerrar la ventana")
       cv2.waitKey(0)
       cv2.destroyAllWindows()
      
       # Mostrar información detallada
       print(f"\n📊 RESULTADOS:")
       print(f"🎯 Steering Angle: {steering_angle:.1f}°")
       print(f"📈 Debug Info: {debug_info}")
      
   except Exception as e:
       print(f"❌ Error procesando imagen: {e}")


def process_video():
   """Procesa un video"""
   print("\n🎥 PROCESAMIENTO DE VIDEO")
  
   video_path = input("Ruta del video: ").strip().replace("'", "").replace('"', '')
  
   if not os.path.exists(video_path):
       print(f"❌ Archivo no encontrado: {video_path}")
       return
  
   try:
       print("🔍 Abriendo video...")
       cap = cv2.VideoCapture(video_path)
       if not cap.isOpened():
           print("❌ No se pudo abrir el video")
           return
      
       print("🎬 Procesando video... (presiona 'q' para salir)")
       print("🎛️  Controles: 'q'=salir, 'p'=pausar, ESPACIO=continuar")
      
       frame_count = 0
       paused = False
      
       while True:
           if not paused:
               ret, frame = cap.read()
               if not ret:
                   print("✅ Video terminado")
                   break
              
               frame_count += 1
              
               # Procesar cada frame
               results = model(frame)[0]
               steering_angle, centerline, debug_info = agv_controller.compute_steering(frame, results)
              
               global last_steering_angle
               last_steering_angle = steering_angle
              
               # Mostrar info cada 30 frames
               if frame_count % 30 == 0:
                   print(f"🎬 Frame: {frame_count}, Steering: {steering_angle:.1f}°, Conf: {debug_info.get('confidence', 0):.2f}")
              
               # Crear visualización
               annotated = results.plot()
               if centerline:
                   annotated = visualize_agv_control(annotated, centerline, steering_angle)
              
               cv2.imshow("AGV Navigation - Video", annotated)
          
           # Manejar teclas
           key = cv2.waitKey(30) & 0xFF
           if key == ord('q'):
               break
           elif key == ord('p'):
               paused = not paused
               print(f"⏸️  Video {'pausado' if paused else 'reanudado'}")
           elif key == ord(' '):
               paused = False
      
       cap.release()
       cv2.destroyAllWindows()
       print(f"📊 Procesados {frame_count} frames")
      
   except Exception as e:
       print(f"❌ Error procesando video: {e}")


def process_webcam():
   """Usa la webcam en tiempo real"""
   print("\n📹 WEBCAM EN TIEMPO REAL")
  
   try:
       print("🔍 Iniciando webcam...")
       cap = cv2.VideoCapture(0)
       if not cap.isOpened():
           print("❌ No se pudo abrir la webcam")
           return
      
       print("📷 Webcam activa... (presiona 'q' para salir)")
       print("🎛️  Controles: 'q'=salir, 'r'=reset controlador")
      
       frame_count = 0
      
       while True:
           ret, frame = cap.read()
           if not ret:
               print("❌ No se pudo leer frame de webcam")
               break
          
           frame_count += 1
          
           # Procesar frame
           results = model(frame)[0]
           steering_angle, centerline, debug_info = agv_controller.compute_steering(frame, results)
          
           global last_steering_angle
           last_steering_angle = steering_angle
          
           # Mostrar info cada 60 frames (aprox cada 2 segundos)
           if frame_count % 60 == 0:
               print(f"📹 Frame: {frame_count}, Steering: {steering_angle:.1f}°")
          
           # Crear visualización
           annotated = results.plot()
           if centerline:
               annotated = visualize_agv_control(annotated, centerline, steering_angle)
          
           cv2.imshow("AGV Navigation - Webcam", annotated)
          
           # Manejar teclas
           key = cv2.waitKey(1) & 0xFF
           if key == ord('q'):
               break
           elif key == ord('r'):
               agv_controller.reset()
               print("🔄 Controlador reiniciado")
      
       cap.release()
       cv2.destroyAllWindows()
       print(f"📊 Procesados {frame_count} frames de webcam")
      
   except Exception as e:
       print(f"❌ Error con webcam: {e}")


def main():
   """Función principal con menú interactivo"""
   print("🚀 Iniciando AGV Navigation Control para macOS...")
  
   if agv_controller is None:
       print("❌ Error: No se pudo inicializar el controlador AGV")
       return
  
   while True:
       show_menu()
      
       try:
           choice = input("\nElige una opción (1-6): ").strip()
          
           if choice == "1":
               process_image()
           elif choice == "2":
               process_video()
           elif choice == "3":
               process_webcam()
           elif choice == "4":
               adjust_parameters()
           elif choice == "5":
               show_status()
           elif choice == "6":
               print("👋 ¡Hasta luego!")
               break
           else:
               print("❌ Opción inválida. Usa números del 1 al 6.")
              
       except KeyboardInterrupt:
           print("\n👋 Interrumpido por usuario. ¡Hasta luego!")
           break
       except Exception as e:
           print(f"❌ Error inesperado: {e}")


if __name__ == "__main__":
   main()
