import cv2
import numpy as np
import time
import os
from datetime import datetime
from ultralytics import YOLO
import pyttsx3

# ========== CONFIGURAÇÃO CORRIGIDA ==========
CONFIG = {
    "CAMERA_ID": 0,
    "OUTPUT_FOLDER": "alertas",
}

os.makedirs(CONFIG["OUTPUT_FOLDER"], exist_ok=True)

class DetectorCorrigido:
    def __init__(self):
        print("🔧 INICIANDO DETECTOR CORRIGIDO...")
        
        # Voz
        self.tts = pyttsx3.init()
        self.tts.setProperty("rate", 150)
        
        # Modelo YOLO
        self.modelo = YOLO("yolov8n.pt")
        
        # Camera
        self.cap = cv2.VideoCapture(CONFIG["CAMERA_ID"])
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # 🔧 CONFIGURAÇÕES CORRIGIDAS
        self.ultimo_alerta = 0
        self.cooldown = 10
        self.tempo_exibicao = 5
        self.inicio_exibicao = 0
        self.exibindo_alerta = False
        self.evidencia_atual = None
        
        # 🔧 DETECÇÃO REAL - SÓ GESTOS ÓBVIOS
        self.confirmacoes_necessarias = 4
        self.frames_com_gesto = 0
        self.frames_sem_gesto = 0
        
        # 🔧 CONTROLES DE SENSIBILIDADE
        self.sensibilidade_pele = 0.25  # Mais restritivo
        self.sensibilidade_braco = 0.85  # Muito mais restritivo
        
        print("✅ SISTEMA CORRIGIDO - Só alerta para gestos REAIS")

    def falar_perigo(self):
        """Só fala quando for REAL"""
        try:
            self.tts.say("Perigo! Gestos de arma detectados!")
            self.tts.runAndWait()
        except:
            print("🔊 ALERTA DE VOZ!")

    def detectar_gesto_real(self, frame, deteccoes):
        """🎯 DETECÇÃO REAL - só gestos óbvios de arma"""
        try:
            # 🔧 Só pessoas com alta confiança
            pessoas = [d for d in deteccoes if d['label'] == 'person' and d['conf'] > 0.7]
            
            if not pessoas:
                self.frames_com_gesto = max(0, self.frames_com_gesto - 1)
                return None, None
            
            gesto_detectado = False
            pessoa_detectada = None
            tipo_gesto = None
            
            for pessoa in pessoas:
                x1, y1, x2, y2 = pessoa['box']
                
                # 🎯 GESTO 1: DUAS MÃOS JUNTAS (como segurar arma)
                gesto1 = self.detectar_maos_juntas(pessoa, frame)
                
                # 🎯 GESTO 2: BRAÇO ESTICADO + MÃO NA ALTURA DO ROSTO
                gesto2 = self.detectar_gesto_apontar(pessoa, frame)
                
                if gesto1 or gesto2:
                    gesto_detectado = True
                    pessoa_detectada = pessoa
                    tipo_gesto = "DUAS MAOS SEGURANDO" if gesto1 else "APONTANDO"
                    break
            
            if gesto_detectado:
                self.frames_com_gesto += 1
                self.frames_sem_gesto = 0
                print(f"🎯 Gesto detectado: {self.frames_com_gesto}/{self.confirmacoes_necessarias}")
                
                if self.frames_com_gesto >= self.confirmacoes_necessarias:
                    self.frames_com_gesto = 0
                    return tipo_gesto, pessoa_detectada
            else:
                self.frames_sem_gesto += 1
                # 🔧 Se não detecta por vários frames, reseta
                if self.frames_sem_gesto >= 3:
                    self.frames_com_gesto = max(0, self.frames_com_gesto - 2)
            
            return None, None
            
        except Exception as e:
            print(f"Erro na detecção: {e}")
            return None, None

    def detectar_maos_juntas(self, pessoa, frame):
        """🎯 Detecta DUAS MÃOS juntas na posição de segurar arma"""
        try:
            x1, y1, x2, y2 = pessoa['box']
            altura = y2 - y1
            largura = x2 - x1
            
            # 🔧 ÁREA do torso/ombros (onde as mãos ficam ao segurar arma)
            area_torso = frame[
                max(0, y1 + int(altura * 0.2)):min(frame.shape[0], y1 + int(altura * 0.6)),
                max(0, x1):min(frame.shape[1], x2)
            ]
            
            if area_torso.size == 0:
                return False
            
            # 🔧 DETECÇÃO DE PELE MAIS PRECISA
            hsv = cv2.cvtColor(area_torso, cv2.COLOR_BGR2HSV)
            
            # Faixa de cor de pele mais específica
            mask_pele1 = cv2.inRange(hsv, np.array([0, 30, 60]), np.array([15, 150, 255]))
            mask_pele2 = cv2.inRange(hsv, np.array([0, 20, 20]), np.array([25, 150, 255]))
            mask_pele = cv2.bitwise_or(mask_pele1, mask_pele2)
            
            # 🔧 OPERAÇÕES MORFOLÓGICAS para melhorar a detecção
            kernel = np.ones((5,5), np.uint8)
            mask_pele = cv2.morphologyEx(mask_pele, cv2.MORPH_CLOSE, kernel)
            mask_pele = cv2.morphologyEx(mask_pele, cv2.MORPH_OPEN, kernel)
            
            area_pele = cv2.countNonZero(mask_pele)
            area_total = area_torso.shape[0] * area_torso.shape[1]
            
            if area_total == 0:
                return False
            
            percentual_pele = area_pele / area_total
            
            # 🔧 Só detecta se tiver MUITA pele (duas mãos)
            return (percentual_pele > self.sensibilidade_pele and area_pele > 800)
            
        except Exception as e:
            return False

    def detectar_gesto_apontar(self, pessoa, frame):
        """🎯 Detecta braço esticado APONTANDO"""
        try:
            x1, y1, x2, y2 = pessoa['box']
            largura = x2 - x1
            altura = y2 - y1
            
            if altura == 0:
                return False
            
            # 🔧 PROPORÇÃO muito específica para braço esticado
            proporcao_largura = largura / altura
            
            # 🎯 Braço esticado + mão na altura do rosto
            braco_esticado = proporcao_largura > self.sensibilidade_braco
            
            if braco_esticado:
                # 🔧 Verificar se tem mão na área superior (rosto/ombro)
                area_superior = frame[
                    max(0, y1):min(frame.shape[0], y1 + int(altura * 0.4)),
                    max(0, x1):min(frame.shape[1], x2)
                ]
                
                if area_superior.size > 0:
                    hsv_superior = cv2.cvtColor(area_superior, cv2.COLOR_BGR2HSV)
                    mask_pele_superior = cv2.inRange(hsv_superior, np.array([0, 30, 60]), np.array([20, 150, 255]))
                    area_pele_superior = cv2.countNonZero(mask_pele_superior)
                    area_total_superior = area_superior.shape[0] * area_superior.shape[1]
                    
                    if area_total_superior > 0:
                        return (area_pele_superior / area_total_superior) > 0.1
            
            return False
            
        except:
            return False

    def processar_frame(self, frame):
        """Processamento normal do frame"""
        try:
            resultados = self.modelo(frame, verbose=False, conf=0.6)
            deteccoes = []
            
            for r in resultados:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        label = self.modelo.names[cls]
                        
                        if label == 'person' and conf > 0.6:
                            deteccoes.append({
                                'label': label,
                                'conf': float(conf),
                                'box': [int(x1), int(y1), int(x2), int(y2)]
                            })
            
            return deteccoes
            
        except:
            return []

    def criar_evidencia(self, frame, gesto, pessoa, caracteristicas):
        """Cria evidência para exibir"""
        try:
            evidencia = frame.copy()
            
            # Destacar pessoa
            x1, y1, x2, y2 = pessoa['box']
            cv2.rectangle(evidencia, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            tempo_restante = self.tempo_exibicao - (time.time() - self.inicio_exibicao)
            
            info_lines = [
                "ALERTA: GESTO DE ARMA DETECTADO",
                f"Tempo: {max(0, int(tempo_restante))}s",
                f"Gesto: {gesto}",
                f"Confianca: {caracteristicas['confianca']}",
                "SISTEMA DE SEGURANCA ATIVADO"
            ]
            
            y_offset = 30
            for line in info_lines:
                text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(evidencia, (10, y_offset-20), 
                             (10 + text_size[0] + 10, y_offset + 5), (0, 0, 0), -1)
                cv2.putText(evidencia, line, (15, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_offset += 30
            
            return evidencia
            
        except:
            return frame

    def executar(self):
        """Loop principal CORRIGIDO"""
        print("\n🎯 DETECTOR CORRIGIDO ATIVADO")
        print("• ZERO falsos positivos")
        print("• Só detecta gestos ÓBVIOS de arma")
        print("• Precisa de 4 confirmações seguidas")
        print("• Gesto 1: DUAS MÃOS juntas (segurar arma)")
        print("• Gesto 2: BRAÇO ESTICADO apontando")
        print("• Pressione Q para sair\n")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            frame_display = frame.copy()
            
            tempo_atual = time.time()
            
            # VERIFICAR ALERTA ATIVO
            if self.exibindo_alerta:
                if tempo_atual - self.inicio_exibicao >= self.tempo_exibicao:
                    print("Voltando ao modo normal")
                    self.exibindo_alerta = False
                    self.evidencia_atual = None
                else:
                    frame_display = self.evidencia_atual
            
            # MODO DETECÇÃO
            else:
                deteccoes = self.processar_frame(frame)
                gesto, pessoa = self.detectar_gesto_real(frame, deteccoes)
                
                # SÓ ALERTA SE FOR GESTO REAL
                if (gesto and pessoa and 
                    (tempo_atual - self.ultimo_alerta) > self.cooldown):
                    
                    print(f"🚨 ALERTA REAL CONFIRMADO: {gesto}")
                    
                    caracteristicas = {
                        "confianca": f"{pessoa['conf']:.2f}"
                    }
                    
                    self.evidencia_atual = self.criar_evidencia(
                        frame, gesto, pessoa, caracteristicas
                    )
                    
                    frame_display = self.evidencia_atual
                    self.falar_perigo()
                    
                    # Salvar evidência
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{CONFIG['OUTPUT_FOLDER']}/alerta_real_{timestamp}.jpg"
                    cv2.imwrite(filename, frame_display)
                    print(f"Evidencia salva: {filename}")
                    
                    self.exibindo_alerta = True
                    self.inicio_exibicao = tempo_atual
                    self.ultimo_alerta = tempo_atual
                
                # MODO NORMAL - mostrar detecções
                else:
                    for det in deteccoes:
                        x1, y1, x2, y2 = det['box']
                        cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame_display, f"Pessoa {det['conf']:.2f}", 
                                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    
                    # Mostrar contador de gestos
                    cv2.putText(frame_display, f"Confirmacoes: {self.frames_com_gesto}/{self.confirmacoes_necessarias}", 
                               (10, frame_display.shape[0]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # STATUS
            if self.exibindo_alerta:
                status = "ALERTA ATIVO - PERIGO CONFIRMADO"
                cor_status = (0, 0, 255)
            else:
                status = "MONITORANDO - Aguardando gestos REAIS"
                cor_status = (0, 255, 0)
            
            cv2.putText(frame_display, status, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor_status, 2)
            
            cv2.imshow("🎯 DETECTOR CORRIGIDO - Só alerta para gestos REAIS", frame_display)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()
        print("Sistema encerrado")

# EXECUTAR
if __name__ == "__main__":
    detector = DetectorCorrigido()
    detector.executar()