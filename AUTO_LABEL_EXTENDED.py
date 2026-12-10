import cv2
import numpy as np
import os
import sys
import torch
import urllib.request
from tqdm import tqdm

try:
    # Tenta importar o SAM 2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    print("[ERRO] SAM 2 não instalado ou não encontrado.")
    sys.exit(1)

try:
    # Tenta importar o YOLOv8
    from ultralytics import YOLO
except ImportError:
    print("[ERRO] Ultralytics (YOLO) não instalado. Rode: pip install ultralytics")
    sys.exit(1)

# --- CONFIGURAÇÕES ---
# Define o diretório base como o local onde o script está sendo executado.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT = os.path.join(BASE_DIR, "checkpoints", "sam2_hiera_large.pt")
MODEL_CFG = "sam2_hiera_l.yaml" 
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "pontoporiadetector.pt")

class SAMAutoLabeler:
    # --- Constantes de Cor (BGR) ---
    COLOR_POSITIVE_POINT = (0, 255, 0)      # Verde
    COLOR_NEGATIVE_POINT = (0, 0, 255)      # Vermelho
    COLOR_MASK = np.array([0, 255, 255], dtype=np.uint8) # Amarelo
    COLOR_PREVIEW_BOX = (255, 0, 255)     # Magenta
    COLOR_SAVED_BOX = (255, 0, 0)         # Azul (Caixas Finais)
    COLOR_YOLO_BOX = (0, 165, 255)        # Laranja (Sugestões IA)
    COLOR_PROMPT_TEXT = (0, 0, 255)       # Vermelho
    COLOR_PROMPT_OUTLINE = (0, 0, 0)      # Preto

    def __init__(self, images_dir: str, labels_dir: str):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        # Cria a pasta de pré-anotação no mesmo nível da pasta de labels
        self.preannot_dir = os.path.join(os.path.dirname(self.labels_dir), "preannot_labels")
        os.makedirs(self.preannot_dir, exist_ok=True)
        
        self.window_name = "Rotulador PRO | (Y)Aceita IA (C)Limpa IA | (S)Salvar SAM (Z)Desfazer | (D)Prox (A)Ant"
        
        # 1. Roda a IA do YOLO nas imagens pendentes antes de iniciar a UI
        self._generate_yolo_preannotations()

        # 2. Inicializa o SAM2
        self.predictor = self._setup_predictor()
        self.all_images, self.current_index = self._load_image_list()
        self.total_images = len(self.all_images)

        # Estado da imagem atual
        self.image = None
        self.image_name = None
        self.image_display = None
        self.click_points = []
        self.click_labels = []
        self.current_mask = None
        
        self.saved_bboxes_for_image = []  # Caixas oficiais (Azul)
        self.yolo_bboxes_for_image = []   # Caixas sugeridas pela IA (Laranja)

    def _generate_yolo_preannotations(self):
        """Roda o YOLOv8 nas imagens que ainda não possuem label final nem pré-anotação."""
        if not os.path.exists(YOLO_MODEL_PATH):
            print(f"[AVISO] Modelo YOLO não encontrado em: {YOLO_MODEL_PATH}")
            print("[INFO] O sistema funcionará apenas com o SAM2 manual.")
            return

        all_images = [f for f in os.listdir(self.images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        pendentes = []
        
        for img in all_images:
            base_name = os.path.splitext(img)[0]
            txt_final = os.path.join(self.labels_dir, f"{base_name}.txt")
            txt_pre = os.path.join(self.preannot_dir, f"{base_name}.txt")
            
            if not os.path.exists(txt_final) and not os.path.exists(txt_pre):
                pendentes.append(img)
                
        if not pendentes:
            print("[INFO] IA YOLO: Nenhuma imagem nova pendente de pré-anotação.")
            return

        print(f"\n[INFO] IA YOLO: Gerando pré-anotações para {len(pendentes)} novas imagens...")
        device = "mps" if torch.backends.mps.is_available() else "cuda:0" if torch.cuda.is_available() else "cpu"
        yolo_model = YOLO(YOLO_MODEL_PATH)
        yolo_model.to(device)

        for img_name in tqdm(pendentes, desc="Processando lote de Sugestões"):
            img_path = os.path.join(self.images_dir, img_name)
            base_name = os.path.splitext(img_name)[0]
            txt_pre = os.path.join(self.preannot_dir, f"{base_name}.txt")
            
            # conf=0.15 para capturar o máximo possível (falsos positivos vc limpa com a tecla C)
            results = yolo_model(img_path, imgsz=640, conf=0.15, verbose=False)
            
            linhas_yolo = []
            for box in results[0].boxes:
                # Extrai normalizado
                x, y, w, h = box.xywhn.cpu().numpy()[0]
                linhas_yolo.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                
            with open(txt_pre, "w") as f:
                if linhas_yolo:
                    f.write("\n".join(linhas_yolo) + "\n")
        print("[SUCESSO] IA YOLO: Rascunhos gerados com sucesso!\n")

    def _setup_predictor(self):
        """Prepara o ambiente, baixa o modelo se necessário e inicializa o preditor do SAM2."""
        os.makedirs(self.labels_dir, exist_ok=True)
        
        if not os.path.exists(CHECKPOINT):
            print(f"[AVISO] Checkpoint não encontrado em: {CHECKPOINT}")
            print("[INFO] Baixando o modelo automaticamente (pode demorar um pouco)...")
            checkpoint_dir = os.path.dirname(CHECKPOINT)
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"
            try:
                import ssl
                context = ssl._create_unverified_context()
                with urllib.request.urlopen(url, context=context) as response, open(CHECKPOINT, 'wb') as out_file:
                    print("[INFO] Baixando... (o tamanho é ~3.4GB, pode levar vários minutos)")
                    chunk_size = 8192
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        out_file.write(chunk)
                print("[INFO] Download do modelo concluído com sucesso.")
            except Exception as e:
                print(f"[ERRO] Falha no download do modelo: {e}")
                sys.exit(1)

        print("[INFO] Carregando SAM 2...")
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"[INFO] Usando dispositivo para o SAM2: {device}")
        sam2_model = build_sam2(MODEL_CFG, CHECKPOINT, device=device)
        return SAM2ImagePredictor(sam2_model)

    def _load_image_list(self):
        """Carrega todas as imagens, encontra o primeiro índice não rotulado para iniciar."""
        if not os.path.exists(self.images_dir):
            print(f"[ERRO] Pasta de imagens não encontrada: {self.images_dir}")
            sys.exit(1)
        
        all_images = sorted([f for f in os.listdir(self.images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        if not all_images:
            return [], 0

        start_index = 0
        annotated_count = 0
        found_first_unlabeled = False
        for i, img_name in enumerate(all_images):
            txt_name = os.path.splitext(img_name)[0] + ".txt"
            if os.path.exists(os.path.join(self.labels_dir, txt_name)):
                annotated_count += 1
            elif not found_first_unlabeled:
                start_index = i
                found_first_unlabeled = True

        print(f"[INFO] Total de imagens na pasta: {len(all_images)}")
        print(f"[INFO] Imagens já rotuladas: {annotated_count}")
        print(f"[INFO] Iniciando na imagem: '{all_images[start_index]}'")
        return all_images, start_index

    def _mouse_callback(self, event, x, y, flags, param):
        """Processa os cliques do mouse para adicionar pontos positivos (objeto) e negativos (fundo)."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click_points.append([x, y])
            self.click_labels.append(1)
            self._update_mask()
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.click_points.append([x, y])
            self.click_labels.append(0)
            self._update_mask()

    def _update_mask(self):
        """Chama o preditor do SAM com os pontos atuais e atualiza a máscara na tela."""
        if not self.click_points:
            self._update_display()
            return

        masks, _, _ = self.predictor.predict(
            point_coords=np.array(self.click_points),
            point_labels=np.array(self.click_labels),
            multimask_output=False,
        )
        self.current_mask = (masks[0] > 0).astype(np.uint8)
        self._update_display()

    def _update_display(self):
        """Redesenha a tela com a imagem, a máscara atual, os pontos, e as Caixas (IA e SAM)."""
        self.image_display = self.image.copy()
        img_h, img_w = self.image_display.shape[:2]
        
        # Desenha a máscara atual (se existir)
        if self.current_mask is not None:
            mask_image = self.current_mask.reshape(*self.current_mask.shape, 1) * self.COLOR_MASK
            self.image_display = cv2.addWeighted(self.image_display, 1, mask_image, 0.5, 0)
            contours, _ = cv2.findContours(self.current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(self.image_display, (x, y), (x + w, y + h), self.COLOR_PREVIEW_BOX, 2)

        # Desenha os pontos de clique do SAM
        for pt, lbl in zip(self.click_points, self.click_labels):
            color = self.COLOR_POSITIVE_POINT if lbl == 1 else self.COLOR_NEGATIVE_POINT
            cv2.circle(self.image_display, tuple(pt), 5, color, -1)
        
        # Adiciona contador de progresso
        progress_text = f"{self.current_index + 1}/{self.total_images} | {self.image_name}"
        cv2.putText(self.image_display, progress_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(self.image_display, progress_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # Desenha as Sugestões do YOLO (Laranja)
        for bbox in self.yolo_bboxes_for_image:
            _, x_center, y_center, w, h = map(float, bbox.split())
            x1, y1 = int((x_center - w / 2) * img_w), int((y_center - h / 2) * img_h)
            x2, y2 = int((x_center + w / 2) * img_w), int((y_center + h / 2) * img_h)
            cv2.rectangle(self.image_display, (x1, y1), (x2, y2), self.COLOR_YOLO_BOX, 2)
            cv2.putText(self.image_display, "YOLO (Y)Aceitar", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_YOLO_BOX, 2)

        # Desenha as caixas Oficiais já salvas (Azul)
        for bbox in self.saved_bboxes_for_image:
            _, x_center, y_center, w, h = map(float, bbox.split())
            x1, y1 = int((x_center - w / 2) * img_w), int((y_center - h / 2) * img_h)
            x2, y2 = int((x_center + w / 2) * img_w), int((y_center + h / 2) * img_h)
            cv2.rectangle(self.image_display, (x1, y1), (x2, y2), self.COLOR_SAVED_BOX, 2)

        cv2.imshow(self.window_name, self.image_display)

    def _reset_clicks(self):
        """Limpa os pontos e a máscara atual do SAM."""
        self.click_points = []
        self.click_labels = []
        self.current_mask = None
        self._update_display()

    def _save_current_object(self):
        """Converte a máscara atual em uma bounding box no formato YOLO e armazena (Azul)."""
        if self.current_mask is None:
            return
        contours, _ = cv2.findContours(self.current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        img_h, img_w = self.image.shape[:2]
        line = f"0 {(x + w / 2) / img_w:.6f} {(y + h / 2) / img_h:.6f} {w / img_w:.6f} {h / img_h:.6f}"
        
        self.saved_bboxes_for_image.append(line)
        print(f" [INFO] Caixa do SAM salva. Total oficial: {len(self.saved_bboxes_for_image)}")
        self._reset_clicks()

    def _write_label_file(self):
        """Escreve as bounding boxes armazenadas (Azuis) em um arquivo .txt final."""
        txt_name = os.path.splitext(self.image_name)[0] + ".txt"
        txt_path = os.path.join(self.labels_dir, txt_name)
        with open(txt_path, "w") as f:
            if self.saved_bboxes_for_image:
                f.write("\n".join(self.saved_bboxes_for_image))

    def _undo_last_saved_object(self):
        if self.saved_bboxes_for_image:
            self.saved_bboxes_for_image.pop()
            self._update_display()

    def _delete_current_image(self):
        """Exclui o arquivo da imagem atual do disco, com confirmação."""
        delete_prompt_img = self.image_display.copy()
        prompt_text = "Excluir? (Y/N)"
        (w, h), _ = cv2.getTextSize(prompt_text, cv2.FONT_HERSHEY_SIMPLEX, 2, 5)
        img_h, img_w, _ = delete_prompt_img.shape
        pt = (int(img_w/2 - w/2), int(img_h/2))
        cv2.putText(delete_prompt_img, prompt_text, pt, cv2.FONT_HERSHEY_SIMPLEX, 2, self.COLOR_PROMPT_OUTLINE, 8, cv2.LINE_AA)
        cv2.putText(delete_prompt_img, prompt_text, pt, cv2.FONT_HERSHEY_SIMPLEX, 2, self.COLOR_PROMPT_TEXT, 5, cv2.LINE_AA)
        cv2.imshow(self.window_name, delete_prompt_img)
        
        if (cv2.waitKey(0) & 0xFF) not in [ord('y'), ord('Y')]:
            self._update_display()
            return False
        try:
            os.remove(os.path.join(self.images_dir, self.image_name))
            self.all_images.pop(self.current_index)
            self.total_images = len(self.all_images)
            return True
        except OSError:
            self._update_display()
            return False

    def _load_labels_for_image(self):
        """Carrega caixas Finais (Azuis) e Rascunhos da IA (Laranjas)."""
        self.saved_bboxes_for_image = []  
        self.yolo_bboxes_for_image = []
        
        base_name = os.path.splitext(self.image_name)[0]
        txt_final = os.path.join(self.labels_dir, f"{base_name}.txt")
        txt_pre = os.path.join(self.preannot_dir, f"{base_name}.txt")

        # Caixas Oficiais
        if os.path.exists(txt_final):
            with open(txt_final, "r") as f:
                self.saved_bboxes_for_image = [line.strip() for line in f if line.strip()]
                
        # Caixas da IA
        if os.path.exists(txt_pre):
            with open(txt_pre, "r") as f:
                self.yolo_bboxes_for_image = [line.strip() for line in f if line.strip()]

    def run(self):
        if not self.all_images:
            return

        print("\n--- INSTRUÇÕES DO AUTO-LABEL PRO ---")
        print(" -> Tecla 'Y': Aceita as sugestões da IA (Laranjas viram Azuis)")
        print(" -> Tecla 'C': Limpa/Rejeita as sugestões da IA na imagem")
        print(" -> Clique Esq/Dir: Usa o SAM2 para desenhar uma nova caixa")
        print(" -> Tecla 'S': Salva a caixa do SAM2 atual")
        print(" -> Tecla 'Z': Desfaz a última caixa salva (Azul)")
        print(" -> Tecla 'D': Vai para a PRÓXIMA imagem (Salva o .txt)")
        print(" -> Tecla 'A': Vai para a imagem ANTERIOR")
        print(" -> Tecla 'X': Exclui a imagem do dataset")
        print(" -> Tecla 'R': Reseta cliques atuais do SAM")
        print(" -> Tecla 'Q': Sair")
        print("------------------------------------\n")

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        while 0 <= self.current_index < self.total_images:
            self.image_name = self.all_images[self.current_index]
            img_path = os.path.join(self.images_dir, self.image_name)
            self.image = cv2.imread(img_path)

            if self.image is None:
                self.current_index += 1
                continue

            self.predictor.set_image(self.image)
            self._load_labels_for_image()
            self._reset_clicks()

            while True:
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    self._write_label_file()
                    cv2.destroyAllWindows()
                    print("[INFO] Programa encerrado.")
                    return
                elif key == ord('y'): # Aceitar IA
                    self.saved_bboxes_for_image.extend(self.yolo_bboxes_for_image)
                    self.yolo_bboxes_for_image.clear()
                    self._update_display()
                elif key == ord('c'): # Limpar IA
                    self.yolo_bboxes_for_image.clear()
                    self._update_display()
                elif key == ord('r'):
                    self._reset_clicks()
                elif key == ord('s'):
                    self._save_current_object()
                elif key == ord('z'):
                    self._undo_last_saved_object()
                elif key == ord('x'):
                    if self._delete_current_image():
                        break
                elif key == ord('d'):
                    self._write_label_file()
                    self.current_index += 1
                    break
                elif key == ord('a'):
                    self._write_label_file()
                    self.current_index -= 1
                    break
        
        cv2.destroyAllWindows()
        print("[INFO] Rotulagem finalizada!")

def main():
    print("=" * 50)
    print("ROTULADOR AUTOMATIZADO PRO (SAM2 + YOLOv8)")
    print("=" * 50)
    try:
        images_input = input("\n1. Caminho da pasta de IMAGENS:\n-> ").strip("\'\" ")
        if not images_input or not os.path.isdir(images_input):
            print("\n[ERRO] Caminho inválido.")
            sys.exit(1)

        labels_input = input("\n2. Caminho de DESTINO para as legendas (labels):\n-> ").strip("\'\" ")
        if not labels_input:
            print("\n[ERRO] Caminho inválido.")
            sys.exit(1)

        labeler = SAMAutoLabeler(images_dir=images_input, labels_dir=labels_input)
        labeler.run()

    except KeyboardInterrupt:
        print("\n\n[AVISO] Operação interrompida pelo usuário.")
        sys.exit(0)

if __name__ == "__main__":
    main()