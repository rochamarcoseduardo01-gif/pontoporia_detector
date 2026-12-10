import cv2
import numpy as np
import os
import re
import sys
import torch
import urllib.request

try:
    # Tenta importar o SAM 2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    print("[ERRO] SAM 2 não instalado ou não encontrado.")
    sys.exit(1)

# --- CONFIGURAÇÕES ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT = os.path.join(BASE_DIR, "checkpoints", "sam2_hiera_large.pt")
MODEL_CFG = "sam2_hiera_l.yaml"


class SAMAutoLabeler:
    # --- Constantes de Cor (BGR) ---
    COLOR_POSITIVE_POINT = (0, 255, 0)                      # Verde
    COLOR_NEGATIVE_POINT = (0, 0, 255)                      # Vermelho
    COLOR_MASK = np.array([0, 255, 255], dtype=np.uint8)    # Amarelo
    COLOR_PREVIEW_BOX = (255, 0, 255)                       # Magenta
    COLOR_SAVED_BOX = (255, 0, 0)                           # Azul 
    COLOR_YOLO_BOX = (0, 165, 255)                          # Laranja 

    def __init__(self, images_dir: str, labels_dir: str, target_frame: str = ""):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.target_frame = target_frame.strip()

        # Mapeia a pasta de pré-anotações no mesmo nível da pasta labels
        self.preannot_dir = os.path.join(os.path.dirname(self.labels_dir), "preannot_labels")
        os.makedirs(self.preannot_dir, exist_ok=True)

        self.window_name = "Rotulador SAM2 + IA | (Y)Aceita IA (C)Limpa IA | (S)Salva SAM | (D)Prox (A)Ant (Q)Sair"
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
        self.yolo_bboxes_for_image = []   # Caixas sugeridas pelo YOLO (Laranja)

        # Trava de segurança para navegação
        self.imagem_modificada = False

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
                with urllib.request.urlopen(url, context=context) as response, open(CHECKPOINT, "wb") as out_file:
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
        print(f"[INFO] Usando dispositivo: {device}")
        sam2_model = build_sam2(MODEL_CFG, CHECKPOINT, device=device)
        return SAM2ImagePredictor(sam2_model)

    def _has_real_annotations(self, txt_path: str) -> bool:
        """Verifica se o arquivo .txt existe e contém pelo menos uma linha de anotação válida."""
        if not os.path.exists(txt_path):
            return False
        try:
            with open(txt_path, "r") as f:
                return any(line.strip() for line in f)
        except Exception:
            return False

    def _find_target_frame_index(self, all_images: list) -> int:
        """Busca o índice do frame solicitado pelo usuário."""
        digits_only = re.sub(r"\D", "", self.target_frame)
        padded_4 = digits_only.zfill(4) if digits_only else self.target_frame

        # 1. Busca exata por 'frame_XXXX' (ignorando extensão e maiúsculas/minúsculas)
        target_prefix = f"frame_{padded_4}".lower()
        for i, img_name in enumerate(all_images):
            stem = os.path.splitext(img_name)[0].lower()
            if stem == target_prefix or stem.endswith(f"_{padded_4}"):
                return i

        # 2. Busca por substring caso o nome tenha outro padrão
        for i, img_name in enumerate(all_images):
            if padded_4 in img_name or self.target_frame.lower() in img_name.lower():
                return i

        return -1

    def _load_image_list(self):
        """
        Carrega todas as imagens e define o ponto de partida:
        - Se o usuário digitou um frame, abre diretamente nele.
        - Se apertou Enter, localiza a ÚLTIMA imagem com anotação real e inicia na próxima.
        """
        if not os.path.exists(self.images_dir):
            print(f"[ERRO] Pasta de imagens não encontrada: {self.images_dir}")
            sys.exit(1)

        all_images = sorted([
            f for f in os.listdir(self.images_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        if not all_images:
            print(f"[AVISO] Nenhuma imagem encontrada em '{self.images_dir}'.")
            return [], 0

        # Conta quantos arquivos possuem anotação real e rastreia o último índice anotado
        annotated_count = 0
        last_annotated_index = -1

        for i, img_name in enumerate(all_images):
            txt_name = os.path.splitext(img_name)[0] + ".txt"
            txt_path = os.path.join(self.labels_dir, txt_name)
            if self._has_real_annotations(txt_path):
                annotated_count += 1
                last_annotated_index = i

        # Caso 1: Usuário especificou um número de frame no terminal
        if self.target_frame:
            found_idx = self._find_target_frame_index(all_images)
            if found_idx != -1:
                start_index = found_idx
                print(f"[INFO] Salto manual solicitado para: '{all_images[start_index]}'")
            else:
                print(f"[AVISO] Frame '{self.target_frame}' não encontrado. Usando retomada automática...")
                start_index = min(last_annotated_index + 1, len(all_images) - 1) if last_annotated_index >= 0 else 0
        # Caso 2: Usuário apertou Enter -> vai para a próxima imagem após a última anotação real
        else:
            if last_annotated_index >= 0:
                if last_annotated_index + 1 < len(all_images):
                    start_index = last_annotated_index + 1
                    print(f"[INFO] Última anotação encontrada em: '{all_images[last_annotated_index]}'")
                else:
                    start_index = last_annotated_index
                    print(f"[INFO] Você já chegou ao final do lote em: '{all_images[start_index]}'")
            else:
                start_index = 0
                print("[INFO] Nenhuma anotação prévia encontrada. Iniciando do primeiro frame.")

        print(f"[INFO] Total de imagens na pasta: {len(all_images)}")
        print(f"[INFO] Imagens com anotações reais: {annotated_count}")
        print(f"[INFO] Abrindo na imagem: '{all_images[start_index]}'")
        return all_images, start_index

    def _mouse_callback(self, event, x, y, flags, param):
        """Processa os cliques do mouse para adicionar pontos positivos e negativos no SAM."""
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
        """Redesenha a tela com a imagem, máscara, pontos e caixas."""
        self.image_display = self.image.copy()
        img_h, img_w = self.image_display.shape[:2]

        # 1. Desenha a máscara atual do SAM (se existir)
        if self.current_mask is not None:
            mask_image = self.current_mask.reshape(*self.current_mask.shape, 1) * self.COLOR_MASK
            self.image_display = cv2.addWeighted(self.image_display, 1, mask_image, 0.5, 0)
            contours, _ = cv2.findContours(self.current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(self.image_display, (x, y), (x + w, y + h), self.COLOR_PREVIEW_BOX, 2)

        # 2. Desenha os pontos de clique do SAM
        for pt, lbl in zip(self.click_points, self.click_labels):
            color = self.COLOR_POSITIVE_POINT if lbl == 1 else self.COLOR_NEGATIVE_POINT
            cv2.circle(self.image_display, tuple(pt), 5, color, -1)

        # 3. Desenha as sugestões do YOLO (Laranja)
        for bbox in self.yolo_bboxes_for_image:
            _, x_center, y_center, w, h = map(float, bbox.split())
            x1 = int((x_center - w / 2) * img_w)
            y1 = int((y_center - h / 2) * img_h)
            x2 = int((x_center + w / 2) * img_w)
            y2 = int((y_center + h / 2) * img_h)
            cv2.rectangle(self.image_display, (x1, y1), (x2, y2), self.COLOR_YOLO_BOX, 2)
            cv2.putText(self.image_display, "YOLO", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_YOLO_BOX, 2)

        # 4. Desenha as caixas oficiais salvas (Azul)
        for bbox in self.saved_bboxes_for_image:
            _, x_center, y_center, w, h = map(float, bbox.split())
            x1 = int((x_center - w / 2) * img_w)
            y1 = int((y_center - h / 2) * img_h)
            x2 = int((x_center + w / 2) * img_w)
            y2 = int((y_center + h / 2) * img_h)
            cv2.rectangle(self.image_display, (x1, y1), (x2, y2), self.COLOR_SAVED_BOX, 2)

        # HUD / Contador
        progress_text = f"{self.current_index + 1}/{self.total_images} | {self.image_name}"
        cv2.putText(self.image_display, progress_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(self.image_display, progress_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(self.window_name, self.image_display)

    def _reset_clicks(self):
        """Limpa os pontos e a máscara atual do SAM."""
        self.click_points = []
        self.click_labels = []
        self.current_mask = None
        self._update_display()

    def _save_current_object(self):
        """(Tecla S) Salva a caixa delimitadora do SAM na lista final."""
        if self.current_mask is None:
            print(" [AVISO] Nenhuma máscara do SAM para salvar. Adicione pontos primeiro.")
            return

        contours, _ = cv2.findContours(self.current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return

        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)

        img_h, img_w = self.image.shape[:2]
        x_center = (x + w / 2) / img_w
        y_center = (y + h / 2) / img_h
        width_norm = w / img_w
        height_norm = h / img_h

        line = f"0 {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}"
        self.saved_bboxes_for_image.append(line)
        self.imagem_modificada = True

        print(f" [INFO] Objeto do SAM salvo. Total nesta imagem: {len(self.saved_bboxes_for_image)}")
        self._reset_clicks()

    def _write_label_file(self):
        """(Teclas D, A, Q) Escreve o arquivo .txt final e DELETA o rascunho APENAS se houver alteração."""
        if not self.imagem_modificada:
            return

        txt_name = os.path.splitext(self.image_name)[0] + ".txt"
        txt_path = os.path.join(self.labels_dir, txt_name)
        pre_txt_path = os.path.join(self.preannot_dir, txt_name)

        # 1. Salva o arquivo final
        with open(txt_path, "w") as f:
            if self.saved_bboxes_for_image:
                f.write("\n".join(self.saved_bboxes_for_image))

        if self.saved_bboxes_for_image:
            print(f" [SUCESSO] Label oficial salva: {txt_name}")
        else:
            print(f" [INFO] Imagem '{self.image_name}' confirmada (marcada como vazia).")

        # 2. Deleta o arquivo de pré-anotação temporário
        if os.path.exists(pre_txt_path):
            try:
                os.remove(pre_txt_path)
                print(" [LIMPEZA] Rascunho de pré-anotação removido com sucesso.")
            except OSError as e:
                print(f" [ERRO] Não foi possível deletar o rascunho {txt_name}: {e}")

    def _undo_last_saved_object(self):
        """Desfaz a última bounding box salva."""
        if not self.saved_bboxes_for_image:
            print(" [AVISO] Nenhuma caixa final para desfazer.")
            return

        self.saved_bboxes_for_image.pop()
        self.imagem_modificada = True
        print(f" [INFO] Último objeto desfeito. Restam: {len(self.saved_bboxes_for_image)}")
        self._update_display()

    def _load_labels_for_image(self):
        """Carrega legendas existentes (Azuis) e pré-anotações do YOLO (Laranjas) ao abrir a imagem."""
        self.saved_bboxes_for_image = []
        self.yolo_bboxes_for_image = []
        self.imagem_modificada = False

        base_name = os.path.splitext(self.image_name)[0]
        txt_final = os.path.join(self.labels_dir, f"{base_name}.txt")
        txt_pre = os.path.join(self.preannot_dir, f"{base_name}.txt")

        # 1. Carrega os Labels Oficiais
        if os.path.exists(txt_final):
            with open(txt_final, "r") as f:
                self.saved_bboxes_for_image = [line.strip() for line in f if line.strip()]

        # 2. Carrega as sugestões do YOLO (apenas se a imagem ainda não foi consolidada)
        if os.path.exists(txt_pre) and not os.path.exists(txt_final):
            with open(txt_pre, "r") as f:
                self.yolo_bboxes_for_image = [line.strip() for line in f if line.strip()]

    def run(self):
        """Gerencia o loop principal da interface de rotulagem."""
        if not self.all_images:
            return

        print("\nCOMANDOS")
        print(" -> Tecla 'Y': ACEITA as sugestões do YOLO (Transforma Laranja em Azul)")
        print(" -> Tecla 'C': LIMPA as sugestões do YOLO (Rejeita o falso positivo)")
        print(" -> Clique Esq/Dir: Marca a Toninha ou Fundo (SAM2)")
        print(" -> Tecla 'S': SALVA o objeto do SAM2")
        print(" -> Tecla 'Z': DESFAZ a última caixa salva (Azul)")
        print(" -> Tecla 'D': AVANÇA")
        print(" -> Tecla 'A': VOLTA para a imagem anterior")
        print(" -> Tecla 'R': RESETA os cliques do SAM2")
        print(" -> Tecla 'Q': SAIR do programa")
        print("-------------------------------------------\n")

        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        while 0 <= self.current_index < self.total_images:
            self.image_name = self.all_images[self.current_index]
            img_path = os.path.join(self.images_dir, self.image_name)
            self.image = cv2.imread(img_path)

            if self.image is None:
                print(f"[AVISO] Não foi possível ler a imagem: {self.image_name}, pulando.")
                self.current_index += 1
                continue

            self.predictor.set_image(self.image)
            self._load_labels_for_image()
            self._reset_clicks()

            while True:
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):  # Sair
                    self._write_label_file()
                    cv2.destroyAllWindows()
                    print("[INFO] Programa encerrado.")
                    return
                elif key == ord("y"):  # Aceitar IA
                    if self.yolo_bboxes_for_image:
                        self.saved_bboxes_for_image.extend(self.yolo_bboxes_for_image)
                        self.yolo_bboxes_for_image.clear()
                        self.imagem_modificada = True
                        print(" [INFO] Sugestões do YOLO aceitas.")
                        self._update_display()
                elif key == ord("c"):  # Limpar IA
                    if self.yolo_bboxes_for_image:
                        self.yolo_bboxes_for_image.clear()
                        self.imagem_modificada = True
                        print(" [INFO] Sugestões do YOLO descartadas.")
                        self._update_display()
                elif key == ord("r"):  # Resetar cliques
                    self._reset_clicks()
                elif key == ord("s"):  # Salvar objeto SAM
                    self._save_current_object()
                elif key == ord("z"):  # Desfazer último objeto
                    self._undo_last_saved_object()
                elif key == ord("d"):  # Próxima imagem
                    self._write_label_file()
                    self.current_index += 1
                    break
                elif key == ord("a"):  # Imagem anterior
                    self._write_label_file()
                    self.current_index -= 1
                    break

        cv2.destroyAllWindows()
        print("[INFO] Rotulagem finalizada!")


def main():
    print("=" * 55)
    print("AUTO LABEL SAM2 Megazord Version")
    print("=" * 55)

    try:
        images_input_dir = input("\n1. Cole o caminho da pasta contendo as IMAGENS e pressione Enter:\n-> ").strip("\'\" ")
        if not images_input_dir or not os.path.isdir(images_input_dir):
            print("\n[ERRO] A pasta de imagens não existe.")
            sys.exit(1)

        labels_input_dir = input("\n2. Cole o caminho da pasta de DESTINO para as legendas (labels):\n-> ").strip("\'\" ")
        if not labels_input_dir:
            print("\n[ERRO] Caminho de destino não fornecido.")
            sys.exit(0)

        target_frame_input = input(
            "\n3. Digite o número do frame que deseja abrir ou pressione Enter:\n-> "
        ).strip("\'\" ")

        labeler = SAMAutoLabeler(
            images_dir=images_input_dir,
            labels_dir=labels_input_dir,
            target_frame=target_frame_input,
        )
        labeler.run()

    except KeyboardInterrupt:
        print("\n\n[AVISO] Operação interrompida pelo usuário.")
        sys.exit(0)


if __name__ == "__main__":
    main()