import cv2
from ultralytics import YOLO
from pathlib import Path
import sys

# 1. Aponte para o arquivo do modelo treinado (.pt)
MODEL_PATH = Path('best.pt')

# 2. Aponte para o vídeo de entrada (.mp4)
VIDEO_PATH = Path('YOLO2MEGAFAUNADEMO.mp4')

# 3. Confiança mínima para exibir uma detecção (valor entre 0.0 e 1.0)
CONFIDENCE_THRESHOLD = 0.6

# 4. IoU (Intersection over Union) para Non-Maximum Suppression
# Valores mais baixos (ex: 0.45) ajudam a detectar objetos próximos que se sobrepõem.
IOU_THRESHOLD = 0.5

WINDOW_NAME = "Pontoporia Inference YOLOv8"
# Tamanho da janela de exibição (largura, altura).
WINDOW_SIZE = (1280, 720)
# Tamanho da fonte para os rótulos em pixels.
FONT_PIXEL_SIZE = 20
# Espessura da caixa delimitadora.
LINE_WIDTH = 2

def run_inference():
    """
    Executa a inferência do modelo YOLO em um arquivo de vídeo,
    exibindo os resultados em tempo real de forma otimizada.
    """
    # 1. Verificações de segurança para garantir que os arquivos existem
    if not MODEL_PATH.is_file():
        print(f"[ERRO] Arquivo do modelo não encontrado em: {MODEL_PATH}")
        sys.exit(1)
    if not VIDEO_PATH.is_file():
        print(f"[ERRO] Arquivo de vídeo não encontrado em: {VIDEO_PATH}")
        sys.exit(1)

    # 2. Carregamento do modelo YOLO
    print(f"[INFO] Carregando modelo de: {MODEL_PATH}")
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"[ERRO] Falha ao carregar o modelo YOLO: {e}")
        sys.exit(1)

    # 3. Configuração da janela de exibição
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_SIZE[0], WINDOW_SIZE[1])

    print(f"[INFO] Iniciando a inferência no vídeo: {VIDEO_PATH.name}")
    print(f"[INFO] Usando Confiança >= {CONFIDENCE_THRESHOLD} e IoU <= {IOU_THRESHOLD}")
    print("Pressione 'q' na janela de vídeo para encerrar.")

    try:
        # 4. Inferência em modo streaming (mais rápido e eficiente para vídeos)
        results_generator = model.predict(
            source=str(VIDEO_PATH),
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD, 
            stream=True,
            verbose=False
        )

        # 5. Laço para processar e exibir cada quadro do gerador
        for results in results_generator:
            # A função plot() desenha as caixas e rótulos.
            annotated_frame = results.plot(
                font_size=FONT_PIXEL_SIZE,
                line_width=LINE_WIDTH
            )

            # 6. Exibe o quadro anotado na tela
            cv2.imshow(WINDOW_NAME, annotated_frame)

            # 7. Condição de parada (tecla 'q')
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[INFO] Encerrando por solicitação do usuário.")
                break

    except Exception as e:
        print(f"\n[ERRO] Ocorreu um erro durante o processamento do vídeo: {e}")
    finally:
        # 8. Limpeza de memória ao finalizar
        cv2.destroyAllWindows()
        print("[INFO] Janelas fechadas e recursos liberados.")

if __name__ == "__main__":
    run_inference()