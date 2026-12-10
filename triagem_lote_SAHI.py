import csv
import os
import sys
import time
from pathlib import Path


# Ativa fallback seguro em CPU caso alguma operação pontual não seja suportada pelo MPS (Apple Silicon)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


import cv2
import torch


try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
except ImportError:
    print("[ERRO] Biblioteca 'sahi' não encontrada. Instale com: pip install sahi")
    sys.exit(1)




# ==============================================================================
# CONFIGURAÇÕES PRINCIPAIS (INFERÊNCIA 1080p)
# ==============================================================================
# 1. Caminho padrão do modelo treinado (.pt) — solicitado no terminal se não estiver na pasta
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "best.pt"


# 2. Padronização espacial em memória (redimensiona vídeos > 1080p sem alterar o arquivo original)
TARGET_WIDTH = 1920                # Largura máxima de processamento (Full HD)
TARGET_HEIGHT = 1080               # Altura máxima de processamento (Full HD)


# 3. Limiares de detecção, alta confiança (fine-tuning) e sobreposição (IoU)
CONFIDENCE_THRESHOLD = 0.45        # Limiar mínimo para registrar possível avistagem
HIGH_CONFIDENCE_THRESHOLD = 0.80   # Limiar de alta certeza para salvar frame limpo p/ fine-tuning
IOU_THRESHOLD = 0.50               # Limiar de IoU para unificação de caixas sobrepostas (SAHI)


# 4. Parâmetros do SAHI (fatiamento otimizado para 1080p -> 2 recortes quadrados por quadro)
SLICE_SIZE = 1080                  # Recorte 1080x1080 px (cobre a altura Full HD em 1 linha)
OVERLAP_RATIO = 0.20               # Sobreposição entre recortes vizinhos (20%)
MODEL_IMAGE_SIZE = 1088            # Resolução passada ao YOLOv8 por recorte (múltiplo de 32 >= 1080)
PERFORM_STANDARD_PRED = False      # True executa +1 passada no quadro inteiro (mais lento)


# 5. Amostragem temporal adaptativa e Filtro de Persistência Temporal
TARGET_FPS = 3.0                   # Taxa alvo de quadros analisados por segundo (independe de 30 ou 60 FPS)
MIN_DURATION_SEC = 2.0             # Duração mínima contínua para confirmar uma emersão (segundos)
MAX_GAP_SEC = 0.5                  # Tolerância a falhas pontuais de quadro (ex.: brilho de onda)


# 6. Estilo visual dos prints de conferência
LINE_WIDTH = 2
BOX_COLOR = (0, 165, 255)          # Laranja em BGR (alto contraste sobre a água)
SUPPORTED_EXTENSIONS = {".mp4", ".mov"}




def select_device() -> str:
    """Seleciona automaticamente aceleração via CUDA (NVIDIA), MPS (Apple Silicon) ou CPU."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[INFO] GPU NVIDIA detectada (CUDA): {gpu_name}")
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[INFO] Aceleração Apple Silicon detectada (MPS).")
        return "mps"
    print("[AVISO] Nenhuma GPU compatível detectada. Executando via CPU.")
    return "cpu"




def format_timestamp(seconds: float) -> str:
    """Converte segundos para o formato legível MM:SS (ou HH:MM:SS se >= 1 hora)."""
    total_sec = max(0, int(seconds))
    m, s = divmod(total_sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"




def resize_to_1080p(frame, max_width: int = TARGET_WIDTH, max_height: int = TARGET_HEIGHT):
    """
    Padroniza o quadro em memória para no máximo Full HD (1920x1080), preservando a proporção.
    Vídeos que já estejam em 1080p ou resolução inferior são mantidos sem ampliação.
    """
    h, w = frame.shape[:2]
    if w <= max_width and h <= max_height:
        return frame
    scale = min(max_width / w, max_height / h)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)




def extract_predictions(object_predictions) -> list[dict]:
    """Extrai coordenadas, classe e confiança em formato leve e independente do objeto SAHI."""
    parsed = []
    for pred in object_predictions:
        x1, y1, x2, y2 = pred.bbox.to_xyxy()
        parsed.append({
            "class_id": int(pred.category.id),
            "class_name": str(pred.category.name),
            "score": float(pred.score.value),
            "bbox": (float(x1), float(y1), float(x2), float(y2)),
        })
    return parsed




def draw_detections(frame, predictions: list[dict]):
    """Desenha caixas delimitadoras e rótulos sobre uma cópia do quadro (sem alterar o original)."""
    annotated = frame.copy()
    h_img, w_img = annotated.shape[:2]
    font_scale = max(0.6, min(1.2, w_img / 1920.0))
    thickness = max(1, LINE_WIDTH)


    for pred in predictions:
        x1, y1, x2, y2 = map(int, pred["bbox"])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)


        label = f"{pred['class_name']} {pred['score']:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), BOX_COLOR, thickness)


        # Fundo sólido atrás do texto para legibilidade sobre espuma e reflexo solar
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        text_y = y1 - 6 if y1 - th - 10 > 0 else y1 + th + 10
        bg_top = max(0, text_y - th - 4)
        bg_bottom = min(h_img - 1, text_y + baseline)
        cv2.rectangle(annotated, (x1, bg_top), (min(w_img - 1, x1 + tw + 6), bg_bottom), BOX_COLOR, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 3, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return annotated




def save_yolo_label(label_path: Path, predictions: list[dict], frame_shape: tuple) -> None:
    """Grava arquivo .txt no padrão YOLO normalizado para reutilização em fine-tuning."""
    h_img, w_img = frame_shape[:2]
    lines = []
    for pred in predictions:
        x1, y1, x2, y2 = pred["bbox"]
        x1, x2 = max(0.0, min(float(w_img), x1)), max(0.0, min(float(w_img), x2))
        y1, y2 = max(0.0, min(float(h_img), y1)), max(0.0, min(float(h_img), y2))
        bw = (x2 - x1) / w_img
        bh = (y2 - y1) / h_img
        if bw <= 0 or bh <= 0:
            continue
        xc = ((x1 + x2) / 2.0) / w_img
        yc = ((y1 + y2) / 2.0) / h_img
        lines.append(f"{pred['class_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")


    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))




def select_inputs() -> tuple[Path, Path]:
    """Seleciona a pasta de vídeos (caixa gráfica ou terminal) e valida o modelo (.pt)."""
    videos_dir = ""
    try:
        import tkinter as tk
        from tkinter import filedialog


        root = tk.Tk()
        root.withdraw()
        videos_dir = filedialog.askdirectory(title="Selecione a pasta contendo os vídeos")
        root.destroy()
    except Exception:
        pass


    if not videos_dir:
        videos_dir = input("\n1. Cole o caminho da pasta com os VÍDEOS e pressione Enter:\n-> ").strip("'\" ")


    videos_path = Path(videos_dir)
    if not videos_dir or not videos_path.is_dir():
        print(f"[ERRO] Pasta de vídeos não encontrada: '{videos_dir}'")
        sys.exit(1)


    if DEFAULT_MODEL_PATH.is_file():
        model_path = DEFAULT_MODEL_PATH
    else:
        model_input = input("\n2. Cole o caminho do arquivo de pesos do modelo (best.pt):\n-> ").strip("'\" ")
        model_path = Path(model_input)


    if not model_path.is_file():
        print(f"[ERRO] Arquivo do modelo não encontrado em: '{model_path}'")
        sys.exit(1)


    return videos_path, model_path




def save_confirmed_event(
    event_state: dict | None,
    step_duration_sec: float,
    video_id: str,
    video_name: str,
    events_found: int,
    out_prints_dir: Path,
    ft_images_dir: Path,
    ft_labels_dir: Path,
    detailed_records: list,
    video_events_info: list,
) -> tuple[int, bool]:
    """
    Valida o Filtro de Persistência Temporal (>= MIN_DURATION_SEC):
    - Salva sempre o print anotado (1080p) para conferência do especialista.
    - Se a confiança atingir HIGH_CONFIDENCE_THRESHOLD, salva também o frame limpo (.jpg)
      e a pré-anotação YOLO (.txt) na pasta fine_tuning/ para retreinamento futuro.
    """
    if not event_state:
        return events_found, False


    duration_sec = (event_state["end_sec"] - event_state["start_sec"]) + step_duration_sec
    if duration_sec + 1e-6 < MIN_DURATION_SEC:
        return events_found, False


    events_found += 1
    time_start_str = format_timestamp(event_state["start_sec"])
    time_peak_str = format_timestamp(event_state["best_sec"])
    safe_time = time_peak_str.replace(":", "m") + "s"
    base_name = f"{video_id}_ev{events_found:02d}_{safe_time}"
    img_name = f"{base_name}.jpg"


    # 1. Salva print anotado com caixa delimitadora para conferência visual
    annotated_img = draw_detections(event_state["best_raw_frame"], event_state["best_preds"])
    cv2.imwrite(str(out_prints_dir / img_name), annotated_img)


    # 2. Alta confiança -> guarda frame limpo (sem caixa) + label YOLO para fine-tuning
    saved_for_ft = event_state["best_conf"] >= HIGH_CONFIDENCE_THRESHOLD
    if saved_for_ft:
        cv2.imwrite(str(ft_images_dir / img_name), event_state["best_raw_frame"])
        save_yolo_label(
            ft_labels_dir / f"{base_name}.txt",
            event_state["best_preds"],
            event_state["best_raw_frame"].shape,
        )


    status_label = "Alta confianca (Fine-Tuning)" if saved_for_ft else "Possivel avistagem (Revisao)"
    detailed_records.append([
        video_id,
        video_name,
        f"EV{events_found:02d}",
        time_start_str,
        time_peak_str,
        f"{duration_sec:.1f}",
        event_state["max_count"],
        f"{event_state['best_conf']:.2f}",
        status_label,
        "Sim" if saved_for_ft else "Nao",
        img_name,
    ])
    video_events_info.append((time_start_str, event_state["best_conf"], saved_for_ft))
    return events_found, saved_for_ft




def process_single_video(
    video_path: Path,
    detection_model,
    out_prints_dir: Path,
    ft_images_dir: Path,
    ft_labels_dir: Path,
    detailed_records: list,
) -> dict:
    """Executa a inferência fatiada (SAHI) em 1080p e modo silencioso em um único vídeo."""
    video_id = video_path.stem
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [AVISO] Não foi possível abrir o vídeo: {video_path.name}")
        return {
            "video_id": video_id,
            "video_name": video_path.name,
            "events_count": 0,
            "timestamps": "Erro ao abrir",
            "max_conf": 0.0,
            "ft_saved": 0,
        }


    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)


    # Calcula o passo de quadros automaticamente pelo FPS real do vídeo (mantém ~TARGET_FPS)
    frame_step = max(1, int(round(fps / TARGET_FPS)))
    step_duration_sec = frame_step / fps


    frame_idx = 0
    missed_steps = 0
    event_state = None
    events_found = 0
    ft_saved_count = 0
    video_events_info = []
    t0 = time.time()


    try:
        while True:
            # grab() avança o ponteiro sem decodificar quadros ignorados (mais leve em vídeos 4K)
            if not cap.grab():
                break
            frame_idx += 1


            if frame_idx % frame_step != 0:
                continue


            ret, raw_frame = cap.retrieve()
            if not ret or raw_frame is None:
                continue


            # Padroniza em memória para no máximo 1080p (Full HD)
            frame = resize_to_1080p(raw_frame)


            # SAHI processa imagens em RGB (OpenCV lê em BGR)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = get_sliced_prediction(
                image=frame_rgb,
                detection_model=detection_model,
                slice_height=SLICE_SIZE,
                slice_width=SLICE_SIZE,
                overlap_height_ratio=OVERLAP_RATIO,
                overlap_width_ratio=OVERLAP_RATIO,
                postprocess_type="GREEDYNMM",
                postprocess_match_metric="IOU",
                postprocess_match_threshold=IOU_THRESHOLD,
                perform_standard_pred=PERFORM_STANDARD_PRED,
                verbose=0,
            )


            preds = extract_predictions(result.object_prediction_list)
            current_sec = frame_idx / fps


            if preds:
                missed_steps = 0
                max_conf = max(p["score"] for p in preds)
                count_now = len(preds)


                # Mantém em RAM apenas o quadro bruto (1080p) de maior confiança do evento atual
                if event_state is None:
                    event_state = {
                        "start_sec": current_sec,
                        "end_sec": current_sec,
                        "best_sec": current_sec,
                        "best_conf": max_conf,
                        "max_count": count_now,
                        "best_raw_frame": frame.copy(),
                        "best_preds": preds,
                    }
                else:
                    event_state["end_sec"] = current_sec
                    if count_now > event_state["max_count"]:
                        event_state["max_count"] = count_now
                    if max_conf > event_state["best_conf"]:
                        event_state["best_sec"] = current_sec
                        event_state["best_conf"] = max_conf
                        event_state["best_raw_frame"] = frame.copy()
                        event_state["best_preds"] = preds
            else:
                if event_state is not None:
                    missed_steps += 1
                    # Encerra o evento apenas se a lacuna sem detecção superar MAX_GAP_SEC
                    if (missed_steps * step_duration_sec) > (MAX_GAP_SEC + 1e-6):
                        events_found, saved_ft = save_confirmed_event(
                            event_state, step_duration_sec, video_id, video_path.name,
                            events_found, out_prints_dir, ft_images_dir, ft_labels_dir,
                            detailed_records, video_events_info,
                        )
                        if saved_ft:
                            ft_saved_count += 1
                        event_state = None
                        missed_steps = 0


            if total_frames > 0:
                pct = min(100.0, (frame_idx / total_frames) * 100.0)
                print(
                    f"  -> {video_path.name} ({orig_w}x{orig_h} @ {fps:.0f}fps -> 1080p) | "
                    f"Progresso: {pct:5.1f}% | Avistagens: {events_found}",
                    end="\r",
                    flush=True,
                )


        # Valida eventual evento em andamento no encerramento do vídeo
        if event_state is not None:
            events_found, saved_ft = save_confirmed_event(
                event_state, step_duration_sec, video_id, video_path.name,
                events_found, out_prints_dir, ft_images_dir, ft_labels_dir,
                detailed_records, video_events_info,
            )
            if saved_ft:
                ft_saved_count += 1
    finally:
        cap.release()


    elapsed = time.time() - t0
    print(
        f"  -> {video_path.name} | Concluído em {format_timestamp(elapsed)} | "
        f"{events_found} avistagem(ns) | {ft_saved_count} p/ fine-tuning.                    "
    )


    if video_events_info:
        ts_list = ", ".join(f"{ts} ({conf:.2f})" for ts, conf, _ in video_events_info)
        best_video_conf = max(conf for _, conf, _ in video_events_info)
    else:
        ts_list = "Nenhuma"
        best_video_conf = 0.0


    return {
        "video_id": video_id,
        "video_name": video_path.name,
        "events_count": events_found,
        "timestamps": ts_list,
        "max_conf": best_video_conf,
        "ft_saved": ft_saved_count,
    }




def print_summary_table(video_summaries: list[dict]) -> None:
    """Exibe no terminal uma tabela resumida por ID do vídeo para conferência imediata."""
    if not video_summaries:
        return


    w_id = max(12, min(28, max(len(r["video_id"]) for r in video_summaries)))
    w_ts = max(28, min(46, max(len(r["timestamps"]) for r in video_summaries)))
    header = (
        f"{'ID do Video':<{w_id}} | {'Qtd':>3} | {'Max Conf':>8} | "
        f"{'Fine-Tun.':>9} | {'Possiveis Avistagens (MM:SS e conf.)':<{w_ts}}"
    )
    sep = "-" * len(header)


    print("\n" + "=" * len(header))
    print("TABELA RESUMO DE AVISTAGENS POR VÍDEO (CONFERÊNCIA DO ESPECIALISTA)")
    print("=" * len(header))
    print(header)
    print(sep)
    for row in video_summaries:
        vid = row["video_id"][:w_id]
        conf_str = f"{row['max_conf']:.2f}" if row["events_count"] > 0 else "  - "
        ts_str = row["timestamps"]
        if len(ts_str) > w_ts:
            ts_str = ts_str[: w_ts - 3] + "..."
        print(
            f"{vid:<{w_id}} | {row['events_count']:>3} | {conf_str:>8} | "
            f"{row['ft_saved']:>9} | {ts_str:<{w_ts}}"
        )
    print("=" * len(header))




def run_batch_sahi():
    """Orquestra a triagem em lote (YOLOv8 + SAHI em 1080p), fine-tuning e tabelas de saída."""
    print("=" * 68)
    print("TRIAGEM AUTOMATIZADA DE VÍDEOS EM LOTE (YOLOv8 + SAHI | 1080p)")
    print("=" * 68)


    try:
        # 1. Seleção dos diretórios e validação do modelo
        videos_path, model_path = select_inputs()
        device = select_device()


        # 2. Busca dos vídeos suportados na pasta (ignora arquivos ocultos como '._*' do macOS)
        video_files = sorted(
            f for f in videos_path.iterdir()
            if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not video_files:
            print(f"[AVISO] Nenhum vídeo (.mp4 ou .mov) encontrado em: '{videos_path}'")
            sys.exit(0)


        # 3. Carregamento do modelo YOLOv8 encapsulado pelo SAHI (preservando resolução do recorte)
        print(f"\n[INFO] Carregando modelo '{model_path.name}' no SAHI ({device})...")
        try:
            detection_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=str(model_path),
                confidence_threshold=CONFIDENCE_THRESHOLD,
                image_size=MODEL_IMAGE_SIZE,
                device=device,
            )
        except Exception as e:
            print(f"[ERRO] Falha ao carregar o modelo no SAHI: {e}")
            sys.exit(1)


        # 4. Criação das pastas de saída (prints de conferência + acervo limpo para fine-tuning)
        out_prints_dir = videos_path / "prints_deteccoes"
        ft_images_dir = videos_path / "fine_tuning" / "images"
        ft_labels_dir = videos_path / "fine_tuning" / "labels"
        out_prints_dir.mkdir(exist_ok=True)
        ft_images_dir.mkdir(parents=True, exist_ok=True)
        ft_labels_dir.mkdir(parents=True, exist_ok=True)


        csv_detailed_path = videos_path / "Relatorio_Balizadores.csv"
        csv_summary_path = videos_path / "Tabela_Resumo_Avistagens.csv"


        print("-" * 68)
        print(f"  - Vídeos na fila        : {len(video_files)}")
        print(f"  - Padronização espacial : até {TARGET_WIDTH}x{TARGET_HEIGHT} px (1080p em memória)")
        print(f"  - Fatiamento SAHI       : {SLICE_SIZE}x{SLICE_SIZE} px (sobreposição {int(OVERLAP_RATIO * 100)}%, imgsz={MODEL_IMAGE_SIZE})")
        print(f"  - Limiares de confiança : >= {CONFIDENCE_THRESHOLD} (triagem) | >= {HIGH_CONFIDENCE_THRESHOLD} (fine-tuning)")
        print(f"  - Filtro temporal       : >= {MIN_DURATION_SEC:.1f} s (gap <= {MAX_GAP_SEC:.1f} s | amostragem ~{TARGET_FPS:.0f} quadros/s)")
        print("-" * 68)
        print("[INFO] Iniciando varredura silenciosa (headless)...\n")


        # 5. Processamento em lote
        detailed_records = []
        video_summaries = []
        batch_start = time.time()


        for v_path in video_files:
            summary = process_single_video(
                v_path, detection_model, out_prints_dir,
                ft_images_dir, ft_labels_dir, detailed_records,
            )
            video_summaries.append(summary)


        # 6. Exportação da tabela detalhada por evento (Excel-ready UTF-8 com BOM)
        with open(csv_detailed_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow([
                "ID do Video",
                "Arquivo",
                "Evento",
                "Inicio (MM:SS)",
                "Pico Confianca (MM:SS)",
                "Duracao (s)",
                "Max Individuos",
                "Confianca Preditiva",
                "Classificacao",
                "Salvo Fine-Tuning",
                "Arquivo de Print",
            ])
            writer.writerows(detailed_records)


        # 7. Exportação da tabela resumida por ID do vídeo (visão rápida para o especialista)
        with open(csv_summary_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow([
                "ID do Video",
                "Arquivo",
                "Total Possiveis Avistagens",
                "Minutagens das Avistagens (MM:SS e confianca)",
                "Maior Confianca",
                "Frames Salvos Fine-Tuning",
            ])
            for row in video_summaries:
                writer.writerow([
                    row["video_id"],
                    row["video_name"],
                    row["events_count"],
                    row["timestamps"],
                    f"{row['max_conf']:.2f}" if row["events_count"] > 0 else "-",
                    row["ft_saved"],
                ])


        # 8. Exibe a tabela resumo diretamente no terminal
        print_summary_table(video_summaries)


        total_elapsed = time.time() - batch_start
        total_events = sum(r["events_count"] for r in video_summaries)
        total_ft = sum(r["ft_saved"] for r in video_summaries)


        print(f"\n[CONCLUÍDO] {len(video_files)} vídeo(s) processado(s) em {format_timestamp(total_elapsed)}.")
        print(f"[AVISTAGENS] {total_events} evento(s) listado(s) | {total_ft} frame(s) limpo(s) salvo(s) p/ fine-tuning.")
        print(f"[TABELA RESUMO]    {csv_summary_path}")
        print(f"[TABELA DETALHADA] {csv_detailed_path}")
        print(f"[PRINTS ANOTADOS]  {out_prints_dir}")
        print(f"[FINE-TUNING]      {videos_path / 'fine_tuning'}")


    except KeyboardInterrupt:
        print("\n\n[AVISO] Triagem interrompida pelo usuário.")
        sys.exit(0)




if __name__ == "__main__":
    run_batch_sahi()