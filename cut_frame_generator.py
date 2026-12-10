import os
import sys
from pathlib import Path
import cv2

def human_time(seconds: float | None) -> str:
    """Converte segundos em um formato legível (HH:MM:SS ou MM:SS)."""
    if not seconds or seconds <= 0:
        return "desconhecido"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

def extract_frames(
    video_path: str,
    out_dir: str,
    ext: str,
    interval_sec: float,
    frame_counter_start: int,
) -> int:
    """Extrai frames de um único vídeo com base em um intervalo de tempo."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir o vídeo: {video_path}", file=sys.stderr)
        return frame_counter_start
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) else 0
    duration_sec = (total_frames / fps) if (fps and total_frames > 0) else None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("\n" + "="*40)
    print(f"Processando: {os.path.basename(video_path)}")
    print(f"  - Resolução: {width}x{height}")
    print(f"  - FPS: {fps:.2f}" if fps else "  - FPS: desconhecido")
    print(f"  - Duração: {human_time(duration_sec)}")
    print("="*40)

    use_index_step = fps > 0
    frame_step = max(1, int(round(interval_sec * fps))) if use_index_step else 0
    interval_ms = interval_sec * 1000.0
    next_save_ms = 0.0
    frame_idx = 0
    saved_count_this_video = 0
    frame_counter = frame_counter_start

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        save_this = False
        if use_index_step:
            if frame_idx % frame_step == 0:
                save_this = True
        else:
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0
            if pos_ms >= next_save_ms:
                save_this = True
                next_save_ms += interval_ms

        if save_this:
            frame_counter += 1
            saved_count_this_video += 1

            filename = f"frame_{frame_counter:04d}.{ext}"
            out_path = os.path.join(out_dir, filename)
            ok = cv2.imwrite(out_path, frame)
            if not ok:
                print(f"\n[AVISO] Falha ao salvar: {out_path}", file=sys.stderr)

            current_sec = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if duration_sec and duration_sec > 0:
                percent = min(100.0, (current_sec / duration_sec) * 100.0)
                print(f"  -> Extraindo: frame {saved_count_this_video} | Progresso: {percent:5.1f}%", end='\r', flush=True)
            else:
                print(f"  -> Extraindo: frame {saved_count_this_video}", end='\r', flush=True)

        frame_idx += 1

    cap.release()
    print(f"\n[CONCLUÍDO] {saved_count_this_video} frames extraídos deste vídeo.")
    return frame_counter

def run_extraction_process():
    print("=" * 50)
    print("EXTRATOR AUTOMATIZADO DE FRAMES")
    print("=" * 50)

    try:
        # 1. Coleta e validação da pasta de VÍDEOS
        videos_input_dir = input("\n1. Cole o caminho da pasta contendo os VÍDEOS e pressione Enter:\n-> ").strip("\'\" ")
        if not videos_input_dir:
            print("\n[ERRO] Caminho não fornecido. Operação cancelada.")
            sys.exit(0)

        input_path = Path(videos_input_dir)
        if not input_path.is_dir():
            print(f"\n[ERRO] A pasta de origem não existe: '{videos_input_dir}'", file=sys.stderr)
            sys.exit(1)

        # 2. Coleta e validação da pasta de DESTINO
        frames_output_dir = input("\n2. Cole o caminho da pasta de DESTINO (ex: pasta 'frames'):\n-> ").strip("\'\" ")
        if not frames_output_dir:
            print("\n[ERRO] Caminho de destino não fornecido. Operação cancelada.")
            sys.exit(0)

        # 3. Definição do intervalo de tempo
        interval_str = input("\n3. Digite o intervalo de extração em segundos (pressione Enter para padrão = 2): ").strip()
        if interval_str.replace('.', '', 1).isdigit():
            extraction_interval = float(interval_str)
        else:
            extraction_interval = 2.0
            print(f"   [INFO] Usando o intervalo padrão de {extraction_interval} segundos.")

        # Extensões suportadas e busca
        image_format = "jpg"
        video_files = []
        supported_extensions = ['*.mp4', '*.mov', '*.MP4', '*.MOV']
        for ext in supported_extensions:
            video_files.extend(input_path.glob(ext))

        # 4. Resumo e Confirmação de Segurança
        if not video_files:
            print(f"\n[AVISO] Nenhum vídeo suportado foi encontrado em '{videos_input_dir}'.")
            sys.exit(0)

        print("-" * 50)
        print(" RESUMO DA OPERAÇÃO:")
        print(f"  - Vídeos encontrados: {len(video_files)}")
        print(f"  - Destino dos frames: {frames_output_dir}")
        print(f"  - Intervalo de corte: 1 frame a cada {extraction_interval} segundo(s)")
        print("-" * 50)

        confirm = input("Deseja iniciar a extração agora? (s/n): ").lower().strip()
        if confirm != 's':
            print("\nOperação cancelada pelo usuário.")
            sys.exit(0)

        print("\n[INFO] Iniciando o processamento...")
        Path(frames_output_dir).mkdir(parents=True, exist_ok=True)
        
        total_frames_saved = 0
        for video_path in video_files:
            total_frames_saved = extract_frames(
                video_path=str(video_path),
                out_dir=frames_output_dir,
                ext=image_format,
                interval_sec=extraction_interval,
                frame_counter_start=total_frames_saved,
            )

        print("=" * 50)
        print(f"Total de {total_frames_saved} frames gerados com sucesso.")
        print("=" * 50)

    except KeyboardInterrupt:
        print("\n\n[AVISO] Operação interrompida forçadamente pelo usuário.")
        sys.exit(0)

if __name__ == "__main__":
    run_extraction_process()