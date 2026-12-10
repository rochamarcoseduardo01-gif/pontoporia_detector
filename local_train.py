import os
import sys
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO


def select_device():
    """Identifica automaticamente o melhor dispositivo disponível (CUDA, MPS ou CPU)."""
    if torch.cuda.is_available():
        print(f"[INFO] GPU NVIDIA detectada (CUDA): {torch.cuda.get_device_name(0)}")
        return 0
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[INFO] Aceleração Apple Silicon detectada (MPS).")
        return "mps"
    print("[AVISO] Nenhuma GPU compatível detectada. Executando via CPU (processamento mais lento).")
    return "cpu"


def run_local_training():
    print("=" * 55)
    print("TREINAMENTO LOCAL YOLOv8")
    print("=" * 55)

    try:
        dataset_dir = input("\n1. Cole o caminho da pasta raiz do DATASET e pressione Enter:\n-> ").strip("\'\" ")
        if not dataset_dir or not os.path.isdir(dataset_dir):
            print("\n[ERRO] A pasta do dataset não foi encontrada.")
            sys.exit(1)

        class_name = input("\n2. Digite o nome da classe-alvo (Enter para padrão = 'Toninha'): ").strip() or "Toninha"

        imgsz_str = input("\n3. Digite a resolução de entrada em pixels (640 ou 1280 | padrão = 640): ").strip()
        imgsz = int(imgsz_str) if imgsz_str.isdigit() else 640

        device = select_device()
        default_batch = 16 if device == 0 else 8
        batch_str = input(f"\n4. Digite o tamanho do lote/batch (Enter para padrão = {default_batch}): ").strip()
        batch_size = int(batch_str) if batch_str.isdigit() else default_batch

        epochs_str = input("\n5. Digite o número máximo de épocas (Enter para padrão = 150): ").strip()
        epochs = int(epochs_str) if epochs_str.isdigit() else 150

        dataset_path = Path(dataset_dir).resolve()
        yaml_path = dataset_path / "data.yaml"
        config = {
            "path": str(dataset_path),
            "train": "images/train",
            "val": "images/val",
            "names": {0: class_name},
        }
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

        output_project = str(dataset_path.parent / "Modelos_Treinados_Local")
        os.makedirs(output_project, exist_ok=True)

        print("-" * 55)
        print(f"  - Dataset: {dataset_path}")
        print(f"  - Classe: 0 -> {class_name}")
        print(f"  - Dispositivo: {device} | Resolução: {imgsz}px | Batch: {batch_size} | Épocas: {epochs}")
        print("-" * 55)

        confirm = input("Deseja iniciar o treinamento local agora? (s/n): ").lower().strip()
        if confirm != "s":
            print("\nOperação cancelada pelo usuário.")
            sys.exit(0)

        model = YOLO("yolov8m.pt")
        model.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            amp=(device == 0),
            patience=20,
            project=output_project,
            name="Treino_Local_V1",
        )
        print(f"\n[SUCESSO] Treinamento concluído! Pesos salvos em: {output_project}")

    except KeyboardInterrupt:
        print("\n\n[AVISO] Treinamento interrompido pelo usuário.")
        sys.exit(0)


if __name__ == "__main__":
    run_local_training()