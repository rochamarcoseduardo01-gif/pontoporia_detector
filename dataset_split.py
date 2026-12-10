import random
import shutil
import sys
from pathlib import Path

# ==============================================================================
# CONFIGURAÇÕES DO SPLIT ESTRATIFICADO (75% TRAIN / 15% VALID / 10% TEST)
# ==============================================================================
TRAIN_RATIO = 0.75
VALID_RATIO = 0.15
# O restante (0.10 = 10%) vai automaticamente para 'test'

SEED = 42                  # Garante divisão reproduzível
SHUFFLE_GROUPS = True      # True = embaralha cada grupo antes de dividir
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def is_empty_label(label_path: Path) -> bool:
    """Identifica hard negatives: arquivo com 0 bytes (ou apenas espaços/quebras)."""
    if label_path.stat().st_size == 0:
        return True
    return label_path.read_text(encoding="utf-8", errors="ignore").strip() == ""


def split_stratified(items: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    """Divide uma lista em 75% train, 15% valid e 10% test."""
    group = items.copy()
    if SHUFFLE_GROUPS:
        rng.shuffle(group)

    n = len(group)
    n_train = round(n * TRAIN_RATIO)
    n_valid = min(round(n * VALID_RATIO), n - n_train)

    return {
        "train": group[:n_train],
        "valid": group[n_train : n_train + n_valid],
        "test": group[n_train + n_valid :],
    }


def resolve_dir(prompt_text: str, default_path: Path) -> Path:
    user_input = input(f"{prompt_text} (Enter para padrão = '{default_path}'):\n-> ").strip("'\" ")
    return Path(user_input) if user_input else default_path


def run_dataset_split():
    print("=" * 65)
    print("DATASET SPLIT ESTRATIFICADO (POSITIVOS + HARD NEGATIVES 0 BYTES)")
    print("=" * 65)

    base_dir = Path(__file__).resolve().parent
    src_root = resolve_dir("\n1. Pasta FONTE ('dataset')", base_dir / "dataset")
    dst_root = resolve_dir("\n2. Pasta DESTINO ('dataset_split')", base_dir / "dataset_split")

    src_images = src_root / "images"
    src_labels = src_root / "labels"

    if not src_images.is_dir() or not src_labels.is_dir():
        print(f"\n[ERRO] Estrutura esperada não encontrada em '{src_root}'.")
        print("       Certifique-se de que existem as subpastas 'images/' e 'labels/'.")
        sys.exit(1)

    # Garante que as subpastas de destino existam (reaproveitando as já criadas)
    splits_names = ("train", "valid", "test")
    existing_files = 0
    for sp in splits_names:
        img_sp = dst_root / "images" / sp
        lbl_sp = dst_root / "labels" / sp
        img_sp.mkdir(parents=True, exist_ok=True)
        lbl_sp.mkdir(parents=True, exist_ok=True)
        existing_files += sum(1 for p in img_sp.iterdir() if p.is_file())

    if existing_files > 0:
        print(f"\n[AVISO] A pasta '{dst_root}' já contém {existing_files} imagem(ns) nos splits.")
        print("        Recomenda-se deixá-la vazia antes de rodar para não misturar arquivos.")

    # Coleta e classificação por tamanho em bytes do .txt
    all_images = sorted(
        p for p in src_images.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
    )

    positives: list[Path] = []
    hard_negatives: list[Path] = []
    missing_labels: list[Path] = []
    zero_byte_count = 0

    for img_path in all_images:
        lbl_path = src_labels / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            missing_labels.append(img_path)
            continue

        if lbl_path.stat().st_size == 0:
            zero_byte_count += 1

        if is_empty_label(lbl_path):
            hard_negatives.append(img_path)
        else:
            positives.append(img_path)

    if not positives and not hard_negatives:
        print("\n[ERRO] Nenhum par imagem + label válido foi encontrado.")
        sys.exit(1)

    rng = random.Random(SEED)
    pos_splits = split_stratified(positives, rng)
    neg_splits = split_stratified(hard_negatives, rng)

    # Resumo pré-cópia
    total_valid = len(positives) + len(hard_negatives)
    print("\n" + "-" * 65)
    print("AUDITORIA DA PASTA FONTE:")
    print(f"  - Total de imagens com label   : {total_valid}")
    print(f"  - Positivos (com anotação)     : {len(positives)}")
    print(f"  - Hard negatives (txt vazio)   : {len(hard_negatives)} ({zero_byte_count} com exatos 0 bytes)")
    if missing_labels:
        print(f"  - [AVISO] Imagens SEM .txt     : {len(missing_labels)} (serão ignoradas)")

    print("\nDISTRIBUIÇÃO PREVISTA EM 'dataset_split':")
    print(f"  {'Split':<8} | {'Positivos':>10} | {'Hard Neg.':>10} | {'Total':>8} | {'%':>6}")
    print("  " + "-" * 54)
    for sp in splits_names:
        n_p = len(pos_splits[sp])
        n_n = len(neg_splits[sp])
        n_t = n_p + n_n
        pct = (n_t / total_valid) * 100
        print(f"  {sp:<8} | {n_p:>10} | {n_n:>10} | {n_t:>8} | {pct:5.1f}%")
    print("-" * 65)

    confirm = input("\nDeseja iniciar a cópia para 'dataset_split' agora? (s/n): ").lower().strip()
    if confirm != "s":
        print("\nOperação cancelada pelo usuário.")
        sys.exit(0)

    # Execução da cópia mantendo o pareamento 1:1
    copied_total = 0
    for sp in splits_names:
        split_list = pos_splits[sp] + neg_splits[sp]
        dst_img_dir = dst_root / "images" / sp
        dst_lbl_dir = dst_root / "labels" / sp

        for img_path in split_list:
            lbl_path = src_labels / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dst_img_dir / img_path.name)
            shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
            copied_total += 1
            print(f"  -> Copiando [{sp:<5}]: {copied_total}/{total_valid} pares...", end="\r", flush=True)

    print(f"\n\n[CONCLUÍDO] {copied_total} pares (imagem + label) copiados com sucesso!")
    print("Verificação final das pastas:")
    for sp in splits_names:
        n_img = sum(1 for p in (dst_root / "images" / sp).iterdir() if p.is_file())
        n_lbl = sum(1 for p in (dst_root / "labels" / sp).iterdir() if p.is_file())
        status = "OK" if n_img == n_lbl else "DIVERGENTE!"
        print(f"  - {sp:<5}: {n_img} imagens | {n_lbl} labels [{status}]")


if __name__ == "__main__":
    try:
        run_dataset_split()
    except KeyboardInterrupt:
        print("\n\n[AVISO] Operação interrompida pelo usuário.")
        sys.exit(0)