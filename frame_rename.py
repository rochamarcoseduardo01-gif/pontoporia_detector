import os
import argparse
import sys
from pathlib import Path

def renumber_files(
    directory: str,
    prefix: str,
    extension: str,
    start_number: int,
    dry_run: bool,
):
    
    target_dir = Path(directory)
    if not target_dir.is_dir():
        print(f"[ERRO] O diretório não foi encontrado: '{directory}'")
        return

    # Encontra e ordena os arquivos para garantir uma ordem consistente
    files_to_rename = sorted(target_dir.glob(f"*.{extension}"))

    if not files_to_rename:
        print(f"[INFO] Nenhum arquivo com a extensão '.{extension}' foi encontrado em '{directory}'.")
        return

    print(f"Encontrados {len(files_to_rename)} arquivos '.{extension}' para renumerar.")
    print("-" * 30)

    temp_operations = []
    final_operations = []
    for i, old_path in enumerate(files_to_rename):
        new_name = f"{prefix}_{start_number + i:04d}.{extension}"
        new_path = target_dir / new_name
        if old_path == new_path:
            continue

        temp_path = old_path.with_suffix(f"{old_path.suffix}.tmp")
        temp_operations.append((old_path, temp_path))
        final_operations.append((temp_path, new_path))

    if not temp_operations:
        print("[INFO] Nenhum arquivo precisa ser renomeado.")
        return

    print("As seguintes renomeações serão realizadas:")
    for old_path, new_path in zip([op[0] for op in temp_operations], [op[1] for op in final_operations]):
        print(f"  '{old_path.name}' -> '{new_path.name}'")

    print("-" * 30)

    if dry_run:
        print("[INFO] Modo de simulação (dry-run). Nenhum arquivo foi alterado.")
        return

    try:
        confirm = input("Deseja continuar com a renomeação? (s/n): ").lower()
    except KeyboardInterrupt:
        print("\nOperação cancelada pelo usuário.")
        return
        
    if confirm != 's':
        print("Operação cancelada.")
        return

    try:
        for old_path, temp_path in temp_operations:
            old_path.rename(temp_path)
    except Exception as e:
        print(f"[ERRO] Falha na fase de renomeação temporária: {e}")
        print("[AVISO] Tentando reverter as alterações...")
        for old, temp in temp_operations:
            if temp.exists() and not old.exists():
                temp.rename(old)
        print("[AVISO] Reversão concluída. Seus arquivos devem estar no estado original.")
        return

    renamed_count = 0
    errors = []
    for temp_path, new_path in final_operations:
        try:
            temp_path.rename(new_path)
            renamed_count += 1
        except Exception as e:
            errors.append(f"Falha ao renomear '{temp_path.name}' para '{new_path.name}': {e}")

    if errors:
        print("\n[ERRO] Ocorreram erros durante a renomeação final:")
        for error in errors:
            print(f"  - {error}")
    
    print(f"\n[SUCESSO] {renamed_count} arquivos foram renumerados com sucesso!")

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Renumera arquivos em um diretório (ex: frame_0001.jpg -> frame_1000.jpg).",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="frame",
        help="O prefixo para os novos nomes de arquivo (padrão: 'frame')."
    )
    parser.add_argument(
        "--ext",
        type=str,
        default="jpg",
        help="A extensão dos arquivos a serem processados (padrão: 'jpg')."
    )
    parser.add_argument(
        "--start",
        type=int,
        default=1,
        help="O número inicial para a nova sequência (padrão: 1)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Executa em modo de simulação, mostrando o que seria feito sem alterar nenhum arquivo."
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_arguments()

    try:
        directory_path = input("1. Cole o caminho para a pasta com os frames e pressione Enter: ")
        if not directory_path:
            print("\nCaminho não fornecido. Operação cancelada.")
            sys.exit(0)

        start_num_str = input(f"2. Digite o número inicial da sequência (padrão: {args.start}): ")
        if start_num_str.strip().isdigit():
            start_number = int(start_num_str)
        else:
            start_number = args.start
            print(f"   Usando o valor padrão: {start_number}")

    except KeyboardInterrupt:
        print("\n\nOperação cancelada pelo usuário.")
        sys.exit(0)

    renumber_files(
        directory=directory_path.strip(), 
        prefix=args.prefix,
        extension=args.ext,
        start_number=start_number,
        dry_run=args.dry_run,
    )