# Detecção Automatizada de *Pontoporia blainvillei* em Vídeos de Drone (SAM2 + YOLOv8m + SAHI)

Repositório oficial dos códigos-fonte e dos pesos treinados (`best.pt`) desenvolvidos no Trabalho de Conclusão de Curso (Oceanografia — UFES) em parceria com o **Laboratório de Nectologia (Labnecton/UFES)** no âmbito do **Programa de Monitoramento da Biodiversidade Aquática (PMBA/FEST — Projeto Megafauna)**.

## Visão Geral do Protocolo
Fluxo reprodutível de Visão Computacional voltado à triagem assistida (*human-in-the-loop*) de gravações aéreas obtidas por drones na área de influência da foz do Rio Doce (ES):

1. **Extração e padronização de quadros:** `cut_frame_generator.py` e `frame_rename.py`
2. **Rotulagem semi-supervisionada assistida por IA:** `auto_label_SAM2.py` (Segment Anything Model 2)
3. **Treinamento do detector:** YOLOv8m em `1280 px` (Google Colab / `local_train.py`)
4. **Inferência visual e triagem em lote:** `inference.py` e `triagem_lote_SAHI.py` (SAHI em `1080p` em memória, amostragem adaptativa de `~3 FPS` e Filtro de Persistência Temporal `>= 2,0 s`)

## Desempenho no Conjunto de Teste Independente
* **Precisão:** 90,7%
* **Revocação (*Recall*):** 87,0%
* **F1-Score:** 88,8%
* **mAP@50:** 91,2%
* **mAP@50:95:** 52,6%

## Como Executar a Triagem em Lote
1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
