[README.md](https://github.com/user-attachments/files/36334592/README.md)
# Protocolo de Detecção Automatizada de *Pontoporia blainvillei* em Vídeos de VANTs (SAM2 + YOLOv8m + SAHI)

[![License: MIT](https://img.shields.io/badge/C%C3%B3digo-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/Documenta%C3%A7%C3%A3o-CC%20BY--NC%204.0-blue.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Repositório oficial dos códigos-fonte, do manual operacional e dos pesos treinados (`best.pt`) desenvolvidos no Trabalho de Conclusão de Curso em Oceanografia (**UFES**) em parceria com o **Laboratório de Nectologia (Labnecton/UFES)**, no âmbito do **Programa de Monitoramento da Biodiversidade Aquática (PMBA/FEST — Projeto Megafauna)**.

> **Nota sobre o escopo:** Embora validado com a toninha (*Pontoporia blainvillei*) em vídeos obtidos por Veículos Aéreos Não Tripulados (VANTs / drones) na área de influência da foz do Rio Doce (ES), o protocolo possui arquitetura modular e aberta, podendo ser adaptado para outras espécies da fauna ou alvos ambientais mediante a preparação de novos conjuntos de dados, treinamento e avaliação dos modelos correspondentes.

---

## Visão Geral do Protocolo

O fluxo cobre todas as etapas de preparação de dados, treinamento e triagem assistida (*human-in-the-loop*), projetado para rodar em computadores convencionais de laboratório (com aceleração automática via CUDA, MPS ou retorno em CPU) e treinamento em nuvem via Google Colab:

| Etapa | Script | Função Operacional |
| :--- | :--- | :--- |
| **Fase 1** | `cut_frame_generator.py` | Extração automatizada de quadros (`.jpg`) a partir dos vídeos brutos de VANTs em intervalo configurável. |
| **Fase 2** | `frame_rename.py` | Padronização sequencial segura dos arquivos extraídos (renomeação em duas etapas com prévia e confirmação). |
| **Fase 3** | `auto_label_SAM2.py` | Rotulagem semiautomatizada assistida por inteligência artificial utilizando o *Segment Anything Model 2* (SAM2), gerando caixas delimitadoras no padrão YOLO (`.txt`). |
| **Fase 4 (Prep.)** | `dataset_split.py` | Particionamento estratificado do banco de imagens em **75% treino**, **15% validação** e **10% teste**. |
| **Fase 4 (Treino)** | `local_train.py` *(ou Google Colab)* | Treinamento da rede **YOLOv8m** em alta resolução (`1280 px`). [Acessar caderno no Google Colab](https://colab.research.google.com/drive/1YhPSNeEvKZOzGJ0srxcpqTgaEbb29pn3?usp=sharing). |
| **Fase 5 (Teste)** | `inference.py` | Inferência visual em tempo real sobre vídeo único para calibração rápida de limiares (`conf` e `IoU`). |
| **Fase 5 (Rotina)** | `triagem_lote_SAHI.py` | Triagem silenciosa (*headless*) em lote com fatiamento **SAHI** (`1080p` em memória, `~3 FPS` adaptativo) e **Filtro de Persistência Temporal** (`>= 2,0 s`, lacuna `<= 0,5 s`). |

*Observação de nomenclatura:* Os utilitários de preparação e treinamento mantêm nomes em inglês por convenção técnica, enquanto `triagem_lote_SAHI.py` foi mantido em português por ser o *script* de operação diária voltado à equipe do laboratório sem formação prévia em programação.

---

## Manual de Uso Operacional

Para pesquisadores, técnicos e estagiários que desejam apenas executar a triagem em lote no dia a dia do laboratório, consulte o guia passo a passo completo disponível neste repositório:

* **[Manual de Uso Operacional (`MANUAL_OPERACIONAL.pdf`)](./MANUAL_OPERACIONAL.pdf)** *(equivalente ao Apêndice A do TCC)*

---

## Desempenho Estatístico (Conjunto Isolado de Teste)

Modelo **YOLOv8m** treinado sobre um banco de **3.129 quadros** de campanhas realizadas entre 2022 e 2025 (2.897 positivos e 232 amostras negativas de fundo e *hard negatives* contendo espuma, cristas de ondas, reflexo solar e fauna não alvo), avaliado sobre o subconjunto isolado de teste (312 quadros):

* **Precisão (*Precision*):** `90,7%`
* **Revocação (*Recall*):** `87,0%`
* **F1-Score:** `88,8%`
* **mAP@50:** `91,2%`
* **mAP@50:95:** `52,6%`

*Nota metodológica:* O particionamento `75/15/10%` foi conduzido em nível de quadros; avaliações futuras adotarão particionamento estrito por vídeo/campanha de origem, bem como a avaliação operacional comparativa frente à triagem visual conduzida por especialista no âmbito do Projeto Megafauna.

---

## Instalação e Reprodutibilidade

1. Certifique-se de possuir **Python 3.10+** e **Git** instalados.
2. Instale as dependências mínimas do protocolo:
   ```bash
   pip install -r requirements.txt
   ```
   *(Para reprodução exata do ambiente em que o protocolo foi testado — macOS Sequoia 15.6 / Apple Silicon M1 — consulte também o arquivo `requirements_tested.txt`, quando disponível.)*
3. Baixe os pesos calibrados do modelo (**`best.pt`**) na aba **[Releases](../../releases)** deste repositório e salve o arquivo na mesma pasta do *script* `triagem_lote_SAHI.py`.

---

## Como Executar a Triagem em Lote

No terminal integrado do VSCode (ou terminal do sistema), dentro da pasta do projeto, execute:

```bash
python triagem_lote_SAHI.py
```
*(No macOS ou Linux, utilize `python3 triagem_lote_SAHI.py`.)*

Selecione a pasta contendo os vídeos de VANTs (`.mp4` ou `.mov`). O algoritmo preserva integralmente os arquivos brutos originais no disco (padronizando vídeos >1080p para Full HD apenas em memória) e gera automaticamente na pasta selecionada:

* `Tabela_Resumo_Avistagens.csv` — resumo por vídeo com total de eventos, minutagens (`MM:SS`) e confianças preditivas;
* `Relatorio_Balizadores.csv` — detalhamento evento a evento (início, pico, duração estimada, máximo de detecções simultâneas e arquivo de recorte);
* `prints_deteccoes/` — recortes visuais anotados no instante de maior confiança para conferência humana imediata;
* `fine_tuning/` — quadros limpos (`images/`) e coordenadas YOLO (`labels/`) de eventos com confiança `>= 0,80` para ciclos futuros de recalibração.

### Boas Práticas e Limitações Operacionais
* **Curadoria obrigatória em `fine_tuning/`:** todas as imagens e anotações salvas automaticamente devem ser revisadas antes de entrar em novos treinos. Para evitar viés de confirmação (*confirmation bias*), recomenda-se combinar esses registros com casos limítrofes (`0,45–0,79`) e reinserir os falsos positivos descartados (ex.: espuma densa, aves) como *hard negatives* (arquivos `.txt` vazios).
* **Ausência de rastreamento individual:** o Filtro de Persistência Temporal monitora a continuidade de detecções da classe-alvo, sem rastrear indivíduos específicos. Assim, a duração registrada é uma estimativa operacional e um mesmo encontro pode ser fragmentado em mais de um evento caso ocorram lacunas superiores a `0,5 s`.
* **Reexecução na mesma pasta:** faça cópia das planilhas e pastas de saída antes de rodar novamente sobre o mesmo diretório, pois uma nova execução sobrescreve os arquivos de mesmo nome.

---

## Autor, Orientação e Citação

* **Autor:** Marcos Eduardo Dias Rocha — Graduando em Oceanografia (UFES) | Labnecton/UFES
* **Orientador:** Prof. Dr. Agnaldo Silva Martins (Labnecton/UFES)
* **Coorientação técnica:** João Batista Teixeira

Se utilizar este protocolo ou os códigos em trabalhos acadêmicos ou relatórios técnicos, cite o Trabalho de Conclusão de Curso:

> ROCHA, Marcos Eduardo Dias. *Deep Learning Aplicado ao Monitoramento de Cetáceos: Protocolo Metodológico de Detecção Automatizada de Pontoporia blainvillei em Imagens de VANTs utilizando YOLOv8, SAM2 e SAHI*. 2026. Trabalho de Conclusão de Curso (Graduação em Oceanografia) – Universidade Federal do Espírito Santo, Vitória, 2026.

---

## Licença

Este repositório adota licenciamento duplo para adequação técnica entre software e documentação:
* **Códigos-fonte (`.py` e caderno `.ipynb`):** licenciados sob a **[Licença MIT](https://opensource.org/licenses/MIT)** (uso livre para fins acadêmicos, científicos e de conservação, mantendo os créditos autorais).
* **Documentação, Manual Operacional e textos:** licenciados sob **[Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/)**.
