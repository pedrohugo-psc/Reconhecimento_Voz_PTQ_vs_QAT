# Comparação entre Post-Training Quantization e Quantization-Aware Training de 8 a 2 Bits no Reconhecimento de Palavras-Chave

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pedrohugo-psc/Reconhecimento_Voz_PTQ_vs_QAT/blob/main/Reconhecimento_Voz_PTQ_vs_QAT.ipynb)

- **Instituição:** Universidade Federal da Bahia (UFBA) — Escola Politécnica / Programa de Pós-Graduação em Engenharia Elétrica e Computação (PPGEEC)
- **Disciplina:** Otimização (`PPGEE0016`) — `2026.2`
- **Professor:** Prof. Dr. Edmar Egidio Purcino de Souza
- **Aluno:** Pedro Hugo Passos da Silva Carlos
- **Avaliação:** Avaliação II — Trabalho Computacional

---

## Resumo

Este repositório apresenta uma comparação sistemática entre as técnicas *Post-Training Quantization* (PTQ) e *Quantization-Aware Training* (QAT), incluindo precisões *sub-8-bit* de 4 e 2 bits, aplicadas ao reconhecimento de palavras-chave (*keyword spotting*). Tomando como referência o *pipeline* embarcado no ESP32-S3 via Edge Impulse [1], o modelo 1D-CNN (1.974 parâmetros) com entrada MFCC normalizada por CMVN é reproduzido em PyTorch sob quantização simulada (*fake quantization*) para isolar o efeito das estratégias PTQ (*Min-Max* e MSE) e QAT (Padrão, LSQ, LSQ+ e LSQ+ Híbrido) nas precisões W8A8 (`4x`), W4A4 (`8x`) e W2A2 (`16x`). No conjunto de teste isolado de 252 amostras, o *baseline* FP32 atingiu 91,27% de acurácia; em 8 bits, o PTQ já preservou o desempenho original e o QAT Padrão obteve o maior resultado geral (91,67%); em precisões *sub-8-bit*, o QAT LSQ liderou em 4 bits (90,87%) e em 2 bits (86,51%), enquanto o PTQ *Min-Max* colapsou para 19,05% em 2 bits e o LSQ+ Híbrido recuperou a acurácia para 85,32% ao restringir o fator de deslocamento nulo nas ativações ReLU.

---

## Resultados Consolidados (Conjunto de Teste Isolado — `252` amostras)

| Modelo | Comp. | Acc (%) | Δ FP32 | Δ PTQ-MSE | Loss | AUC | F1-W |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline FP32** | 1x | 91,27 | 0,00 | — | 0,4191 | 0,9893 | 0,9131 |
| PTQ W8A8 (*Min-Max*) | 4x | 91,27 | +0,00 p.p. | +0,40 p.p. | 0,4183 | 0,9894 | 0,9128 |
| PTQ W8A8 (MSE) | 4x | 90,87 | −0,40 p.p. | 0,00 p.p. | 0,4162 | 0,9896 | 0,9090 |
| **QAT Padrão W8A8** | 4x | **91,67** | **+0,40 p.p.** | **+0,79 p.p.** | 0,4507 | 0,9884 | **0,9173** |
| QAT LSQ W8A8 | 4x | 91,27 | +0,00 p.p. | +0,40 p.p. | 0,4580 | 0,9876 | 0,9130 |
| QAT LSQ+ W8A8 | 4x | 90,48 | −0,79 p.p. | −0,40 p.p. | 0,4450 | 0,9883 | 0,9048 |
| QAT LSQ+ Híb. W8A8 | 4x | 90,48 | −0,79 p.p. | −0,40 p.p. | 0,4556 | 0,9885 | 0,9052 |
| PTQ W4A4 (*Min-Max*) | 8x | 86,90 | −4,37 p.p. | −2,38 p.p. | 0,6890 | 0,9811 | 0,8693 |
| PTQ W4A4 (MSE) | 8x | 89,29 | −1,98 p.p. | 0,00 p.p. | 0,4882 | 0,9868 | 0,8929 |
| QAT Padrão W4A4 | 8x | 89,68 | −1,59 p.p. | +0,40 p.p. | 0,4421 | 0,9890 | 0,8966 |
| **QAT LSQ W4A4** | 8x | **90,87** | **−0,40 p.p.** | **+1,59 p.p.** | 0,5068 | 0,9869 | **0,9094** |
| QAT LSQ+ W4A4 | 8x | 90,08 | −1,19 p.p. | +0,79 p.p. | 0,5133 | 0,9851 | 0,9007 |
| QAT LSQ+ Híb. W4A4 | 8x | 88,49 | −2,78 p.p. | −0,79 p.p. | 0,4764 | 0,9862 | 0,8861 |
| PTQ W2A2 (*Min-Max*) | 16x | 19,05 | −72,22 p.p. | −60,32 p.p. | 11,5572 | 0,6021 | 0,1343 |
| PTQ W2A2 (MSE) | 16x | 79,37 | −11,90 p.p. | 0,00 p.p. | 0,8546 | 0,9577 | 0,7955 |
| QAT Padrão W2A2 | 16x | 85,32 | −5,95 p.p. | +5,95 p.p. | 0,5197 | 0,9765 | 0,8540 |
| **QAT LSQ W2A2** | 16x | **86,51** | **−4,76 p.p.** | **+7,14 p.p.** | **0,4037** | **0,9816** | **0,8663** |
| QAT LSQ+ W2A2 | 16x | 83,33 | −7,94 p.p. | +3,97 p.p. | 0,4992 | 0,9736 | 0,8353 |
| QAT LSQ+ Híb. W2A2 | 16x | 85,32 | −5,95 p.p. | +5,95 p.p. | 0,4703 | 0,9765 | 0,8528 |

---

## Estrutura do Repositório

- `Reconhecimento_Voz_PTQ_vs_QAT.ipynb` — Notebook completo espelhando o artigo, com pré-processamento MFCC, treinamento FP32, PTQ (*Min-Max* e MSE), QAT Padrão, QAT LSQ, QAT LSQ+, QAT LSQ+ Híbrido, curvas de convergência e síntese comparativa.
- `Artigo_Reconhecimento_Voz_PTQ_vs_QAT/` — Código-fonte LaTeX (padrão IEEE) e PDF compilado do artigo.
- `baseline_fp32.pth` — Pesos salvos do melhor *checkpoint* do modelo FP32.
- `requirements.txt` — Dependências Python para execução local em CPU.

---

## Como Executar

### 1. Localmente
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Coloque a pasta do conjunto de dados `command_voice_tcc-export` (contendo `training/` e `testing/`) na raiz do repositório ou na pasta pai (`../command_voice_tcc-export`) e execute o notebook `Reconhecimento_Voz_PTQ_vs_QAT.ipynb`.

### 2. No Google Colab
1. Abra diretamente pelo botão **Open in Colab** no topo deste README (ou em **Arquivo → Abrir notebook → GitHub → `pedrohugo-psc/Reconhecimento_Voz_PTQ_vs_QAT`**).
2. Execute as células normalmente: quando o conjunto de dados não é encontrado localmente, a primeira célula de código baixa e descompacta automaticamente o arquivo `.zip` público do Google Drive ([command_voice_tcc-export.zip](https://drive.google.com/file/d/1_GRemewQVpQWeaE-NlpXi78GE6IGiJPR/view?usp=sharing)) e garante o suporte do `torchaudio` no ambiente Colab.

---

## Referências

- **[1]** P. H. P. d. S. Carlos, "Sistema embarcado para reconhecimento de palavras usando ESP32-S3 e TinyML," Trabalho de Conclusão de Curso (Engenharia de Computação), Escola Politécnica, Universidade Federal da Bahia (UFBA), Salvador, BA, Brasil, maio 2025.
- **[2]** P. H. Pereira, W. Beccaro, and M. A. Ramírez, "Evaluating robustness to noise and compression of deep neural networks for keyword spotting," *IEEE Access*, vol. 11, 2023.
- **[3]** L. Ravaglia, M. Rusci, D. Nadalini, A. Capotondi, F. Conti, and L. Benini, "A TinyML platform for on-device continual learning with quantized latent replays," *IEEE Journal on Emerging and Selected Topics in Circuits and Systems*, vol. 11, no. 4, Dec. 2021.
- **[4]** H. Zhao, D. Liu, and H. Li, "Efficient integer-arithmetic-only convolutional networks with bounded ReLU," in *Proc. IEEE International Symposium on Circuits and Systems (ISCAS)*, 2021.
- **[5]** S.-T. Lin, Z. Li, Y.-H. Cheng, H.-W. Kuo, R.-H. Wang, N.-J. Sung, C.-C. Lu, and K.-T. Tang, "LG-LSQ: Learned gradient linear symmetric quantization for low-precision integer hardware," in *Proc. IEEE 5th International Conference on Artificial Intelligence Circuits and Systems (AICAS)*, 2023.
- **[6]** Y. Bhalgat, J. Lee, M. Nagel, T. Blankevoort, and N. Kwak, "LSQ+: Improving low-bit quantization through learnable offsets and better initialization," in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2020.
- **[7]** S. K. Esser, J. L. McKinstry, D. Bablani, R. Appuswamy, and D. S. Modha, "Learned step size quantization," in *Proc. International Conference on Learning Representations (ICLR)*, 2020.
- **[8]** M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, and T. Blankevoort, "A white paper on neural network quantization," *arXiv:2106.08295*, 2021.
- **[9]** A. Antoniou and W.-S. Lu, *Practical Optimization: Algorithms and Engineering Applications*. New York, NY, USA: Springer Science+Business Media, 2007.
- **[10]** E. E. P. d. Souza, "Notas de aula — otimização (PPGEE0016)," Programa de Pós-Graduação em Engenharia Elétrica e Computação, Universidade Federal da Bahia (UFBA), 2026.
