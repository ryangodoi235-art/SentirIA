# 🧠 SentirIA — Análise de Sentimentos em Português

Projeto acadêmico de **Processamento de Linguagem Natural (NLP)**, desenvolvido para classificar avaliações e mensagens em **Positivo**, **Negativo** ou **Neutro**.

**🚀 [Experimente a aplicação no Hugging Face Spaces](https://huggingface.co/spaces/darkmonsterbr10/NPLProject)**

## Tecnologias
- Python, Gradio e Hugging Face Transformers
- Modelo: [DistilBERT multilíngue para sentimentos](https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student)
- Hospedagem: Hugging Face Spaces ZeroGPU
- Avaliação: scikit-learn, pandas e matplotlib

## Estrutura
```
app.py                      # Interface Gradio com ZeroGPU
modelo.py                   # Inferência usando Transformers
requirements.txt            # Dependências da aplicação
dados/avaliacoes.csv        # 36 frases de demonstração (12 por classe)
notebooks/SentirIA_Colab.ipynb # Pipeline e avaliação no Colab
docs/RELATORIO.md            # Explicação técnica e limitações
docs/APRESENTACAO.md         # Roteiro de 10 slides
```

## Como executar
O aplicativo foi configurado para **ZeroGPU**. O código em `app.py` usa `@spaces.GPU` e `modelo.py` usa CUDA. Para execução local sem CUDA, é necessário adaptar o pipeline para CPU e remover a exigência de ZeroGPU.

Para reproduzir a avaliação, abra `notebooks/SentirIA_Colab.ipynb` no Google Colab e execute as células sequencialmente.

## Pipeline do trabalho
1. Carregar 36 avaliações em português, rotuladas manualmente.
2. Limpar espaços nas bordas e tokenizar em subpalavras.
3. Carregar classificador multilíngue pré-treinado (sem novo fine-tuning).
4. Calcular acurácia, precisão, recall, F1 macro e matriz de confusão.
5. Disponibilizar interface no Hugging Face Spaces.

> **Importante:** as 36 frases são um conjunto ilustrativo, não um benchmark. As métricas devem ser calculadas executando o notebook e não indicam desempenho generalizável.

## Entrega acadêmica
A atividade original solicitou notebook do Colab + link do deploy. A execução do notebook e os resultados reais devem ser preservados antes da entrega.

## Referências
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Gradio](https://www.gradio.app/)
- [Hugging Face ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)
