# Relatório técnico — SentirIA

## 1. Objetivo
Construir e disponibilizar uma aplicação de NLP que identifique sentimentos em mensagens escritas em português.

## 2. Modelo escolhido
O SentirIA utiliza o modelo pré-treinado `lxyuan/distilbert-base-multilingual-cased-sentiments-student`, disponível no Hugging Face. A arquitetura é baseada em DistilBERT, uma variante compacta de Transformer. O modelo produz scores para **positivo**, **negativo** e **neutro**.

## 3. Metodologia
- **Dados:** 36 frases demonstrativas rotuladas manualmente (12 por classe). Não representam amostra aleatória da população.
- **Pré-processamento:** remoção de espaços nas bordas; preservação de acentos e pontuação.
- **Tokenização:** tokenizador do próprio modelo, com truncamento e limite de 256 tokens.
- **Treinamento:** não houve novo treinamento nem fine-tuning; usamos o modelo já treinado.
- **Avaliação:** accuracy, precision, recall, F1-score macro e matriz de confusão calculados no Colab.
- **Deploy:** Gradio no Hugging Face Spaces com ZeroGPU. A inferência utiliza o próprio ambiente do Space, sem uma API cloud de outro provedor de modelos.

## 4. Justificativas técnicas
**Por que DistilBERT?** Modelo relativamente compacto e adequado a classificação de texto, com suporte multilíngue.

**Por que 256 tokens?** Reduz o custo computacional e é suficiente para exemplos curtos; mensagens longas podem ser truncadas.

**Por que F1 macro?** Atribui o mesmo peso às três classes, em vez de privilegiar apenas as mais frequentes.

**Por que modelo pré-treinado?** Permite configurar e publicar um classificador sem os custos de treinar outro modelo com poucos exemplos.

## 5. Resultados
**Pendente de medição.** Execute `notebooks/SentirIA_Colab.ipynb` e registre os resultados reais. Não atribuir valores inventados.

## 6. Limitações
A avaliação é exploratória devido ao dataset pequeno e construído manualmente. Modelos de sentimento podem falhar com sarcasmo, negações complexas, ambiguidades e textos fora do domínio. Scores não equivalem necessariamente a probabilidades calibradas.

## 7. Demonstração
https://huggingface.co/spaces/darkmonsterbr10/NPLProject

## 8. Referências
- https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student
- https://huggingface.co/docs/transformers
- https://www.gradio.app/
