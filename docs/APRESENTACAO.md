# Roteiro de apresentação — SentirIA (10 slides)

1. **Capa:** SentirIA — Análise de Sentimentos em Português; integrantes e disciplina.
2. **Problema:** organizações recebem muitas mensagens e precisam resumir a percepção de clientes.
3. **O que é NLP:** IA aplicada à linguagem humana; classificação de textos.
4. **Solução:** usuário envia texto; sistema devolve classe e scores.
5. **Modelo:** DistilBERT multilíngue pré-treinado; três classes; sem novo treinamento.
6. **Tecnologias:** Python, Transformers, Gradio, Hugging Face Spaces, Colab.
7. **Pipeline:** 36 frases → limpeza → tokenização → inferência → avaliação → deploy.
8. **Resultados:** preencher com accuracy, macro-F1, precision, recall e matriz de confusão obtidos no Colab — não inventar números.
9. **Demonstração:** https://huggingface.co/spaces/darkmonsterbr10/NPLProject — testar mensagens positivas, negativas e neutras.
10. **Conclusão:** protótipo funcional com limitações de amostra, sarcasmo, ambiguidade e desempenho fora de domínio.

## Perguntas possíveis
**O projeto treinou uma IA?** Não. Configurou e avaliou um modelo pré-treinado.

**Por que 256 tokens?** Para limitar processamento; textos maiores podem ser cortados.

**O que significa F1 macro?** Média dos F1 por classe, com pesos iguais.

**O que acontece se o modelo errar?** É uma previsão estatística; os erros podem ser analisados pela matriz de confusão.
