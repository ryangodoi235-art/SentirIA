"""SentirIA: interface Gradio para Hugging Face ZeroGPU."""
import gradio as gr
import spaces
from modelo import classificar

VAZIO = {"Positivo": 0.0, "Negativo": 0.0, "Neutro": 0.0}

@spaces.GPU(duration=60)
def analisar(texto):
    if not str(texto or "").strip():
        return "⚠️ Digite uma mensagem para analisar.", VAZIO
    try:
        rotulo, probabilidades = classificar(texto)
        emojis = {"Positivo": "😊", "Negativo": "😠", "Neutro": "😐"}
        return f"## {emojis.get(rotulo, '🧠')} Resultado: **{rotulo}**", probabilidades
    except ValueError as exc:
        return f"⚠️ {exc}", VAZIO
    except Exception as exc:
        print(f"Erro ao classificar: {exc}", flush=True)
        raise gr.Error("Falha na análise. Verifique os logs de execução.") from exc

with gr.Blocks(title="SentirIA | NLP em Português", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 SentirIA — Análise de Sentimentos\nAplicação acadêmica de NLP com DistilBERT multilíngue, executada no Hugging Face Spaces, sem API externa de inferência.")
    texto = gr.Textbox(label="Digite uma avaliação ou mensagem", lines=5, placeholder="Ex.: O atendimento foi excelente!")
    botao = gr.Button("🔍 Analisar sentimento", variant="primary")
    with gr.Row():
        resposta = gr.Markdown("Aguardando análise...")
        pontuacoes = gr.Label(label="Pontuações do modelo", num_top_classes=3)
    botao.click(fn=analisar, inputs=texto, outputs=[resposta, pontuacoes])
    texto.submit(fn=analisar, inputs=texto, outputs=[resposta, pontuacoes])
    gr.Examples(
        examples=[["Adorei o serviço, foi maravilhoso!"], ["O aplicativo trava muito e estou insatisfeito."], ["O pedido chegou ontem de manhã."]],
        inputs=texto
    )
    gr.Markdown("**Nota:** scores do classificador não garantem acerto ou calibração. O modelo pode errar com ironia e frases ambíguas.")

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False)
