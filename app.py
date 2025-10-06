import os
from flask import Flask, request, jsonify, send_file
# Importa o SDK oficial do Google/Gemini
from google import genai
from google.genai.errors import APIError

# ----------------------------------------------------
# 1. CONFIGURAÇÕES
# ----------------------------------------------------
app = Flask(__name__)

# Inicializa o cliente do Gemini.
# O SDK busca a chave da variável de ambiente GEMINI_API_KEY automaticamente.
try:
    client = genai.Client()
    print("Cliente Gemini inicializado com sucesso.")
except Exception as e:
    print(f"ATENÇÃO: Cliente Gemini não inicializado. Chave GEMINI_API_KEY ausente ou inválida. Erro: {e}")
    client = None

# ----------------------------------------------------
# 2. FUNÇÃO CENTRAL: CHAMA O MODELO GEMINI
# ----------------------------------------------------

def generate_gemini_response(conversation_history):
    """
    Recebe o histórico completo e chama o modelo Gemini.
    Retorna o texto da resposta da IA ou uma mensagem de erro.
    """
    if client is None:
        return "Erro de configuração: Chave da API Gemini não inicializada no servidor.", 500

    try:
        # Chamada principal: envia a lista de mensagens (o histórico/contexto)
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=conversation_history,
            config={
                'temperature': 0.7 
            }
        )

        return response.text, 200

    except APIError as e:
        return f"Erro da API Gemini: {e}", 500
    except Exception as e:
        return f"Erro interno ao gerar conteúdo: {e}", 500

# ----------------------------------------------------
# 3. ROTAS WEB
# ----------------------------------------------------

# Rota principal (entrega o HTML para o usuário)
@app.route("/")
def index():
    # Isso serve o arquivo index.html que criamos
    return send_file("index.html")

# Rota /chat (recebe a requisição do JavaScript e chama a IA)
@app.route("/chat", methods=["POST"])
def chat():
    """
    Endpoint que recebe o histórico de mensagens do cliente,
    chama a IA para gerar a próxima resposta e a retorna.
    """
    try:
        data = request.get_json()
        
        # Recebemos o histórico do JavaScript no formato {"messages": [ ... ]}
        conversation_history = data.get("messages")

        if not conversation_history or not isinstance(conversation_history, list):
            return jsonify({"error": "O campo 'messages' (histórico da conversa) é obrigatório e deve ser uma lista."}), 400

        # Chama a função que interage com o Gemini
        ia_response_text, status_code = generate_gemini_response(conversation_history)

        return jsonify({"response": ia_response_text}), status_code

    except Exception as e:
        return jsonify({"error": f"Erro interno do servidor: {e}"}), 500

# ----------------------------------------------------
# 4. EXECUÇÃO
# ----------------------------------------------------

if __name__ == "__main__":
    # Roda localmente para testes
    app.run(debug=True, host='0.0.0.0', port=os.environ.get('PORT', 5000))
