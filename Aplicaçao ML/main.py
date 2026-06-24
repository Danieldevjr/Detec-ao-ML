# main.py
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import base64

# Inicializa a API
app = FastAPI(title="API de Visão Computacional - Caio e Daniel")

# Configuração de CORS (Permite que o Frontend se comunique com o Backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Em produção, coloque o domínio exato do frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carrega o modelo YOLOv8 pré-treinado (versão nano para ser leve e rápido)
# Na primeira execução, ele fará o download do arquivo yolov8n.pt automaticamente
model = YOLO('yolov8n.pt')

@app.post("/detectar/")
async def detectar_objetos(file: UploadFile = File(...)):
    try:
        # 1. Lê a imagem enviada
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # 2. Faz a inferência com o modelo YOLO
        resultados = model(img)
        
        # 3. Desenha as caixas (bounding boxes) na imagem
        img_processada = resultados[0].plot()

        # 4. Converte a imagem processada para Base64 para enviar ao Frontend
        _, buffer = cv2.imencode('.jpg', img_processada)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "status": "sucesso",
            "imagem_resultado": img_base64
        }
    except Exception as e:
        return {"status": "erro", "mensagem": str(e)}

# Para rodar o servidor: uvicorn main:app --reload