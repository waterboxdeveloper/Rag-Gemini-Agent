# 🤖 RAG Gemini Agent


Sistema RAG (Retrieval Augmented Generation) especializado en explicar conceptos y funcionamiento de sistemas RAG. Utiliza Gemini 2.0 Flash para generar respuestas contextualizadas basadas en documentación técnica.

## ✨ Características Principales

* 🔍 Procesamiento inteligente de documentos
* 🧮 Embeddings optimizados con Google AI
* 📚 Base de datos vectorial ChromaDB
* 🤖 Generación con Gemini 2.0 Flash
* 🎯 Respuestas precisas y contextualizadas

## 🛠️ Tecnologías

| Tecnología | Propósito |
|------------|-----------|
| Python 3.x | Lenguaje base |
| Gemini 2.0 Flash | Modelo generativo |
| LangChain | Framework RAG |
| ChromaDB | Base vectorial |

## 🚀 Inicio Rápido

```bash
# Clonar repositorio
git clone = https://github.com/waterboxdeveloper/Rag-Gemini-Agent.git
cd rag-gemini-agent

# Configurar entorno
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
pip install -r requirements.txt

# Configurar API key
cp .env.example .env
# Añadir GOOGLE_API_KEY en .env
```

## 📂 Estructura

```
rag-gemini-agent/
├── corpus/
│   ├── documentos/     # Documentación técnica
│   └── vectorstore/    # Base de datos vectorial
├── 01_procesamiento_documentos.py
├── 02_agente_rag.py
├── requirements.txt
└── .env
```

## 💻 Uso

### Procesamiento de Documentos
```bash
python 01_procesamiento_documentos.py
```

### Ejecución del Agente
```bash
python 02_agente_rag.py
```

## 🔧 Detalles Técnicos

### Procesamiento
* Chunking: 1000 caracteres
* Superposición: 200 caracteres
* Embeddings: Google AI
* Almacenamiento: ChromaDB

### Sistema RAG
* Modelo: Gemini 2.0 Flash
* Framework: LangChain
* Base Vectorial: ChromaDB
* Pipeline: Recuperación + Generación

## 👤 Autor

EconomyC0der

* 🌐 GitHub: [@EconomyC0der](https://github.com/EconomyC0der)

## 📄 Licencia

Este proyecto está bajo la licencia MIT. 