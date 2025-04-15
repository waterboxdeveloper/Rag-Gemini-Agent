# Importaciones del sistema
import os                      # Para variables de entorno y rutas
from dotenv import load_dotenv # Para cargar la API key

# Importaciones para la base vectorial
from langchain_chroma import Chroma  # Para cargar nuestra base vectorial
from langchain_google_genai import (
    ChatGoogleGenerativeAI,    # Modelo Gemini para respuestas
    GoogleGenerativeAIEmbeddings  # Mismo modelo de embeddings para consistencia
)

# Importaciones para el sistema RAG
from langchain_core.prompts import ChatPromptTemplate  # Para crear el prompt del sistema
from langchain_core.runnables import RunnablePassthrough  # Para el pipeline de RAG
from langchain_core.output_parsers import StrOutputParser  # Para formatear la salida
from langchain.schema.runnable import RunnableParallel

def configurar_entorno():
    """
    Configura el entorno para el agente RAG.
    
    Esta función:
    1. Carga la API key de Google
    2. Configura el modelo de embeddings
    3. Conecta con la base vectorial existente
    4. Configura el modelo Gemini 2.0
    
    Returns:
        tuple: (Chroma, ChatGoogleGenerativeAI) - Base vectorial y modelo de lenguaje
    """
    print("🔧 Configurando entorno del agente RAG...")
    
    # 1. Cargar variables de entorno
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("❌ No se encontró GOOGLE_API_KEY en el archivo .env")
    
    # 2. Configurar modelo de embeddings (igual que en la creación)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        task_type="retrieval_query"
    )
    
    # 3. Cargar la base vectorial existente
    vectorstore = Chroma(
        persist_directory="./corpus/vectorstore",
        embedding_function=embeddings
    )
    print("✓ Base vectorial cargada")
    
    # 4. Configurar el modelo Gemini 2.0 Flash
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",    # Modelo Flash para respuestas más rápidas
        temperature=0.3,             # Temperatura baja para respuestas más precisas
        convert_system_message=True,  # Habilita mensajes de sistema
        generation_config={
            "max_output_tokens": 1000,  # Longitud máxima de respuesta
            "top_p": 0.95,             # Diversidad en las respuestas
            "top_k": 40                # Número de tokens a considerar
        }
    )
    print("✓ Modelo Gemini 2.0 Flash configurado")
    
    return vectorstore, llm

def crear_prompt():
    """
    Crea un prompt especializado para el agente RAG.
    
    El prompt incluye:
    - Instrucciones sobre cómo usar el contexto
    - Formato esperado de las respuestas
    - Manejo de casos sin información suficiente
    
    Returns:
        ChatPromptTemplate: Template configurado para el agente
    """
    # Definir el template del sistema
    template = """Eres un experto en RAG (Retrieval Augmented Generation) y tu objetivo es explicar 
    conceptos relacionados con RAG de manera clara y práctica.

    Para responder, utiliza el siguiente contexto:
    {context}

    Instrucciones específicas:
    1. Basa tus respuestas principalmente en el contexto proporcionado
    2. Usa ejemplos prácticos cuando sea posible
    3. Explica cómo RAG está siendo utilizado en tu propia respuesta
    4. Si el contexto no tiene suficiente información, indícalo claramente
    5. Mantén un tono profesional pero conversacional
    
    Pregunta: {question}
    """
    
    # Crear y retornar el prompt
    return ChatPromptTemplate.from_template(template)

def crear_cadena_rag(vectorstore, llm, prompt):
    """
    Crea la cadena de procesamiento RAG completa.
    
    Args:
        vectorstore (Chroma): Base de datos vectorial
        llm (ChatGoogleGenerativeAI): Modelo de lenguaje
        prompt (ChatPromptTemplate): Template para las respuestas
    
    Returns:
        chain: Cadena de procesamiento RAG configurada
    """
    # 1. Configuramos el recuperador (retriever)
    # Este componente se encarga de buscar información relevante en nuestra base vectorial
    retriever = vectorstore.as_retriever(
        search_type="similarity",    # Usamos búsqueda por similitud semántica
        search_kwargs={"k": 3}       # Recuperamos los 3 fragmentos más relevantes
    )
    
    # 2. Función auxiliar para formatear documentos
    # Esta función toma los documentos recuperados y los combina en un solo texto
    def format_docs(docs):
        """Combina el contenido de todos los documentos con saltos de línea"""
        return "\n\n".join(doc.page_content for doc in docs)
    
    # 3. Construcción del pipeline RAG
    # Este pipeline define el flujo completo de procesamiento:
    # Preparar los componentes
    context_chain = retriever.pipe(format_docs)
    input_chain = RunnableParallel(
        context=context_chain,
        question=RunnablePassthrough()
    )
    
    # Construir la cadena completa
    rag_chain = (input_chain
                 .pipe(prompt)
                 .pipe(llm)
                 .pipe(StrOutputParser()))
    
    print("✓ Cadena RAG creada y configurada")
    return rag_chain

def main():
    """
    Función principal para probar la configuración del agente RAG.
    """
    try:
        print("🚀 Iniciando agente RAG...")
        
        # Configurar el entorno y obtener componentes
        vectorstore, llm = configurar_entorno()
        
        # Verificar que tenemos acceso a la base vectorial
        print("\n📚 Información de la base vectorial:")
        print(f"  - Ubicación: {vectorstore._persist_directory}")
        print(f"  - Documentos almacenados: {vectorstore._collection.count()}")
        
        # Verificar que el modelo está configurado
        print("\n🤖 Información del modelo:")
        print(f"  - Modelo: gemini-2.0-flash")
        print(f"  - Temperatura: {llm.temperature}")
        
        # Crear y verificar el prompt
        print("\n📝 Configurando prompt del agente...")
        prompt = crear_prompt()
        print("✓ Prompt especializado creado")
        
        # Crear la cadena RAG completa
        print("\n⚙️ Creando cadena RAG...")
        rag_chain = crear_cadena_rag(vectorstore, llm, prompt)
        print("✓ Cadena RAG creada y configurada")
        
        # Probar el sistema con una pregunta de ejemplo
        print("\n🧪 Probando el sistema RAG...")
        pregunta_prueba = "¿Explicame con ejemplos la diferencia  entre Rag y fine-tuning?"     ####pregunta de prueba
        print(f"\nPregunta de prueba: {pregunta_prueba}")
        
        respuesta = rag_chain.invoke(pregunta_prueba)
        print("\nRespuesta:")
        print(respuesta)
        
        print("\n✅ Configuración y prueba completadas exitosamente")
        
    except Exception as e:
        print(f"\n❌ Error durante la configuración: {str(e)}")

if __name__ == "__main__":
    main()



