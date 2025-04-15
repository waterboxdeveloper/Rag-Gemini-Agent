# Importaciones del sistema
import os                      # Para operaciones del sistema de archivos
import glob                    # Para búsqueda de archivos con patrones
from pathlib import Path      # Para manejo de rutas multiplataforma

# Importaciones para configuración
from dotenv import load_dotenv # Para cargar variables de entorno

# Importaciones para procesamiento de texto
from langchain_community.document_loaders import TextLoader     # Para cargar archivos .txt
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Para dividir textos en chunks

# Importaciones para embeddings y base de datos vectorial
from langchain_google_genai import GoogleGenerativeAIEmbeddings  # Modelo de embeddings de Google
from langchain_chroma import Chroma  # Base de datos vectorial

def configurar_entorno():
    """
    Configura el entorno inicial para el procesamiento de documentos.
    
    Esta función realiza dos tareas principales:
    1. Carga las variables de entorno (especialmente la API key de Google)
    2. Crea los directorios necesarios para documentos y base de datos
    
    Returns:
        dict: Diccionario con las rutas de los directorios configurados
              - docs_dir: Directorio para documentos de entrada
              - db_dir: Directorio para la base de datos vectorial
    """
    print("🔧 Configurando entorno...")
    
    # 1. Cargar variables de entorno desde archivo .env
    load_dotenv()
    
    # Verificar que tenemos la API key necesaria
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("❌ No se encontró GOOGLE_API_KEY en el archivo .env")
    
    # 2. Definir estructura de directorios
    config = {
        "docs_dir": "./corpus",                # Directorio existente con documentos
        "db_dir": "./corpus/vectorstore"       # Subdirectorio para la base vectorial
    }
    
    # 3. Crear directorios si no existen
    for nombre, ruta in config.items():
        if not os.path.exists(ruta):
            os.makedirs(ruta)
            print(f"📁 Creado directorio {nombre}: {ruta}")
        else:
            print(f"✓ Directorio {nombre} ya existe: {ruta}")
    
    return config

def procesar_documentos(ruta_documentos):
    """
    Procesa los archivos .txt del directorio especificado y los divide en chunks.
    
    Args:
        ruta_documentos (str): Ruta al directorio que contiene los archivos .txt
    
    Returns:
        list: Lista de documentos procesados y divididos en chunks
    """
    print("\n📚 Procesando documentos...")
    
    # 1. Obtener lista de archivos .txt
    archivos = glob.glob(os.path.join(ruta_documentos, "*.txt"))
    print(f"📄 Encontrados {len(archivos)} archivos para procesar")
    
    # 2. Lista para almacenar todos los documentos
    documentos = []
    
    # 3. Configurar el divisor de texto
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,        # Tamaño de cada chunk en caracteres
        chunk_overlap=200,      # Superposición entre chunks para mantener contexto
        length_function=len,    # Función para medir longitud del texto
        separators=["\n\n", "\n", " ", ""]  # Orden de preferencia para dividir
    )
    
    # 4. Procesar cada archivo
    for archivo in archivos:
        print(f"  - Procesando: {os.path.basename(archivo)}")
        # Cargar el documento
        loader = TextLoader(archivo)
        # Cargar y dividir en chunks
        documento = loader.load()
        chunks = text_splitter.split_documents(documento)
        documentos.extend(chunks)
        print(f"    → Creados {len(chunks)} chunks")
    
    print(f"\n✅ Procesamiento completado:")
    print(f"  - Total de documentos: {len(archivos)}")
    print(f"  - Total de chunks: {len(documentos)}")
    
    return documentos

def crear_base_vectorial(documentos, ruta_db):
    """
    Crea la base de datos vectorial a partir de los documentos procesados.
    
    Args:
        documentos (list): Lista de documentos divididos en chunks
        ruta_db (str): Ruta donde se guardará la base de datos vectorial
    
    Returns:
        Chroma: Instancia de la base de datos vectorial creada
    """
    print("\n🔨 Creando base de datos vectorial...")
    
    # 1. Configurar el modelo de embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",  # Modelo de Google para embeddings
        task_type="retrieval_query"    # Optimizado para búsqueda y recuperación
    )
    print("✓ Modelo de embeddings configurado")
    
    # 2. Crear la base de datos vectorial
    vectorstore = Chroma.from_documents(
        documents=documentos,           # Chunks de documentos
        embedding=embeddings,           # Modelo de embeddings
        persist_directory=ruta_db       # Donde se guardarán los vectores
    )
    print(f"Base de datos creada en: {ruta_db}")
    
    return vectorstore

def main():
    """
    Función principal para probar la configuración del entorno.
    """
    try:
        print("🚀 Iniciando configuración del entorno...")
        config = configurar_entorno()
        print("\n✅ Configuración exitosa:")
        print("------------------------")
        for nombre, ruta in config.items():
            print(f"📂 {nombre}: {ruta}")
            
        # Verificar que la API key se cargó correctamente
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key:
            print("\n🔑 API Key de Google cargada correctamente")
            # Mostramos solo los primeros 10 caracteres por seguridad
            print(f"   Primeros caracteres: {api_key[:10]}...")
        
        # Procesar los documentos usando la ruta del config
        documentos = procesar_documentos(config["docs_dir"])
        print(f"\n📝 Total de documentos procesados: {len(documentos)}")
        
        # Crear la base de datos vectorial
        crear_base_vectorial(documentos, config["db_dir"])
        
    except Exception as e:
        print(f"\n❌ Error durante la configuración: {str(e)}")
        
if __name__ == "__main__":
    main()