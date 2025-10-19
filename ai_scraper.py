import streamlit as st
import time
## Loader compatible con Streamlit Cloud
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from langchain_core.output_parsers import StrOutputParser

# --- Inicialización de variables de estado ---
if 'vector_store' not in st.session_state:
    st.session_state['vector_store'] = None
if 'messages' not in st.session_state:
    st.session_state['messages'] = []
if 'url_loaded' not in st.session_state:
    st.session_state['url_loaded'] = ""

# --- Funciones Principales con Medición de Tiempos y Logging ---

def load_and_split_documents(url):
    """Carga el contenido de la URL, lo divide en fragmentos y mide el tiempo."""
    try:
        start_time = time.time()
        loader = WebBaseLoader(url)
        documents = loader.load()
        load_time = time.time() - start_time
        st.session_state['load_time'] = load_time
        if not documents:
            st.warning("No se pudo extraer contenido de la URL. Puede que el sitio esté protegido o sea dinámico.")
            return None
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50, add_start_index=True)
        chunked_documents = text_splitter.split_documents(documents)
        split_time = time.time() - start_time - load_time
        st.session_state['split_time'] = split_time
        return chunked_documents
    except Exception as e:
        st.error(f"Error al cargar o procesar la URL: {e}")
        return None

def create_vector_store(documents, embeddings):
    """Crea un almacén de vectores y mide el tiempo del proceso."""
    try:
        start_time = time.time()
        vector_store = InMemoryVectorStore(embeddings)
        vector_store.add_documents(documents)
        end_time = time.time()
        st.session_state['vector_time'] = end_time - start_time
        return vector_store
    except Exception as e:
        st.error(f"Error al crear el almacén de vectores: {e}")
        return None

def create_rag_chain(vector_store, llm):
    """Crea una cadena de Generación Aumentada por Recuperación (RAG)."""
    template = """
    Eres un asistente para tareas de preguntas y respuestas.
    Usa los siguientes fragmentos de contexto recuperado para responder la pregunta.
    Si no sabes la respuesta, simplemente di que no lo sabes.
    Sé conciso en tu respuesta.

    Pregunta: {question}
    Contexto: {context}
    Respuesta:
    """
    prompt = ChatPromptTemplate.from_template(template)
    # Usar el vector store como retriever
    def retrieve_context(inputs):
        docs = vector_store.similarity_search(inputs["question"])
        return {"context": "\n\n".join([doc.page_content for doc in docs]), "question": inputs["question"]}
    rag_chain = (
        retrieve_context
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

with st.sidebar:
    st.header("Configuración")
    url = st.text_input("Ingresa la URL del sitio web", key="url_input")
    if st.button("Cargar Sitio Web", key="load_button"):
        if url:
            with st.spinner("Procesando sitio web..."):
                chunked_docs = load_and_split_documents(url)
                if chunked_docs:
                    embeddings = OllamaEmbeddings(model="llama3.2")
                    st.session_state.vector_store = create_vector_store(chunked_docs, embeddings)
                    if st.session_state.vector_store:
                        st.session_state.url_loaded = url
                        st.session_state.messages = [] 
                        st.success("¡Sitio web procesado! Ya puedes hacer preguntas.")
                        st.info("Sitio cargado correctamente. Puedes preguntar usando el chat abajo.")
                        st.write(f"Tiempo carga contenido: {st.session_state['load_time']:.2f} s")
                        st.write(f"Tiempo división chunks: {st.session_state['split_time']:.2f} s")
                        st.write(f"Tiempo creación vector store: {st.session_state['vector_time']:.2f} s")
        else:
            st.warning("Por favor, ingresa una URL.")

if st.session_state.url_loaded:
    st.info(f"Listo para recibir preguntas sobre: **{st.session_state.url_loaded}**")
    st.write(f"Tiempo carga contenido: {st.session_state.get('load_time', 0):.2f} s")
    st.write(f"Tiempo división chunks: {st.session_state.get('split_time', 0):.2f} s")
    st.write(f"Tiempo creación vector store: {st.session_state.get('vector_time', 0):.2f} s")
else:
    st.info("Ingresa una URL en la barra lateral y haz clic en 'Cargar Sitio Web' para comenzar.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if st.session_state.vector_store:
    question = st.chat_input("Haz una pregunta sobre el sitio web...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Buscando la respuesta..."):
                start_time = time.time()
                try:
                    llm = OllamaLLM(model="llama3.2")
                    rag_chain = create_rag_chain(st.session_state.vector_store, llm)
                    result = rag_chain.invoke({"question": question})
                    end_time = time.time()
                    st.write(f"Tiempo generación respuesta: {end_time - start_time:.2f} s")
                    st.markdown(result)
                    st.session_state.messages.append({"role": "assistant", "content": result})
                except Exception as e:
                    error_message = f"Ocurrió un error: {e}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})