import nltk
import spacy
import random
import re
import unicodedata

from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

#pip install nltk spacy
#python -m spacy download es_core_news_lg

nlp_spacy = None
cs_parser_nltk = None
wordnet_lemmatizer = WordNetLemmatizer()

BASE_CONOCIMIENTO_CC = {
    "inteligencia artificial": "La Inteligencia Artificial (IA) es un campo de la informática dedicado a la creación de sistemas que pueden realizar tareas que típicamente requieren inteligencia humana...",
    "ia": "La IA, o Inteligencia Artificial, es un campo de la informática que busca crear máquinas capaces de realizar tareas que requieren inteligencia humana...",
    "machine learning": "El Machine Learning (Aprendizaje Automático) es una subdisciplina de la IA que consiste en algoritmos que permiten a las computadoras aprender de los datos...",
    "aprendizaje automatico": "El Aprendizaje Automático (Machine Learning) es una rama de la IA que desarrolla algoritmos para que las computadoras aprendan de datos...",
    "deep learning": "El Deep Learning (Aprendizaje Profundo) es un tipo de Machine Learning basado en redes neuronales artificiales con múltiples capas...",
    "aprendizaje profundo": "El Aprendizaje Profundo (Deep Learning) usa redes neuronales con muchas capas para aprender representaciones complejas de datos...",
    "nlp": "El Procesamiento de Lenguaje Natural (NLP) es un campo de la IA y la lingüística computacional...",
    "procesamiento de lenguaje natural": "El Procesamiento de Lenguaje Natural (NLP) es cómo las computadoras pueden 'entender' y 'usar' el lenguaje humano...",
    "desarrollo de software": "El desarrollo de software es el proceso de concebir, especificar, diseñar, programar, documentar, probar y corregir errores...",
    "red neuronal": "Una red neuronal artificial es un modelo computacional inspirado en la estructura y funcionamiento de las redes neuronales biológicas...",
    "redes de computadoras": "Las redes de computadoras son conjuntos de computadoras y dispositivos interconectados...",
    "red": "En informática, una red es un conjunto de equipos conectados entre sí...",
    "seguridad cibernetica": "La seguridad cibernética, o ciberseguridad, es la práctica de proteger sistemas...",
    "ciberseguridad": "La ciberseguridad es la protección de sistemas informáticos y redes...",
    "ciencia de datos": "La ciencia de datos es un campo interdisciplinario que utiliza métodos científicos...",
    "analisis de datos": "El análisis de datos es el proceso de inspeccionar, limpiar, transformar y modelar datos...",
    "estadistica": "La estadística es la disciplina que se ocupa de la recopilación, organización, análisis...",
    "algoritmo": "Un algoritmo es un conjunto finito de instrucciones o reglas bien definidas...",
    "programacion": "La programación es el proceso de crear un conjunto de instrucciones...",
    "python": "Python es un lenguaje de programación interpretado, de alto nivel y propósito general...",
    "java": "Java es un lenguaje de programación orientado a objetos, concurrente y basado en clases...",
    "computacion": "La computación es el campo del conocimiento que abarca el estudio y desarrollo de sistemas automatizados...",
    "modelo matematico": "Un modelo matemático es una representación abstracta de un sistema...",
    "felicidad": "La felicidad es un estado de ánimo positivo caracterizado por sentimientos de alegría, satisfacción y bienestar general.",
    "domicilio": "Lugar en que legalmente se considera establecido alguien para el cumplimiento de sus obligaciones y el ejercicio de sus derechos"
}

# --- Funciones de Inicialización ---
def descargar_recursos_nltk():
    """Descarga o verifica los recursos necesarios de NLTK."""
    recursos_nltk_necesarios = {
        'punkt': 'tokenizers/punkt',
        'averaged_perceptron_tagger': 'taggers/averaged_perceptron_tagger',
        'wordnet': 'corpora/wordnet',
        'omw-1.4': 'corpora/omw-1.4', # Open Multilingual Wordnet para español
        'punkt_tab': 'tokenizers/punkt_tab' # Añadir este recurso que faltaba
    }
    print("Verificando recursos NLTK...")
    for nombre, ruta in recursos_nltk_necesarios.items():
        try:
            nltk.data.find(ruta)
            print(f"  Recurso NLTK '{nombre}' encontrado. ✅")
        except LookupError:
            print(f"  Recurso NLTK '{nombre}' no detectado. Intentando descargar...")
            try:
                nltk.download(nombre, quiet=True)
                print(f"  Recurso NLTK '{nombre}' descargado/verificado. ✅")
            except Exception as e_download:
                print(f"  ERROR: No se pudo descargar '{nombre}'. {e_download} ❌")
        except Exception as e:
            print(f"  ERROR: Problema con recurso NLTK '{nombre}': {e} ❌")
    print("-" * 30)

def cargar_modelo_spacy():
    """Carga el modelo de idioma español de spaCy."""
    global nlp_spacy
    print("Cargando modelo de spaCy 'es_core_news_lg'...")
    try:
        nlp_spacy = spacy.load("es_core_news_lg")
        print("  Modelo spaCy 'es_core_news_lg' cargado. ✅")
    except OSError:
        print("  ADVERTENCIA: Modelo spaCy 'es_core_news_lg' no encontrado. Por favor, descárgalo con:")
        print("  python -m spacy download es_core_news_lg")
        print("  La funcionalidad de PLN avanzada será limitada. ❌")
        nlp_spacy = None
    except Exception as e:
        print(f"  ERROR: Error cargando modelo spaCy: {e} ❌")
        nlp_spacy = None
    print("-" * 30)

def cargar_gramatica_nltk_personalizada():
    """Carga la gramática personalizada para NLTK."""
    global cs_parser_nltk
    grammar_string = r"""
    %start S
    S[SEM=[INTENCION='saludo']] -> 'hola' | 'buenos' 'días' | 'buenas' 'tardes' | 'buenas' 'noches' | 'qué' 'tal' | 'que' 'tal'
    S[SEM=[INTENCION='como_estas']] -> 'cómo' 'estás' | 'como' 'estas' | 'qué' 'tal' 'estás'
    S[SEM=[INTENCION='quien_eres']] -> 'quién' 'eres' | 'quien' 'eres' | 'cómo' 'te' 'llamas' | 'como' 'te' 'llamas' | 'qué' 'eres' | 'que' 'eres'
    S[SEM=[INTENCION='de_donde_eres']] -> 'de' 'dónde' 'eres' | 'de' 'donde' 'eres' | 'cuál' 'es' 'tu' 'origen'
    S[SEM=[INTENCION='para_que_sirves']] -> 'para' 'qué' 'sirves' | 'para' 'que' 'sirves' | \
                                            'qué' 'haces' | 'que' 'haces' | \
                                            'cuál' 'es' 'tu' 'función' | \
                                            'para' 'qué' 'estás' 'programado' | 'para' 'que' 'estás' 'programado' | \
                                            'para' 'qué' 'fuiste' 'diseñado' | 'para' 'que' 'fuiste' 'diseñado'
    S[SEM=[INTENCION='como_funciona']] -> 'cómo' 'funcionas' | 'como' 'funcionas' | \
                                          'explícame' 'tu' 'funcionamiento'
    S[SEM=[INTENCION='despedida']] -> 'adiós' | 'hasta' 'luego' | 'chao' | 'salir'

    S[SEM=[INTENCION='pregunta_cc_inicio']] -> PREGUNTA_START_WORDS
    PREGUNTA_START_WORDS -> 'qué' 'es' | 'que' 'es'
    PREGUNTA_START_WORDS -> 'define'
    PREGUNTA_START_WORDS -> 'explícame'
    PREGUNTA_START_WORDS -> 'dime' 'sobre'
    PREGUNTA_START_WORDS -> 'háblame' 'de'
    PREGUNTA_START_WORDS -> 'información' 'sobre'
    PREGUNTA_START_WORDS -> 'qué' 'sabes' 'de'
    PREGUNTA_START_WORDS -> 'que' 'sabes' 'de'
    PREGUNTA_START_WORDS -> 'cuéntame' 'sobre'
    PREGUNTA_START_WORDS -> 'cuéntame' 'de'
    PREGUNTA_START_WORDS -> 'qué' 'sabes' 'acerca' 'de'
    PREGUNTA_START_WORDS -> 'que' 'sabes' 'acerca' 'de'
    """
    if grammar_string.strip() and "%start" in grammar_string:
        print("Cargando gramática NLTK para intenciones específicas...")
        try:
            cs_grammar_nltk = nltk.grammar.FeatureGrammar.fromstring(grammar_string)
            cs_parser_nltk = nltk.parse.FeatureChartParser(cs_grammar_nltk)
            print("  Gramática NLTK cargada. ✅")
        except ValueError as e:
            print(f"  ERROR: Error cargando gramática NLTK (ValueError). Revisa la sintaxis: {e} ❌")
            cs_parser_nltk = None
        except Exception as e:
            print(f"  ERROR: Error inesperado con gramática NLTK: {e} ❌")
            cs_parser_nltk = None
    else:
        print("  ADVERTENCIA: Gramática NLTK no definida o vacía. La detección de intenciones predefinidas será limitada.")
    print("-" * 30)

# --- Funciones Auxiliares de Procesamiento de Texto ---
def quitar_acentos(texto):
    """Normaliza el texto para remover acentos y caracteres combinantes."""
    if not isinstance(texto, str):
        return texto
    try:
        nfkd_form = unicodedata.normalize('NFKD', texto)
        return "".join([c for c in nfkd_form if not unicodedata.combining(c)])
    except TypeError:
        return texto

def normalizar_texto_para_bc(texto):
    """Normaliza texto para buscar en la base de conocimiento (minúsculas, sin acentos, sin artículos)."""
    if not isinstance(texto, str):
        return None
    texto_lower = texto.lower().strip()
    texto_sin_acentos = quitar_acentos(texto_lower)

    palabras = texto_sin_acentos.split()
    if len(palabras) > 1 and palabras[0] in ["el", "la", "los", "las", "un", "una", "unos", "unas"]:
        return " ".join(palabras[1:])
    elif len(palabras) == 1 and palabras[0] in ["el", "la", "los", "las", "un", "una", "unos", "unas"]:
        return palabras[0]
    return texto_sin_acentos

def map_spacy_pos_to_wordnet_pos(spacy_pos):
    """Mapea las etiquetas POS de spaCy a las de WordNet."""
    if spacy_pos in ('NOUN', 'PROPN'):
        return wordnet.NOUN
    elif spacy_pos == 'VERB':
        return wordnet.VERB
    elif spacy_pos == 'ADJ':
        return wordnet.ADJ
    elif spacy_pos == 'ADV':
        return wordnet.ADV
    return None

def obtener_sinonimos_wn(palabra_o_frase, lang='spa', pos_spacy_tag=None, limit=5):
    """
    Obtiene sinónimos de WordNet para una palabra o frase,
    priorizando la búsqueda de la frase completa y luego palabras individuales.
    """
    sinonimos_encontrados = set()
    palabra_o_frase_normalizada = normalizar_texto_para_bc(palabra_o_frase)
    if not palabra_o_frase_normalizada:
        return []

    print(f"DEBUG WordNet: Buscando synsets para FRSE '{palabra_o_frase_normalizada}' (POS WN: {pos_spacy_tag})...")
    wn_pos = map_spacy_pos_to_wordnet_pos(pos_spacy_tag)
    synsets_a_usar = wordnet.synsets(palabra_o_frase_normalizada.replace(' ', '_'), lang=lang, pos=wn_pos)

    if not synsets_a_usar and wn_pos:
        print(f"DEBUG WordNet: No synsets para '{palabra_o_frase_normalizada}' con POS {wn_pos}. Intentando sin POS.")
        synsets_a_usar = wordnet.synsets(palabra_o_frase_normalizada.replace(' ', '_'), lang=lang)

    if not synsets_a_usar:
        if ' ' in palabra_o_frase_normalizada:
            print(f"DEBUG WordNet: No synsets para frase '{palabra_o_frase_normalizada}'. Intentando por palabras clave.")
            doc_frase = nlp_spacy(palabra_o_frase_normalizada) if nlp_spacy else None
            palabras_clave_para_wn = []
            if doc_frase:
                palabras_clave_para_wn = [(token.lemma_, token.pos_) for token in doc_frase if token.pos_ in ('NOUN', 'PROPN', 'ADJ', 'VERB') and not token.is_stop]
            elif palabra_o_frase_normalizada:
                palabras_clave_para_wn = [(p, None) for p in palabra_o_frase_normalizada.split()]

            for p, pos_tag in palabras_clave_para_wn:
                sins_palabra = obtener_sinonimos_wn(p, lang=lang, pos_spacy_tag=pos_tag, limit=limit)
                for s in sins_palabra:
                    if normalizar_texto_para_bc(s) != palabra_o_frase_normalizada:
                        sinonimos_encontrados.add(s)
                if len(sinonimos_encontrados) >= limit: break

            if not sinonimos_encontrados and len(palabras_clave_para_wn) == 1 and palabras_clave_para_wn[0][0] != palabra_o_frase_normalizada:
                lema_wn = wordnet_lemmatizer.lemmatize(palabra_o_frase_normalizada, pos='n')
                if lema_wn != palabra_o_frase_normalizada:
                    sins_lema = obtener_sinonimos_wn(lema_wn, lang=lang, pos_spacy_tag=None, limit=limit)
                    for s in sins_lema:
                        if normalizar_texto_para_bc(s) != palabra_o_frase_normalizada:
                            sinonimos_encontrados.add(s)

    else:
        print(f"DEBUG WordNet: Synsets encontrados para '{palabra_o_frase_normalizada}'. Extrayendo lemas.")
        for synset in synsets_a_usar:
            for lemma in synset.lemmas(lang=lang):
                nombre_lemma = lemma.name().replace('_', ' ')
                nombre_lemma_normalizado = normalizar_texto_para_bc(nombre_lemma)
                if nombre_lemma_normalizado and \
                   normalizar_texto_para_bc(nombre_lemma) != palabra_o_frase_normalizada and \
                   normalizar_texto_para_bc(nombre_lemma) != normalizar_texto_para_bc(palabra_o_frase):
                    sinonimos_encontrados.add(nombre_lemma_normalizado)
                if len(sinonimos_encontrados) >= limit: break
            if len(sinonimos_encontrados) >= limit: break

    print(f"DEBUG WordNet: Sinónimos finales para '{palabra_o_frase}': {list(sinonimos_encontrados)}")
    return list(sinonimos_encontrados)

def obtener_sinonimos_definiciones_wn(palabra, lang='spa', max_defs=2, max_syns_total=5):
    """Función para el comando explícito 'wordnet define' con WordNet."""
    resultados = {"definiciones": [], "sinonimos": set()}
    palabra_para_busqueda_wn = normalizar_texto_para_bc(palabra)
    if not palabra_para_busqueda_wn: return resultados

    print(f"DEBUG WordNet CMD: Buscando '{palabra_para_busqueda_wn}' (original: '{palabra}') en WordNet ({lang})...")
    try:
        synsets_encontrados = wordnet.synsets(palabra_para_busqueda_wn.replace(' ', '_'), lang=lang)

        if not synsets_encontrados:
            print(f"DEBUG WordNet CMD: No synsets para frase '{palabra_para_busqueda_wn}'. Intentando palabra por palabra.")
            doc_palabra = nlp_spacy(palabra_para_busqueda_wn) if nlp_spacy else None
            if doc_palabra:
                for token in doc_palabra:
                    if token.pos_ in ('NOUN', 'PROPN', 'ADJ', 'VERB') and not token.is_stop:
                        temp_synsets = wordnet.synsets(token.lemma_.replace(' ', '_'), lang=lang, pos=map_spacy_pos_to_wordnet_pos(token.pos_))
                        if not temp_synsets:
                            temp_synsets = wordnet.synsets(token.lemma_.replace(' ', '_'), lang=lang)
                        synsets_encontrados.extend(temp_synsets)
                        if len(synsets_encontrados) > max_defs * 2: break
            else:
                for p in palabra_para_busqueda_wn.split():
                    synsets_encontrados.extend(wordnet.synsets(p.replace(' ', '_'), lang=lang))
                    if len(synsets_encontrados) > max_defs * 2: break

        defs_count = 0
        for synset in synsets_encontrados:
            if defs_count < max_defs and synset.definition():
                resultados["definiciones"].append(f"- {synset.definition()}")
                defs_count += 1

            for lemma in synset.lemmas(lang=lang):
                if len(resultados["sinonimos"]) < max_syns_total:
                    nombre_lemma = lemma.name().replace('_', ' ')
                    nombre_lemma_normalizado = normalizar_texto_para_bc(nombre_lemma)
                    if nombre_lemma_normalizado and \
                       nombre_lemma_normalizado != palabra_para_busqueda_wn and \
                       nombre_lemma_normalizado != normalizar_texto_para_bc(palabra):
                        resultados["sinonimos"].add(nombre_lemma_normalizado)
                else: break
            if defs_count >= max_defs and len(resultados["sinonimos"]) >= max_syns_total:
                break

        if not resultados["definiciones"]:
            print(f"DEBUG WordNet CMD: No se encontraron definiciones para '{palabra_para_busqueda_wn}'.")
            resultados["definiciones"] = ["No encontré una definición clara para este término en WordNet en español."]
        if not resultados["sinonimos"]:
            print(f"DEBUG WordNet CMD: No se encontraron sinónimos para '{palabra_para_busqueda_wn}'.")

    except Exception as e:
        print(f"DEBUG WordNet CMD: Error obteniendo info para '{palabra_para_busqueda_wn}': {e}")
        resultados["definiciones"] = ["Hubo un error al consultar WordNet."]

    resultados["sinonimos"] = list(resultados["sinonimos"])
    return resultados

def extraer_tema_cc(texto_original_usuario, doc_completo_usuario_spacy):
    """
    Extrae el tema principal de una pregunta de CC usando spaCy.
    Prioriza noun chunks y luego secuencias de sustantivos/adjetivos.
    """
    texto_sin_intro = texto_original_usuario
    frases_interrogativas_intro = sorted([
        "qué es lo que se conoce como", "qué es lo que se entiende por", "explícame que es", "explícame qué es",
        "información sobre", "háblame de", "cuéntame sobre", "cuéntame de", "qué sabes de", "que sabes de",
        "qué sabes acerca de", "que sabes acerca de", "definición de",
        "dime sobre", "qué es", "que es", "define", "explícame"
    ], key=len, reverse=True)

    for kw_intro in frases_interrogativas_intro:
        if texto_sin_intro.lower().startswith(kw_intro):
            intro_len = len(kw_intro)
            texto_sin_intro = texto_sin_intro[intro_len:].strip()
            print(f"DEBUG extraer_tema_cc: Texto después de quitar intro '{kw_intro}': '{texto_sin_intro}'")
            break

    if not texto_sin_intro:
        print(f"DEBUG extraer_tema_cc: Texto sin intro vacío. Pregunta original: '{texto_original_usuario}'")
        return None

    if not nlp_spacy:
        print("DEBUG extraer_tema_cc: nlp_spacy no está cargado, usando limpieza simple y normalización.")
        return normalizar_texto_para_bc(texto_sin_intro)

    doc_tema_potencial = nlp_spacy(texto_sin_intro)

    # 1. Priorizar Noun Chunks completos
    noun_chunks_list = [chunk.text for chunk in doc_tema_potencial.noun_chunks if chunk.text.strip()]
    if noun_chunks_list:
        tema_bruto = max(noun_chunks_list, key=len) if len(noun_chunks_list) > 1 else noun_chunks_list[0]
        print(f"DEBUG extraer_tema_cc: Tema extraído de noun_chunk: '{tema_bruto}'")
        return normalizar_texto_para_bc(tema_bruto)

    # 2. Si no hay noun chunks significativos, buscar secuencias de sustantivos/adjetivos
    tokens_relevantes = []
    for token in doc_tema_potencial:
        if token.pos_ in ("PROPN", "NOUN", "ADJ", "X") and not token.is_stop and not token.is_punct:
            tokens_relevantes.append(token.text)
        elif tokens_relevantes:
            break

    if tokens_relevantes:
        tema_bruto = " ".join(tokens_relevantes)
        print(f"DEBUG extraer_tema_cc: Tema de secuencia de tokens relevantes: '{tema_bruto}'")
        return normalizar_texto_para_bc(tema_bruto)

    # 3. Fallback: tomar el texto completo sin la introducción como tema
    print(f"DEBUG extraer_tema_cc: Fallback a texto sin introducción: '{texto_sin_intro}'")
    return normalizar_texto_para_bc(texto_sin_intro)

# --- Procesamiento de Entrada Principal ---
def procesar_entrada_usuario(texto_usuario):
    """Procesa la entrada del usuario para identificar la intención y entidades."""
    global nlp_spacy, cs_parser_nltk
    if not texto_usuario:
        return {"intencion": "vacio", "entidades": {}, "texto_original": "", "procesador": "ninguno", "doc_spacy": None}

    texto_usuario_lower = texto_usuario.lower().strip()
    intencion = "desconocida"
    entidades = {}
    doc_spacy_obj = None
    procesador = "ninguno"

    print(f"\nDEBUG procesar_entrada: Texto='{texto_usuario_lower}'")

    # Prioridad 1: Comando explícito de WordNet
    match_wordnet_cmd = re.match(r"^(?:wordnet define|defineme con wordnet|significado wordnet de|wn define)\s+(.+)", texto_usuario_lower)
    if match_wordnet_cmd:
        termino_wn = match_wordnet_cmd.group(1).strip()
        print(f"DEBUG: Intención 'definir_termino_wordnet_usuario' detectada para: '{termino_wn}'")
        if nlp_spacy: doc_spacy_obj = nlp_spacy(termino_wn)
        return {"intencion": "definir_termino_wordnet_usuario", "entidades": {"termino_wordnet": termino_wn},
                "texto_original": texto_usuario, "procesador": "regex_wordnet", "doc_spacy": doc_spacy_obj}

    # Prioridad 2: Gramática NLTK para intenciones fijas (más eficientes para patrones exactos)
    if cs_parser_nltk:
        # Ensure the correct language is used for tokenization if needed,
        # although the default 'english' punkt is often sufficient for basic word tokenization
        # and the grammar is defined using specific tokens.
        tokens = nltk.word_tokenize(texto_usuario_lower)
        try:
            arboles = list(cs_parser_nltk.parse(tokens))
            if arboles:
                semantica = arboles[0].label().get('SEM', {})
                intencion_nltk = semantica.get('INTENCION')
                if intencion_nltk:
                    entidades_nltk = {k:v for k,v in semantica.items() if k.upper() != 'INTENCION'}
                    entidades.update(entidades_nltk)
                    procesador = "nltk"
                    print(f"DEBUG NLTK: Intención='{intencion_nltk}', Entidades NLTK={entidades_nltk}")

                    if intencion_nltk == 'pregunta_cc_inicio':
                        if nlp_spacy:
                            doc_spacy_obj = nlp_spacy(texto_usuario_lower)
                            tema_extraido = extraer_tema_cc(texto_usuario, doc_spacy_obj)
                            if tema_extraido:
                                entidades['tema_cc'] = tema_extraido
                                intencion = 'preguntar_sobre_cc'
                                print(f"DEBUG spaCy (post-NLTK): Tema extraído='{tema_extraido}', Nueva intención='{intencion}'")
                            else:
                                intencion = 'pregunta_cc_generica_sin_tema'
                        else:
                            intencion = "pregunta_cc_generica_sin_tema"
                    else:
                        intencion = intencion_nltk
                    return {"intencion": intencion, "entidades": entidades, "texto_original": texto_usuario, "procesador": procesador, "doc_spacy": doc_spacy_obj}
        except ValueError as e_nltk_grammar:
            print(f"DEBUG NLTK: Falló parseo de gramática para '{texto_usuario_lower}'. Error: {e_nltk_grammar}. Intentando con spaCy/keywords.")
            pass
        except Exception as e_nltk:
            print(f"DEBUG NLTK: Falló parseo inesperado para '{texto_usuario_lower}'. Error: {e_nltk}. Intentando con spaCy/keywords.")
            pass

    # Prioridad 3: spaCy y detección de intenciones basada en palabras clave/heurísticas
    if nlp_spacy:
        if doc_spacy_obj is None:
            doc_spacy_obj = nlp_spacy(texto_usuario_lower)
        procesador = "spacy"

        if intencion == "desconocida" or intencion == "pregunta_cc_inicio":
            tema_extraido = extraer_tema_cc(texto_usuario, doc_spacy_obj)
            if tema_extraido:
                entidades['tema_cc'] = tema_extraido
                intencion = 'preguntar_sobre_cc'
                print(f"DEBUG spaCy: Intención 'preguntar_sobre_cc' por tema extraído: '{tema_extraido}'")
            else:
                intencion = 'pregunta_cc_generica_sin_tema'
                print(f"DEBUG spaCy: Intención 'pregunta_cc_generica_sin_tema' (sin tema claro).")

        if intencion == "desconocida":
            if any(kw == texto_usuario_lower or texto_usuario_lower.startswith(kw + " ") for kw in ["hola", "buenos días", "buenas tardes", "buenas noches", "qué tal", "que tal"]): intencion = "saludo"
            elif any(kw == texto_usuario_lower for kw in ["adiós", "hasta luego", "chao", "salir"]): intencion = "despedida"
            elif any(kw in texto_usuario_lower for kw in ["cómo estás", "como estas"]): intencion = "como_estas"
            elif any(kw in texto_usuario_lower for kw in ["quién eres", "quien eres", "cómo te llamas", "como te llamas", "qué eres", "que eres"]): intencion = "quien_eres"
            elif any(kw in texto_usuario_lower for kw in ["de dónde eres", "de donde eres", "cuál es tu origen"]): intencion = "de_donde_eres"
            elif any(kw in texto_usuario_lower for kw in ["para qué sirves", "para que sirves", "qué haces", "que haces", "cuál es tu función", "propósito", "para qué estás programado", "para que fuiste diseñado"]): intencion = "para_que_sirves"
            elif any(kw in texto_usuario_lower for kw in ["cómo funcionas", "como funcionas", "explícame tu funcionamiento"]): intencion = "como_funciona"

            if intencion == "desconocida" and len(doc_spacy_obj) <= 3 and not any(tok.is_stop or tok.is_punct for tok in doc_spacy_obj):
                posible_tema = normalizar_texto_para_bc(texto_usuario)
                if posible_tema and (posible_tema in BASE_CONOCIMIENTO_CC or \
                   any(len(posible_tema) > 1 and posible_tema in key_bc for key_bc in BASE_CONOCIMIENTO_CC.keys())):
                    entidades['tema_cc'] = posible_tema
                    intencion = 'preguntar_sobre_cc'
                    print(f"DEBUG spaCy: Intención 'preguntar_sobre_cc' por término corto: '{posible_tema}'")

        print(f"DEBUG spaCy: Intención final='{intencion}', Entidades={entidades}")
        return {"intencion": intencion, "entidades": entidades, "texto_original": texto_usuario, "procesador": procesador, "doc_spacy": doc_spacy_obj}

    print(f"DEBUG: Fallback final, Intención='{intencion}'. No se usó PLN avanzado.")
    return {"intencion": intencion, "entidades": entidades, "texto_original": texto_usuario,
            "procesador": "ninguno", "doc_spacy": None}

# --- Generación de Respuestas ---
historial_conversacion = {"turnos_sin_respuesta_especifica": 0}

def generar_respuesta_chatbot(datos_procesados):
    """Genera la respuesta del chatbot basada en la intención y entidades detectadas."""
    global historial_conversacion, nlp_spacy
    intencion = datos_procesados.get("intencion", "desconocida")
    entidades = datos_procesados.get("entidades", {})
    texto_original_usuario_completo = datos_procesados.get("texto_original", "")
    respuesta = ""

    if intencion == "definir_termino_wordnet_usuario":
        termino_a_definir = entidades.get("termino_wordnet")
        if termino_a_definir:
            info_wn = obtener_sinonimos_definiciones_wn(termino_a_definir, lang='spa', max_defs=2, max_syns_total=5)
            defs_wn = info_wn.get("definiciones", [])
            syns_wn = info_wn.get("sinonimos", [])

            respuesta = f"Información de WordNet en español para '{termino_a_definir}':\n"
            if defs_wn and defs_wn[0] != "No encontré una definición clara para este término en WordNet en español.":
                respuesta += "Definiciones:\n" + "\n".join(defs_wn)
            else:
                respuesta += (defs_wn[0] if defs_wn else "No se encontraron definiciones.")

            if syns_wn:
                respuesta += f"\nAlgunos sinónimos: {', '.join(syns_wn)}"
            else:
                respuesta += "\nNo se encontraron sinónimos."
        else:
            respuesta = "Por favor, especifica qué término quieres que defina con WordNet (ej: wordnet define algoritmo)."
        return respuesta

    if intencion == "saludo":
        respuesta = random.choice(["¡Hola! Soy CCom-Bot. ¿Qué tema de CC te interesa?",
                                     "¡Qué tal! Listo para charlar sobre IA, desarrollo y más. ¿Tu consulta?"])
    elif intencion == "como_estas":
        respuesta = random.choice(["¡Funcionando a la perfección! ¿Qué concepto exploramos?",
                                     "Estoy muy bien. ¿Dudas sobre software, IA, o similar?"])
    elif intencion == "quien_eres":
        respuesta = "Soy CCom-Bot, un asistente virtual especializado en Ciencias de la Computación."
    elif intencion == "de_donde_eres":
        respuesta = "Mi 'origen' es el mundo digital, fui diseñado para responder preguntas sobre Ciencias de la Computación."
    elif intencion == "para_que_sirves":
        respuesta = "Estoy aquí para ayudarte a entender conceptos de Ciencias de la Computación. ¿En qué te puedo ayudar?"
    elif intencion == "como_funciona":
        respuesta = "Analizo tu pregunta usando Procesamiento de Lenguaje Natural (PLN) para identificar tu intención y el tema. Luego busco en mi base de conocimiento."
    elif intencion == "despedida":
        respuesta = random.choice(["¡Hasta luego! Espero haberte ayudado.", "Adiós. ¡Sigue explorando el mundo de la computación!"])
        return respuesta # Salir del bucle después de la despedida

    elif intencion == "preguntar_sobre_cc":
        tema_cc_normalizado = entidades.get('tema_cc')
        if not tema_cc_normalizado: # Esto no debería pasar si la intención es 'preguntar_sobre_cc'
            respuesta = "Parece que preguntaste sobre un tema de computación, pero no pude identificar cuál. ¿Podrías ser más específico?"
            historial_conversacion["turnos_sin_respuesta_especifica"] += 1
            return respuesta

        print(f"DEBUG generar_respuesta: Intentando buscar '{tema_cc_normalizado}' en BASE_CONOCIMIENTO_CC.")
        info = BASE_CONOCIMIENTO_CC.get(tema_cc_normalizado)

        # 1. Coincidencia exacta
        if info:
            respuesta = info
            print(f"DEBUG generar_respuesta: Coincidencia EXACTA para '{tema_cc_normalizado}'.")
            historial_conversacion["turnos_sin_respuesta_especifica"] = 0
        else:
            # 2. Búsqueda por sinónimos de WordNet
            print(f"DEBUG generar_respuesta: No hay coincidencia exacta para '{tema_cc_normalizado}'. Buscando sinónimos.")
            if nlp_spacy:
                # Usamos el texto original del tema para WordNet, que luego normaliza internamente
                tema_para_wn = datos_procesados['texto_original'].replace(datos_procesados['texto_original'].split()[0], '', 1).strip() # Eliminar solo la primera palabra (intro)
                # Opcional: pasar el doc de spacy si el tema es complejo y queremos POS exactos
                # Para simplificar y usar la detección de frases/palabras en obtener_sinonimos_wn

                # Se envía el tema extraído por extraer_tema_cc a obtener_sinonimos_wn para que lo procese
                # La función obtener_sinonimos_wn ya maneja la normalización interna y el desglose de frases
                sinonimos_encontrados = obtener_sinonimos_wn(tema_cc_normalizado, lang='spa', limit=5)

                for syn_norm in sinonimos_encontrados:
                    if syn_norm in BASE_CONOCIMIENTO_CC:
                        info = BASE_CONOCIMIENTO_CC[syn_norm]
                        # Asegurarse de que no estamos diciendo "inteligencia artificial es inteligencia artificial"
                        if normalizar_texto_para_bc(texto_original_usuario_completo) != syn_norm:
                            respuesta = f"Aunque no tengo una entrada directa para '{texto_original_usuario_completo}', la información sobre '{syn_norm}' (un término relacionado) es:\n{info}"
                        else: # Si el sinónimo es lo mismo que el tema original (ej. 'IA' para 'IA')
                            respuesta = info
                        print(f"DEBUG generar_respuesta: Coincidencia por SINÓNIMO: '{syn_norm}'.")
                        break

            if not info: # 3. Si aún no hay info, intentar coincidencia parcial
                print(f"DEBUG generar_respuesta: Sin coincidencias por sinónimos. Intentando búsqueda parcial para '{tema_cc_normalizado}'...")
                best_partial_match_key = None
                max_overlap_score = 0 # Usaremos un score basado en palabras en común y longitud

                tema_tokens = set(tema_cc_normalizado.split()) # Convertir a set para comparar eficientemente

                for key_bc_norm, value_bc in BASE_CONOCIMIENTO_CC.items():
                    key_tokens = set(key_bc_norm.split())

                    # Calcular solapamiento (número de palabras en común, excluyendo palabras muy cortas o stopwords implícitas)
                    overlap_words = [w for w in tema_tokens if w in key_tokens and len(w) > 2 and w not in ["de", "la", "el", "los", "las", "un", "una", "unos", "unas"]]
                    current_overlap = len(overlap_words)

                    # Score simple: (palabras en común) * (longitud del tema de BC) / (longitud del tema del usuario)
                    # Esto favorece coincidencias con términos más largos de la BC si el usuario pregunta algo largo
                    # Y se ajusta para que un solo match de palabra clave sea menos fuerte que una frase.
                    score = current_overlap * (len(key_tokens) / (len(tema_tokens) + 0.1)) # +0.1 para evitar división por cero

                    if score > max_overlap_score:
                        max_overlap_score = score
                        best_partial_match_key = key_bc_norm

                # Umbral de coincidencia parcial: al menos una palabra clave significativa en común, y un score razonable
                # Ajusta estos umbrales según lo permisivo que quieras ser
                if best_partial_match_key and max_overlap_score >= 0.5: # Ej: "red" (score=1) "redes" (score=1), "inteligencia" (score=1.1)
                    info = BASE_CONOCIMIENTO_CC[best_partial_match_key]
                    respuesta = f"No tengo una entrada directa para '{texto_original_usuario_completo}', pero encontré información sobre '{best_partial_match_key}' que podría ser relevante:\n{info}"
                    print(f"DEBUG generar_respuesta: Coincidencia PARCIAL: tema_usuario='{tema_cc_normalizado}' con clave_BC='{best_partial_match_key}', Score: {max_overlap_score:.2f}")

            if info:
                # La respuesta ya se construyó en los pasos anteriores (sinónimo o parcial)
                historial_conversacion["turnos_sin_respuesta_especifica"] = 0
            else: # Si después de todo no se encontró nada
                respuesta = f"Lo siento, no encontré información específica sobre '{texto_original_usuario_completo}' en mi base de conocimiento. ¿Podrías reformular tu pregunta o intentar con un término diferente?"
                historial_conversacion["turnos_sin_respuesta_especifica"] += 1

    elif intencion == "vacio":
        respuesta = random.choice(["¿Dijiste algo?", "No te escuché...", "¿Hola?"])
    elif intencion == "pregunta_cc_generica_sin_tema":
        respuesta = "Entendí que tienes una pregunta sobre Ciencias de la Computación, pero no capté el tema específico. ¿Podrías reformularlo, por ejemplo, 'qué es inteligencia artificial' o 'define algoritmo'?"
        historial_conversacion["turnos_sin_respuesta_especifica"] += 1
    else: # Intención desconocida o no manejada
        historial_conversacion["turnos_sin_respuesta_especifica"] += 1
        if historial_conversacion["turnos_sin_respuesta_especifica"] == 1:
            respuesta = random.choice(["No estoy seguro de cómo responder. Soy un bot sobre Ciencias de la Computación. Prueba 'qué es IA'.",
                                         "Mi especialidad son las Ciencias de la Computación. ¿Preguntas sobre esos temas?"])
        elif historial_conversacion["turnos_sin_respuesta_especifica"] == 2:
            respuesta = "Sigo sin entender. Intenta preguntarme algo sobre un tema específico de CC, como 'explícame machine learning'."
        else: # Más de 2 intentos sin respuesta específica
            respuesta = "Parece que no nos estamos entendiendo. Recuerda que solo puedo hablar sobre temas de Ciencias de la Computación. Si quieres terminar, escribe 'salir'."
            historial_conversacion["turnos_sin_respuesta_especifica"] = 0 # Resetear contador después de un mensaje de ayuda.

    # Fallback final si por alguna razón la respuesta está vacía
    if not respuesta and intencion != "despedida":
        respuesta = "Hubo un problema al generar mi respuesta. ¿Podrías intentar tu pregunta de nuevo?"

    return respuesta

# --- Bucle Principal ---
def iniciar_chatbot():
    """Inicia el bucle principal del chatbot."""
    global historial_conversacion
    print("=" * 40)
    print("🤖 CCom-Bot: Asistente de Ciencias de la Computación (v8.0) 🤖")
    print("=" * 40)
    print("¡Hola! Pregúntame sobre IA, Machine Learning, Desarrollo de Software, etc.")
    print("Puedes probar 'wordnet define [palabra]' para ver definiciones de WordNet.")
    print("Escribe 'salir' para terminar.")
    print("-" * 30)

    descargar_recursos_nltk()
    cargar_modelo_spacy()
    cargar_gramatica_nltk_personalizada()

    if nlp_spacy is None: print("AVISO: spaCy no está completamente operativo. La comprensión del lenguaje será más básica.")
    if cs_parser_nltk is None: print("AVISO: La gramática NLTK no está cargada. Algunas intenciones fijas podrían no ser detectadas.")

    historial_conversacion["turnos_sin_respuesta_especifica"] = 0

    while True:
        try:
            entrada_usuario = input("\n👤 Tú: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n🤖 CCom-Bot: ¡Adiós! Que tengas un buen día.")
            break

        if not entrada_usuario:
            continue

        datos_procesados = procesar_entrada_usuario(entrada_usuario)

        if datos_procesados.get("intencion") == "despedida":
            respuesta = generar_respuesta_chatbot(datos_procesados)
            print(f"🤖 CCom-Bot: {respuesta}")
            break

        respuesta = generar_respuesta_chatbot(datos_procesados)
        print(f"🤖 CCom-Bot: {respuesta}")

# --- Punto de Entrada ---
if __name__ == "__main__":
    iniciar_chatbot()
