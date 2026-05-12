# Chatbot conversacional con PLN (plantilla académica)

## Bienvenida

Este repositorio es un **agente conversacional educativo** para la materia **Procesamiento del lenguaje natural** (maestría). El **objetivo** es mostrar, con código legible, cómo se encadenan **recursos clásicos de PLN** (tokenización, gramáticas, etiquetado, léxico, recuperación en una base declarativa) sin esconderlo detrás de un único modelo neuronal generativo.

El usuario puede hablar en **consola** (`python -m pln_chatbot`) o en **Telegram** (`python -m pln_chatbot.telegram_bot`). El motor es el mismo; en consola se pueden ver **trazas `DEBUG …`** del recorrido; en Telegram la conversación va más limpia.

**Documentación operativa** (venv, `pip`, spaCy, NLTK, índice RAG, variables, Git, Telegram): notas técnicas en español en **[`TECHNICAL_NOTES.txt`](TECHNICAL_NOTES.txt)**.

---

## 1. Librerías necesarias

### 1.1 Lista oficial

Todas las dependencias versionadas están en **`requirements.txt`**.

Con un **entorno virtual** creado y **activado**, en la raíz del proyecto (donde está `requirements.txt`):

```text
pip install -r requirements.txt
```

**Paso a paso** (crear venv, activar en Windows, errores típicos, RAG, clonar repo): **`TECHNICAL_NOTES.txt`**, secciones 2–7 y 9.

### 1.2 Modelo spaCy (obligatorio para morfosintaxis y extracción de tema)

No está dentro de `requirements.txt`; instálelo aparte:

```text
python -m spacy download es_core_news_lg
```

---

## 2. Cómo funciona el chatbot (visión general)

En cada turno el sistema hace, en esencia:

1. **Entrada** — texto del usuario (consola o Telegram).
2. **Intención** — gramática de **rasgos** en NLTK (`intents.py`) para patrones cortos (saludo, «qué es…», etc.); si no cubre la frase, sigue el flujo con **spaCy**.
3. **Sintaxis opcional** — la frase se proyecta a **preterminales** y se valida con una **CFG** + `ChartParser` (`syntax_cfg.py`); el resultado informa trazas y notas técnicas en consola, pero el bot puede seguir por heurísticas.
4. **Tema** — si la intención es preguntar por un concepto, **spaCy** ayuda a extraer el tema (`extraction.py`); se normalizan acrónimos (**IA**, **ML**, **DL**, **AI**, etc.) en `nlp_utils.py`.
5. **Respuesta** — orden típico: **JSON** de dominio (`knowledge.py`) → **sinónimos WordNet** → coincidencia parcial por palabras → **RAG local** (TF-IDF sobre fragmentos ingeridos con `rag_ingest.py`) si está activo y hay índice.

No sustituye un curso completo de PLN; sirve como **laboratorio** alineado al temario (morfología, POS, CFG, WordNet, agentes).

---

## 3. Descripción de scripts y módulos

### Raíz del proyecto

| Archivo | Qué hace |
|--------|----------|
| **`requirements.txt`** | Lista fija de paquetes pip; instalar con `pip install -r requirements.txt`. |
| **`TECHNICAL_NOTES.txt`** | Notas técnicas en español: instalación, ejecución, RAG, variables, Git, Telegram, apéndice de archivos. |
| **`chatbot.py`** | Atajo de una línea: ejecuta la misma `main()` que `python -m pln_chatbot`. |
| **`data/knowledge.default.json`** | Base de conocimiento ejemplo (computación / IA). |
| **`data/knowledge.ventas.example.json`** | Ejemplo de otro dominio para copiar y adaptar. |
| **`data/rag/`** | Aquí debe generarse `rag_tech_index.joblib` (no se sube a Git; ver **`TECHNICAL_NOTES.txt`** §7). |

### Paquete `pln_chatbot/`

| Módulo | Qué hace |
|--------|----------|
| **`__main__.py`** | Punto de entrada de `python -m pln_chatbot` → llama a `cli.main()`. |
| **`cli.py`** | Bucle de consola: lee líneas y delega en `interaction.handle_turn`. |
| **`telegram_bot.py`** | Bot Telegram (long polling), `set_my_commands`, comandos `/start`, `/ayuda`, `/temas`, `/morfologia`, `/syntax`, `/wordnet`, `/salir`. |
| **`interaction.py`** | Un solo lugar para un turno: ayuda (texto distinto consola/Telegram), comandos didácticos, diálogo; en Telegram **no** aplica `/trace` ni `/debug`. |
| **`dialogue.py`** | `procesar_entrada_usuario` + `generar_respuesta_chatbot`: intención, entidades, respuestas (JSON, WordNet, RAG, saludos, meta «lista de temas», etc.). |
| **`intents.py`** | `FeatureGrammar` + `FeatureChartParser` NLTK para clasificar intenciones. |
| **`syntax_cfg.py`** | Secuencia de preterminales desde spaCy; validación **CFG** + `ChartParser`. |
| **`extraction.py`** | Extrae el **tema** de preguntas definicionales (introducciones fijas + *noun chunks*). |
| **`morphology.py`** | Tabla o bloques morfológicos para `/morfologia`. |
| **`wordnet_tools.py`** | Definiciones y sinónimos vía **WordNet** (`nltk.corpus.wordnet`, español `lang='spa'`). |
| **`knowledge.py`** | Carga y búsqueda normalizada del JSON de dominio. |
| **`resources.py`** | Prepara NLTK, carga spaCy, validador CFG, carga opcional del índice RAG al arrancar. |
| **`config.py`** | Rutas por defecto (`KNOWLEDGE_PATH`, `RAG_INDEX_PATH`), `USE_RAG`, modelo spaCy, log. |
| **`nlp_utils.py`** | Normalización de claves y mapa de **acrónimos** (ML, DL, IA, AI, …) a claves canónicas del JSON. |
| **`rag.py`** | Construcción/búsqueda del índice TF-IDF, formato de respuesta RAG (consola vs Telegram). |
| **`rag_ingest.py`** | Descarga corpus públicos (Hugging Face), filtra temática tech, escribe `rag_tech_index.joblib`. |
| **`debug_trace.py`** | Impresión de trazas `DEBUG …` en consola (`PLN_CHATBOT_TRACE`, `/trace`). |

---

## 4. Estructura del proyecto

```text
Chatbot/
├── chatbot.py
├── requirements.txt
├── README.md
├── TECHNICAL_NOTES.txt
├── data/
│   ├── knowledge.default.json
│   ├── knowledge.ventas.example.json
│   └── rag/
│       └── .gitkeep
└── pln_chatbot/
    ├── __init__.py
    ├── __main__.py
    ├── cli.py
    ├── interaction.py
    ├── dialogue.py
    ├── intents.py
    ├── syntax_cfg.py
    ├── extraction.py
    ├── morphology.py
    ├── wordnet_tools.py
    ├── knowledge.py
    ├── resources.py
    ├── config.py
    ├── nlp_utils.py
    ├── rag.py
    ├── rag_ingest.py
    ├── debug_trace.py
    └── telegram_bot.py
```

---

## 5. Flujo típico (orden recomendado)

1. Crear venv, activar, `pip install -r requirements.txt` (detalle: **`TECHNICAL_NOTES.txt`** §3).
2. `python -m spacy download es_core_news_lg`.
3. Si quiere **RAG**: `python -m pln_chatbot.rag_ingest` (Internet; genera `data/rag/rag_tech_index.joblib`). Si no, puede poner `PLN_CHATBOT_USE_RAG=0` (**`TECHNICAL_NOTES.txt`** §8).
4. Probar consola: `python -m pln_chatbot`.
5. Opcional — Telegram: token de @BotFather y `python -m pln_chatbot.telegram_bot` (**`TECHNICAL_NOTES.txt`** §4 y §8).

---

## 6. Comandos (consola vs Telegram)

| Comando | Consola | Telegram |
|--------|---------|----------|
| `/ayuda` | Lista completa (incluye `/trace`, `/debug`). | Lista corta; menú `/` sincronizado con la API. |
| `/temas` | Puede escribir «lista de temas» u otras frases meta. | `/temas` o texto equivalente. |
| `/morfologia <frase>` | Tabla monoespaciada. | Mismo análisis, formato en bloques. |
| `/syntax <frase>` | Árbol CFG completo. | Igual; mensaje truncado si excede el límite del chat. |
| `/wordnet <término>` | Sí. | Sí. |
| `/salir` | Termina la sesión de consola. | Solo mensaje de despedida. |
| `/trace`, `/debug` | Sí (consola del proceso). | No aplican; se indica que son solo de consola. |

Compatibilidad: `wordnet define <término>` y `salir` sin barra.

---

## 7. Relación con el temario (referencia)

| Unidad (tema típico del programa) | Dónde se refleja |
|----------------------------------|------------------|
| Morfología / POS | `nlp_utils.py`, `morphology.py`, spaCy |
| Gramáticas (CFG, rasgos) | `syntax_cfg.py`, `intents.py` |
| Semántica léxica / WordNet | `wordnet_tools.py` |
| Recursos y librerías | NLTK, spaCy, `requirements.txt` |
| Agentes conversacionales | `dialogue.py`, `interaction.py`, `telegram_bot.py` |

---

## 8. Personalización del dominio

1. Copie `data/knowledge.default.json` a un archivo nuevo.
2. Edite `domain_label`, textos del asistente, `welcome_hint` y el diccionario `entries`.
3. Ejecute apuntando al JSON: variable `PLN_CHATBOT_KNOWLEDGE` (**`TECHNICAL_NOTES.txt`** §8).

---

## 9. Inspiración de estructura documental

La separación **README = qué es el proyecto y qué hace cada pieza** / **notas técnicas (`TECHNICAL_NOTES.txt`) = cómo instalar y correr** sigue la misma idea que el repositorio de referencia del autor sobre CNN y emociones:  
[ReconocimientoEmociones-CNN](https://github.com/Heeber24/ReconocimientoEmociones-CNN).

---

## 10. Nota sobre chatbots “de producción”

En industria suelen combinarse NLU neuronal, gestión de diálogo, RAG convectores y APIs. Esta plantilla prioriza **transparencia** del pipeline clásico para enseñanza.
