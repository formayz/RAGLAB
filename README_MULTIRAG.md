# RAGLAB - Arquitectura Multi-RAG

## 1. Objetivo

Implementar una arquitectura Multi-RAG que permita seleccionar
explicitamente una base de conocimiento especializada, manteniendo
el aislamiento documental y la trazabilidad de las respuestas.

La implementacion amplía el agente especializado descrito
en README_PPA.md, sin sustituir sus controles cientificos.

## 2. Bases de conocimiento

| Identificador | Especializacion | Documento |
|---|---|---|
| ppa | PPA Epidemiologia | PPA_COMPLEJO.pdf |
| ppa_sanidad | PPA Sanidad Animal | PPATEXTO.pdf |

Cada base dispone de su propia configuracion, corpus vectorial,
recuperador y estrategia documental.

La seleccion de una base no autoriza la consulta de la otra.

## 3. Arquitectura implementada

Flujo de procesamiento:

1. Recepcion de la pregunta.
2. Seleccion explicita de la base de conocimiento.
3. Validacion del identificador y disponibilidad.
4. Enrutamiento hacia el agente seleccionado.
5. Codificacion vectorial de la consulta.
6. Recuperacion exclusiva del corpus seleccionado.
7. Construccion del contexto documental.
8. Generacion mediante el wrapper especializado.
9. Validacion de citas y evidencia.
10. Presentacion de la respuesta y sus metadatos.

Componentes principales:

| Archivo | Responsabilidad |
|---|---|
| api/app.py | Integracion de rutas |
| api/multirag_routes.py | Exposicion de servicios Multi-RAG |
| api/rag_manager.py | Registro y seleccion de agentes |
| api/rag_retriever_ppa.py | Recuperacion vectorial y cache E5 |
| api/rag_sanidad.py | Agente especializado en sanidad |
| api/rag_wrapper.py | Procesamiento y validacion de respuestas |
| config_ppa.json | Configuracion epidemiologica |
| config_ppa_sanidad.json | Configuracion sanitaria |

## 4. Aislamiento documental

El administrador Multi-RAG utiliza un registro de bases
de conocimiento con identificadores independientes.

Cada solicitud se dirige exclusivamente al agente seleccionado.

Controles implementados:

- Rechazo de identificadores desconocidos.
- Rechazo de bases deshabilitadas.
- Ausencia de fallback hacia otras bases.
- Independencia de los recuperadores.
- Independencia de los vectores y metadatos.
- Conservacion de la procedencia documental.
- Rechazo de filtros documentales no implementados.

El historial recibido se excluye actualmente del procesamiento
Multi-RAG para evitar contaminacion entre bases.

Esta medida es preventiva y no constituye una implementacion
definitiva de historiales independientes por RAG.

## 5. Almacenamiento vectorial

| Base | Directorio |
|---|---|
| ppa | deeplake_db/ppa_docling_e5 |
| ppa_sanidad | deeplake_db/ppa_sanidad_e5_contextual |

Ambas bases utilizan DeepLake en modo de solo lectura.

Los recuperadores mantienen sus propios textos, vectores
y metadatos documentales.

La base sanitaria incorpora controles adicionales sobre:

- Identificador de la base de conocimiento.
- Documento de procedencia.
- Estrategia de construccion de embeddings.

La expansion contextual de tablas y la recuperacion
inferencial se encuentran deshabilitadas para la base sanitaria.

## 6. Optimizacion del modelo de embeddings

Configuracion compatible entre ambas bases:

- Modelo: intfloat/multilingual-e5-base.
- Dimension: 768.
- Dispositivo: CPU.
- Archivos del modelo disponibles localmente.
- Prefijo de consulta: query:
- Prefijo documental: passage:
- Normalizacion de embeddings habilitada.

Se implemento una cache compartida de modelos de embeddings.

La clave de la cache contiene:

- Nombre del modelo.
- Dispositivo de procesamiento.
- Restriccion de archivos locales.
- Dimension vectorial.

Las configuraciones compatibles reutilizan la misma instancia
del modelo y el mismo bloqueo de codificacion.

La inicializacion se protege mediante un bloqueo global.

Las dimensiones incompatibles se rechazan antes de incorporar
el modelo a la cache.

Compartir el modelo de embeddings no implica compartir los
corpus, vectores documentales ni resultados de recuperacion.

La optimizacion busca reducir la duplicacion de modelos
en memoria. El ahorro efectivo de RAM permanece pendiente
de medicion experimental.

## 7. Generacion y salvaguardas

Se reutiliza el wrapper especializado del agente PPA,
inyectando la configuracion y el recuperador correspondientes
a la base seleccionada.

La configuracion sanitaria restringe la generacion a modelos
gratuitos.

Prompt sanitario:

prompts/prompt_operativo_ppa_sanidad.md

Se mantienen los controles de citas, evidencia, abstencion
y revision humana disponibles en el wrapper.

La validacion estructural y numerica no constituye
certificacion cientifica ni verificacion semantica avanzada.

## 8. Compatibilidad con la API existente

La implementacion Multi-RAG incorpora rutas adicionales
sin eliminar los servicios originales de chat y RAG.

Las pruebas automatizadas comprueban:

- Disponibilidad del catalogo de bases.
- Seleccion exclusiva del agente.
- Cambio entre bases.
- Rechazo de solicitudes invalidas.
- Manejo de errores y abstencion sin fallback.
- Conservacion de metadatos de validacion.
- Compatibilidad con los servicios originales.
- Configuracion CORS para localhost:8000.

La integracion definitiva con CHATLAB corresponde
a una actividad posterior.

## 9. Pruebas automatizadas

Regresion ejecutada por bloques:

| Grupo | Pruebas | Subpruebas |
|---|---:|---:|
| Multi-RAG y cache E5 | 36 | 3 |
| API original y API RAG | 14 | 17 |
| Wrapper, generacion y contexto | 35 | 0 |
| Validadores y estadistica | 198 | 19 |
| Citas, contexto y configuracion | 99 | 28 |
| Ingesta y recuperacion complementaria | 69 | 16 |
| Total | 451 | 83 |

Resultados:

- Archivos de pruebas ejecutados: 19.
- Pruebas aprobadas: 451.
- Subpruebas aprobadas: 83.
- Fallos: 0.
- Incremento respecto al cierre anterior: 45 pruebas.

Las advertencias observadas corresponden a dependencias
externas de Starlette, NumPy y DeepLake.

La regresion se ejecuto por bloques debido a las restricciones
de memoria disponible en el equipo.

No se actualizaron dependencias durante esta validacion.

## 10. Validacion de la cache E5

Archivo: tests/test_rag_embedding_cache.py.

Se aprobaron seis pruebas automatizadas:

1. Reutilizacion de la instancia del modelo.
2. Reutilizacion del bloqueo de codificacion.
3. Inicializacion concurrente unica.
4. Independencia de configuraciones diferentes.
5. Rechazo de dimensiones incompatibles.
6. Exclusion de modelos incompatibles de la cache.

Estas pruebas utilizan modelos simulados.

No demuestran por si solas el consumo real de memoria
ni el rendimiento del modelo E5 con ambos corpus cargados.

## 11. Entorno de ejecucion

- Entorno Conda: RAGLAB-DOCLING.
- Python: 3.12.9.
- Sistema operativo: Windows.
- Procesamiento de embeddings mediante CPU.
- Dependencias: requirements_ppa.txt.
- Inventario: requirements_ppa_environment.txt.

Para ejecutar las pruebas especificas de Multi-RAG:

```powershell
conda run --no-capture-output -n RAGLAB-DOCLING python -m pytest tests/test_rag_manager.py tests/test_multirag_api.py tests/test_rag_embedding_cache.py -v
```

La ejecucion conjunta de toda la suite no se recomienda
en el equipo actual sin verificar previamente la memoria.

## 12. Limitaciones reconocidas

- Validacion real posterior a la optimizacion E5 pendiente.
- Medicion experimental del ahorro de memoria pendiente.
- Historiales independientes por RAG no implementados.
- Carga dinamica de documentos no implementada.
- Creacion dinamica de bases desde la interfaz pendiente.
- Filtrado individual de documentos no implementado.
- Integracion definitiva con CHATLAB pendiente.
- Validacion semantica avanzada no implementada.
- Disponibilidad de modelos gratuitos dependiente del proveedor.
- Costo monetario de consultas reales no verificado.
- Las pruebas simuladas no sustituyen la evaluacion experimental.

El sistema no constituye una herramienta certificada
para decisiones epidemiologicas o sanitarias autonomas.

## 13. Control de versiones

Repositorio personal: formayz/RAGLAB.

Rama: integracion-rag-diciembre.

Commit de referencia de la primera actividad:

56da0c1

Commit de implementacion Multi-RAG:

389876d461ce5799e505cbfe4b78acfd3ae5ef83

El respaldo de implementacion contiene 11 archivos,
1468 lineas incorporadas y 13 eliminadas.

El commit fue sincronizado con el repositorio personal
con divergencia local/remota de cero.

El repositorio original del profesor no fue modificado
durante este respaldo.

Los PDF, bases vectoriales y credenciales no forman parte
del commit de implementacion.

Por tanto, la reproduccion del sistema requiere disponer
adicionalmente de los recursos documentales y vectoriales.

## 14. Estado de la segunda actividad

Implementacion Multi-RAG desarrollada y respaldada.

Regresion automatizada aprobada: 451 pruebas y 83 subpruebas.

Aislamiento documental implementado y comprobado mediante
pruebas automatizadas de enrutamiento.

Cache compartida E5 implementada y validada mediante
pruebas simuladas.

La validacion experimental posterior a la optimizacion
y la medicion del consumo de memoria permanecen pendientes.

El estado actual no constituye el cierre experimental
definitivo de la actividad Multi-RAG.

La integracion con la interfaz corresponde a la tercera
actividad del proyecto.

## 15. Documentacion relacionada

- README.md: documentacion original del curso.
- README_PPA.md: primera actividad RAG especializada.
- README_MULTIRAG.md: segunda actividad Multi-RAG.

## 16. Matriz consolidada de validacion Multi-RAG

| Criterio | Resultado esperado | Resultado observado | Estado |
|---|---|---|---|
| Regresion automatizada | Sin fallos | 451 pruebas y 83 subpruebas aprobadas | Aprobado |
| Seleccion de base | Enrutamiento al agente seleccionado | Pruebas automatizadas aprobadas | Aprobado automatizado |
| Aislamiento documental | Sin mezcla entre bases | Validacion automatizada aprobada | Aprobado automatizado |
| Identificador invalido | Rechazo sin fallback | Pruebas automatizadas aprobadas | Aprobado automatizado |
| Compatibilidad API | Conservar servicios originales | 14 pruebas y 17 subpruebas aprobadas en el grupo API | Aprobado automatizado |
| Reutilizacion del modelo E5 | Una instancia compartida | Verificado con modelos simulados | Aprobado simulado |
| Concurrencia E5 | Inicializacion unica y bloqueo compartido | Verificado con modelos simulados | Aprobado simulado |
| Aislamiento de configuraciones | Separacion de configuraciones incompatibles | Verificado con modelos simulados | Aprobado simulado |
| Recuperacion real posterior a optimizacion | Evidencia exclusiva de cada corpus | No ejecutada en esta etapa | Pendiente experimental |
| Cambio real entre bases | Respuestas y fuentes de la base seleccionada | No ejecutado despues de optimizacion | Pendiente experimental |
| Abstencion real | No responder sin evidencia suficiente | Pendiente de validacion posterior | Pendiente experimental |
| Persistencia tras reinicio | Conservar configuracion y acceso a bases | No verificada en esta etapa | Pendiente experimental |
| Consumo de memoria | Cuantificar el efecto de la cache E5 | Medicion experimental no ejecutada | Pendiente experimental |

### Restriccion operativa

El equipo dispone de aproximadamente 7.70 GiB de RAM fisica
visible para Windows.

Durante la verificacion del 29 de diciembre de 2026,
la memoria disponible fue de 1.02 GiB, inferior al umbral
preventivo de 1.50 GiB establecido para iniciar la prueba.

Se aplaza la carga experimental conjunta de ambos corpus
para reducir el riesgo de agotamiento de memoria.

Los resultados automatizados y simulados no sustituyen
la validacion experimental del sistema.

## 17. Guia de instalacion, configuracion y ejecucion

### 17.1. Preparacion del entorno

Requisitos de referencia:

- Git.
- Conda.
- Python 3.12.9.
- Windows y PowerShell.
- Memoria suficiente para cargar el modelo E5.
- Acceso autorizado al proveedor OpenRouter.

Para preparar un entorno nuevo:

```powershell
conda create -n RAGLAB-DOCLING python=3.12.9 -y
conda run -n RAGLAB-DOCLING python -m pip install -r requirements_ppa.txt
```

El archivo requirements_ppa_environment.txt contiene
el inventario del entorno de referencia.

No se ha verificado una instalacion limpia en otro equipo.
Los comandos anteriores constituyen una guia de preparacion.

### 17.2. Configuracion de credenciales

La plantilla de variables se encuentra en:

- secrets/.env.example

El archivo local utilizado por la API es:

- secrets/.env

Si no existe el archivo local, se puede crear mediante:

```powershell
if (-not (Test-Path secrets/.env)) {
    Copy-Item secrets/.env.example secrets/.env
}
```

Configurar localmente OPENAI_API_KEY con una credencial
valida de OpenRouter.

El nombre de la variable se conserva por compatibilidad
con la implementacion existente.

No publicar credenciales ni incorporar secrets/.env
al repositorio.

El proveedor configurado es:

https://openrouter.ai/api/v1

El modelo general es openrouter/free.
Los agentes especializados utilizan sus configuraciones
de generacion y la politica free_only.

### 17.3. Configuracion de las bases de conocimiento

| Base | Configuracion | Almacenamiento vectorial |
|---|---|---|
| ppa | config_ppa.json | deeplake_db/ppa_docling_e5 |
| ppa_sanidad | config_ppa_sanidad.json | deeplake_db/ppa_sanidad_e5_contextual |

Ambas bases utilizan embeddings multilingual-e5-base
con dimension 768 y procesamiento mediante CPU.

Los corpus y almacenes vectoriales locales no se
distribuyen mediante el repositorio Git.

Deben aprovisionarse mediante los procedimientos de
ingesta correspondientes o respaldos autorizados.

El modelo E5 debe estar disponible localmente conforme
a la configuracion local_files_only.

### 17.4. Inicio del backend

Desde la raiz del proyecto:

```powershell
conda run --no-capture-output -n RAGLAB-DOCLING python -m api
```

Punto de entrada: api.app:app.

Puerto: 8010.

El punto de entrada existente escucha en 0.0.0.0.
Para una ejecucion exclusivamente local se puede utilizar:

```powershell
conda run --no-capture-output -n RAGLAB-DOCLING python -m uvicorn api.app:app --host 127.0.0.1 --port 8010
```

Direccion local:

http://127.0.0.1:8010

Documentacion interactiva de FastAPI:

http://127.0.0.1:8010/docs

### 17.5. Catalogo de bases

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8010/api/rag/bases"
```

### 17.6. Ejemplo de consulta epidemiologica

```powershell
$body = @{
    question = "Que es la peste porcina africana?"
    history = @()
    document_ids = $null
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post `
    -Uri "http://127.0.0.1:8010/api/rag/bases/ppa/chat" `
    -ContentType "application/json" `
    -Body $body
```

### 17.7. Ejemplo de consulta sanitaria

```powershell
$body = @{
    question = "Que medidas sanitarias se recomiendan frente a la PPA?"
    history = @()
    document_ids = $null
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post `
    -Uri "http://127.0.0.1:8010/api/rag/bases/ppa_sanidad/chat" `
    -ContentType "application/json" `
    -Body $body
```

Cada solicitud debe dirigirse exclusivamente a la base
seleccionada.

Los ejemplos anteriores ilustran el contrato de la API.
No representan respuestas experimentales obtenidas
despues de la optimizacion del modelo E5.

### 17.8. Gestion de errores

| Codigo HTTP | Identificador |
|---|---|
| 404 | knowledge_base_not_found |
| 503 | knowledge_base_unavailable |
| 501 | document_filter_not_implemented |
| 500 | multirag_internal_error |

No se permite sustituir automaticamente una base
inexistente o no habilitada por otra base.

### 17.9. Restricciones de ejecucion

La carga real de ambos corpus debe realizarse cuando
existan recursos de memoria suficientes.

La disponibilidad de modelos gratuitos depende
del proveedor externo.

Los ejemplos de consulta no deben interpretarse
como evidencia de validacion experimental ni como
garantia de costo monetario cero.

## 18. Arquitectura visual y decisiones tecnologicas

### 18.1. Diagrama de componentes

```mermaid
flowchart TD
    U[Usuario o cliente API] --> A[FastAPI - Puerto 8010]
    A --> R[Rutas Multi-RAG]
    R --> M[MultiRAGManager]
    M -->|ppa| P[RAG epidemiologico]
    M -->|ppa_sanidad| S[RAG sanitario]

    P <--> D1[DeepLake PPA]
    S <--> D2[DeepLake Sanidad]

    P -.-> E[Modelo E5 compartido]
    S -.-> E

    P --> W[Procesamiento y generacion]
    S --> W
    W --> O[OpenRouter - Politica free_only]
    O --> V[Validacion y fuentes]
    V --> F[Respuesta al cliente]
```

El diagrama representa las alternativas de seleccion.
Una solicitud utiliza exclusivamente una base.

El modelo de embeddings se comparte, pero los corpus,
vectores, metadatos y resultados de recuperacion
permanecen separados.

### 18.2. Estructura principal del proyecto

```text
RAGLAB-integracion/
|-- api/
|   |-- app.py
|   |-- multirag_routes.py
|   |-- rag_manager.py
|   |-- rag_retriever_ppa.py
|   |-- rag_sanidad.py
|   |-- rag_wrapper.py
|   |-- rag_generation_config.py
|   |-- rag_context_budget.py
|   |-- rag_citation_repair.py
|   |-- rag_evidence_validator.py
|   `-- schemas.py
|-- tests/
|-- secrets/
|   `-- .env.example
|-- deeplake_db/ (almacenamiento local)
|   |-- ppa_docling_e5/
|   `-- ppa_sanidad_e5_contextual/
|-- config.json
|-- config_ppa.json
|-- config_ppa_sanidad.json
|-- requirements_ppa.txt
|-- requirements_ppa_environment.txt
|-- README.md
|-- README_PPA.md
`-- README_MULTIRAG.md
```

La estructura presenta los componentes principales,
no el inventario exhaustivo del repositorio.

### 18.3. Justificacion de las decisiones tecnologicas

| Tecnologia | Justificacion |
|---|---|
| Python | Integracion de procesamiento documental, recuperacion y generacion |
| Docling | Procesamiento estructurado de documentos |
| DeepLake | Persistencia independiente de los almacenes vectoriales |
| Multilingual E5 | Representacion semantica multilingue |
| FastAPI | Exposicion de servicios mediante API REST |
| Pydantic | Validacion de solicitudes y respuestas |
| OpenRouter | Acceso a modelos mediante un proveedor unificado |
| Pytest | Validacion automatizada y control de regresiones |
| Git y GitHub | Trazabilidad, versionamiento y respaldo del desarrollo |

### 18.4. Decisiones de diseno

- Seleccion explicita de la base de conocimiento.
- Separacion de corpus y almacenes vectoriales.
- Reutilizacion controlada del modelo de embeddings.
- Ausencia de sustitucion automatica entre bases.
- Conservacion de la API original.
- Generacion especializada bajo politica free_only.
- Configuracion de credenciales fuera del codigo.
- Validacion automatizada antes de integrar cambios.

La optimizacion de memoria se encuentra implementada
y validada mediante pruebas simuladas.

Su impacto cuantitativo con el modelo real permanece
pendiente de medicion experimental.

## 19. Consolidacion de entregables Multi-RAG

| Entregable | Estado |
|---|---|
| Objetivo y alcance del sistema | Documentado |
| Arquitectura Multi-RAG | Implementada |
| Diagrama de componentes | Visualizado en GitHub |
| Estructura del proyecto | Documentada |
| Justificacion tecnologica | Documentada |
| Seleccion explicita de bases | Implementada y probada |
| Aislamiento documental | Validado mediante pruebas automatizadas |
| Configuraciones independientes | Implementadas |
| Cache compartida E5 | Implementada y validada mediante simulacion |
| Compatibilidad con API original | Validada mediante regresion |
| Dependencias y configuracion | Documentadas |
| Guia de instalacion y ejecucion | Documentada |
| Ejemplos de consultas | Documentados |
| Regresion automatizada | 451 pruebas y 83 subpruebas aprobadas |
| Matriz de validacion | Documentada |
| Repositorio personal | Versionado y sincronizado |
| Demostracion real posterior a optimizacion E5 | Pendiente |
| Medicion experimental de memoria | Pendiente |
| Instalacion limpia independiente | Pendiente |
| Integracion definitiva de interfaz | Siguiente etapa |

### 19.1. Estado de cierre

La implementacion del backend Multi-RAG y su
documentacion se encuentran consolidadas.

Las pruebas automatizadas respaldan el comportamiento
evaluado, pero no sustituyen la demostracion real
posterior a la optimizacion del modelo E5.

La validacion experimental permanece pendiente
por restricciones de memoria disponible.

La siguiente etapa corresponde a la integracion
de la interfaz RAGLAB, conservando la funcionalidad
existente y el aislamiento entre bases.
