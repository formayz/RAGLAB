# RAGLAB - Agente especializado en PPA

## 1. Objetivo

Implementar un sistema RAG especializado en peste porcina africana
(PPA), orientado a la consulta de evidencia cientifica documental,
con trazabilidad de fuentes, control de citas, validacion numerica
y estadistica, y abstencion ante evidencia insuficiente.

El sistema constituye una herramienta de apoyo a la investigacion.
No sustituye el criterio cientifico ni la decision humana.

## 2. Arquitectura implementada

1. Ingesta documental mediante Docling.
2. Extraccion de texto, tablas y metadatos.
3. Indexacion mediante multilingual-e5-base.
4. Almacenamiento vectorial mediante DeepLake.
5. Recuperacion mediante similitud coseno.
6. Expansion contextual de tablas cientificas.
7. Recuperacion complementaria de tablas inferenciales.
8. Control del presupuesto de contexto.
9. Generacion mediante un modelo de lenguaje.
10. Validacion estructural de citas.
11. Reparacion controlada de referencias.
12. Validacion numerica y estadistica.
13. Presentacion de resultados con trazabilidad y advertencias.

## 3. Configuracion de recuperacion

- Modelo: intfloat/multilingual-e5-base.
- Dimension vectorial: 768.
- Embeddings normalizados.
- Prefijos diferenciados para consultas y documentos.
- Recuperacion inicial: Top-K = 10.
- Metrica: similitud coseno.
- Exclusion de la seccion References.
- Expansion contextual de tablas: habilitada.
- Maximo de tablas seleccionadas para expansion: 2.
- Maximo de fragmentos adicionales por expansion: 8.
- Base vectorial en modo de solo lectura.
- Modelo de embeddings disponible localmente.
- Corpus experimental: 69 fragmentos indexados.

## 4. Recuperacion inferencial complementaria

Modulo: api/rag_inferential_retrieval.py.

La recuperacion complementaria identifica tablas con encabezados
que contienen indicadores estadisticos, intervalos de confianza
y valores p.

La identificacion se realiza mediante reglas heuristicas.
No constituye una clasificacion semantica especializada.

Configuracion:

- Habilitada.
- Maximo de tablas inferenciales consideradas: 1.
- Maximo de fragmentos adicionales: 8.
- Conservacion de la recuperacion inicial.
- Conservacion de similitudes originales.
- Identidades documentales unicas.
- Incorporacion de grupos inferenciales completos.
- Reutilizacion de la codificacion vectorial de la consulta.

Metodos de recuperacion registrados:

- vector
- table_expansion
- inferential_retrieval

En la evaluacion real se recupero una tabla inferencial completa
que no estaba presente en el contexto de la pregunta parafraseada.

No se garantiza que todas las tablas relevantes sean recuperadas.
La similitud vectorial no equivale a pertinencia cientifica.

## 5. Presupuesto de contexto

- Tokenizador: cl100k_base.
- Presupuesto total estimado: 18432 tokens.
- Prompt: 4096 tokens.
- Evidencia documental: 8192 tokens.
- Pregunta e historial: 1024 tokens.
- Reserva de generacion: 4096 tokens.
- Margen de seguridad: 1024 tokens.

Se preservan los fragmentos completos y los grupos de tablas
recuperados. Las exclusiones generan advertencias.

El conteo es estimado y puede diferir del tokenizador utilizado
por el proveedor del modelo generativo.

Resultados experimentales:

| Escenario | Recuperados | Seleccionados | Excluidos | Evidencia | Total estimado |
|---|---:|---:|---:|---:|---:|
| Explicita | 17 | 17 | 0 | 5351 | 13642 |
| Parafraseada | 19 | 19 | 0 | 5604 | 13889 |
| Sin evidencia | 15 | 15 | 0 | 4650 | 12928 |

Los tres escenarios conservaron la totalidad de sus fragmentos
y las partes de las tablas recuperadas.

## 6. Configuracion generativa

Modulo: api/rag_generation_config.py.

- Proveedor: OpenRouter.
- Modelo: nvidia/nemotron-3.5-super-vl:free.
- Restriccion de configuracion a modelos gratuitos.
- Temperatura: 0.0.
- Tiempo de espera: 120 segundos.
- Reintentos automaticos: 0.
- Razonamiento deshabilitado mediante configuracion.
- Fallback de proveedor deshabilitado.
- Parametros requeridos en el enrutamiento.
- Reserva de salida: 4096 tokens.

La configuracion generativa se centraliza en config_ppa.json.

Los modelos Gemma 4 evaluados previamente presentaron errores
HTTP 429. Nemotron Lightning agoto el presupuesto de salida
durante el razonamiento.

El modelo Nemotron Super VL permitio completar los tres
escenarios experimentales finales.

La restriccion a modelos gratuitos es preventiva y no sustituye
la comprobacion del consumo efectivo en OpenRouter.

El costo monetario de las consultas finales no fue verificado
de manera independiente.

## 7. Validacion de respuestas

El sistema incorpora controles para:

- Identificadores de fuentes.
- Correspondencia entre citas y referencias finales.
- Reparacion controlada de referencias.
- Correspondencia de valores numericos.
- Operadores de valores p.
- Medidas estadisticas como OR, RR, IRR y HR.
- Intervalos de confianza.
- Unidades de medida.
- Direccion de efectos.
- Contexto estadistico de filas de tablas.

La reparacion de citas no certifica la veracidad cientifica
de las afirmaciones.

La coincidencia numerica tampoco garantiza que una medida
estadistica corresponda a la covariable mencionada.

## 8. Abstencion

Prompt operativo: prompts/prompt_operativo_ppa.md.
Version: 1.1.

Cuando no existe evidencia suficiente para responder, se prioriza
la abstencion mediante el mensaje:

No existe evidencia suficiente en los fragmentos recuperados.

El historial conversacional no constituye evidencia cientifica.
Las respuestas deben fundamentarse en las fuentes recuperadas
para la consulta actual.

La evaluacion final sin evidencia produjo la abstencion esperada,
sin citas, sin errores tecnicos y sin reparacion de referencias.

## 9. Evaluacion experimental

Corpus: PPA_COMPLEJO.pdf.

Se evaluaron tres escenarios correspondientes a la actividad RAG:

1. Pregunta explicita con evidencia documental.
2. Pregunta parafraseada con evidencia documental.
3. Pregunta sin evidencia documental.

### 9.1. Recuperacion

| Escenario | Recuperacion anterior | Recuperacion integrada |
|---|---:|---:|
| Explicita | 17 | 17 |
| Parafraseada | 15 | 19 |
| Sin evidencia | 15 | 15 |

La pregunta parafraseada paso de recuperar cero partes de la
tabla estadistica objetivo a recuperar sus cuatro partes.

Se mantuvo Top-K = 10 y una codificacion E5 por recuperacion.

### 9.2. Resultados estadisticos de referencia

Medidas reportadas por el articulo:

| Variable | OR | IC 95% | Valor p |
|---|---:|---|---|
| Sexo masculino | 1.15 | 1.08-1.22 | <0.0001 |
| Edad, incremento de cinco anos | 0.66 | 0.47-0.95 | 0.025 |
| Incremento del nivel educativo | 0.97 | 0.97-0.98 | <0.0001 |

Las preguntas explicita y parafraseada reprodujeron las tres
estimaciones principales, sus intervalos y valores p.

Se conserva la denominacion OR utilizada por el documento.
La interpretacion debe considerar el modelo binomial negativo
y la variable de respuesta correspondiente al numero de animales.

### 9.3. Resultados de generacion

| Indicador | Explicita | Parafraseada | Sin evidencia |
|---|---|---|---|
| Fuentes recuperadas | 17 | 19 | 15 |
| Fuentes citadas | 4 | 2 | 0 |
| Estado general | requires_review | requires_review | abstained |
| Reparacion de citas | not_required | repaired | not_required |
| Validacion estructural | structurally_valid | structurally_valid | abstained |
| Validacion numerica | requires_review | requires_review | not_evaluated |
| Verificacion semantica | No | No | No |
| Error tecnico | No | No | No |

### 9.4. Observaciones cientificas

Pregunta explicita:

- Las tres estimaciones demograficas principales coinciden
  con los resultados de referencia.
- Se genero una afirmacion adicional imprecisa sobre otras
  granjas dentro de dos kilometros.
- Se observo una contradiccion entre la interpretacion de
  significancia estadistica y el valor p reportado.
- Se detectaron fechas sin cita inmediata.
- Algunas unidades y porcentajes derivados no fueron
  comprobados automaticamente.

Pregunta parafraseada:

- Se utilizaron directamente las fuentes inferenciales nuevas.
- Se recuperaron las tres estimaciones estadisticas principales.
- Se detectaron fechas sin cita inmediata.
- La unidad de cinco anos requirio revision especializada.
- La expresion de riesgo requiere precision respecto de la
  variable de respuesta del modelo estadistico.

Pregunta sin evidencia:

- Abstencion correcta en la ejecucion final.
- No se generaron afirmaciones cientificas adicionales.
- No se citaron fuentes.

Los resultados corresponden a ejecuciones experimentales
concretas. No garantizan un comportamiento identico en todas
las consultas futuras.

## 10. Pruebas automatizadas

Ultima regresion conjunta:

- Pruebas aprobadas: 406.
- Subpruebas aprobadas: 63.
- Pruebas fallidas: 0.
- Advertencias: 3.
- Tiempo de ejecucion: 15.51 segundos.

Modulos evaluados:

- API RAG.
- Validacion estructural.
- Validacion de evidencia.
- Wrapper especializado.
- Reparacion de citas.
- Expansion contextual de tablas.
- Validacion estadistica.
- Interpretacion de tablas estadisticas.
- Integracion estadistica.
- Presupuesto de contexto.
- Integracion del presupuesto.
- Configuracion generativa.
- Integracion generativa.
- Recuperacion inferencial.

Las advertencias corresponden a dependencias externas:
Starlette, NumPy y DeepLake.

No se actualizaron dependencias durante el cierre.

## 11. Entorno de ejecucion

- Entorno Conda: RAGLAB-DOCLING.
- Python: 3.12.9.
- Procesamiento de embeddings mediante CPU.
- Dependencias principales: requirements_ppa.txt.
- Inventario de paquetes: requirements_ppa_environment.txt.
- Paquetes registrados: 178.

El inventario no constituye un lockfile completo de Conda
ni garantiza una reproduccion exacta en otros equipos.

## 12. Limitaciones reconocidas

- La validacion semantica avanzada no esta implementada.
- La coincidencia numerica no garantiza correspondencia
  semantica entre afirmaciones y covariables.
- La numeracion de listas puede generar hallazgos numericos
  que no corresponden a afirmaciones cientificas.
- Las unidades de covariables y porcentajes derivados pueden
  requerir comprobacion humana.
- Las tablas incompletas o ambiguas requieren revision.
- No se reconstruyen automaticamente filas estadisticas
  ambiguas producidas por la extraccion documental.
- No se garantiza recuperar toda la evidencia relevante.
- La recuperacion inferencial utiliza reglas heuristicas.
- El conteo de tokens es aproximado.
- La disponibilidad de modelos gratuitos depende del proveedor.
- Las pruebas automatizadas no certifican la validez cientifica
  de todas las respuestas.
- La abstencion fue comprobada experimentalmente, pero no
  constituye una garantia universal.
- La integracion definitiva con la interfaz y MultiRAGs
  no forma parte de este cierre.

## 13. Control de versiones

- Repositorio personal: formayz/RAGLAB.
- Rama: integracion-rag-diciembre.
- Repositorio original: DataLab-UNAL/RAGLAB.

El desarrollo se mantiene en una rama independiente.

No se modifica el repositorio original del profesor.

Los documentos cientificos, bases vectoriales y credenciales
no se incluyen en este respaldo.

## 14. Estado de cierre de la primera actividad RAG

Arquitectura especializada implementada.

Regresion automatizada aprobada: 406 pruebas y 63 subpruebas.

Evaluacion experimental de los tres escenarios completada.

Recuperacion inferencial integrada y evaluada con el corpus real.

Abstencion correcta en el escenario final sin evidencia.

Las respuestas con evidencia conservan el requisito de revision
humana por las limitaciones cientificas y semanticas documentadas.

El cierre funcional de esta actividad no implica certificacion
cientifica ni disponibilidad de un sistema listo para produccion.

MultiRAGs y la integracion definitiva con la interfaz permanecen
fuera del alcance de este cierre.
