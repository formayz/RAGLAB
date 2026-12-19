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
7. Control del presupuesto de contexto.
8. Generacion mediante un modelo de lenguaje.
9. Validacion estructural de citas.
10. Reparacion controlada de referencias.
11. Validacion numerica y estadistica.
12. Presentacion de resultados con trazabilidad y advertencias.

## 3. Configuracion de recuperacion

- Modelo de embeddings: intfloat/multilingual-e5-base.
- Dimension vectorial: 768.
- Embeddings normalizados.
- Prefijos diferenciados para consultas y documentos.
- Recuperacion inicial: Top-K = 10.
- Metrica: similitud coseno.
- Exclusion de la seccion References.
- Expansion de tablas: habilitada.
- Maximo de tablas expandidas: 2.
- Maximo de fragmentos adicionales: 8.
- Base vectorial en modo de solo lectura.

## 4. Presupuesto de contexto

- Tokenizador: cl100k_base.
- Presupuesto total estimado: 18432 tokens.
- Prompt: 4096 tokens.
- Evidencia documental: 8192 tokens.
- Pregunta e historial: 1024 tokens.
- Reserva de generacion: 4096 tokens.
- Margen de seguridad: 1024 tokens.

Se preservan los fragmentos completos y los grupos de tablas
recuperados. Las exclusiones por presupuesto generan advertencias.

El conteo de tokens es estimado y puede diferir del tokenizador
utilizado por el proveedor del modelo de lenguaje.

## 5. Validacion de respuestas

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

## 6. Abstencion

Cuando no existe evidencia suficiente, el sistema contempla
la respuesta:

No existe evidencia suficiente en los fragmentos recuperados.

El historial conversacional no constituye evidencia cientifica.
Las respuestas deben fundamentarse en las fuentes recuperadas
para la consulta actual.

## 7. Resultados de pruebas automatizadas

Ultima regresion conjunta:

- Pruebas aprobadas: 339.
- Subpruebas aprobadas: 24.
- Pruebas fallidas: 0.
- Advertencias: 3.
- Tiempo de ejecucion: 18.75 segundos.

Las advertencias corresponden a dependencias externas:
Starlette, NumPy y DeepLake.

## 8. Entorno de ejecucion

- Entorno Conda: RAGLAB-DOCLING.
- Python: 3.12.9.
- Procesamiento de embeddings mediante CPU.
- Dependencias principales: requirements_ppa.txt.
- Inventario de paquetes: requirements_ppa_environment.txt.
- Paquetes registrados: 178.

El inventario no constituye un lockfile completo de Conda
ni garantiza una reproduccion exacta en otros equipos.

## 9. Estado de la generacion

El modelo NVIDIA Nemotron 3.5 Lightning presento agotamiento
del presupuesto de salida durante el razonamiento.

Los modelos gratuitos Google Gemma 4 31B y 26B presentaron
errores HTTP 429, incluso con solicitudes minimas.

No se ha determinado si la causa corresponde a restricciones
de cuota o disponibilidad del proveedor.

El modelo Gemma 4 31B permanece configurado provisionalmente
en el wrapper especializado.

La ultima consulta de cuota registro un consumo monetario
de USD 0.

## 10. Limitaciones reconocidas

- La validacion semantica avanzada no esta implementada.
- La coincidencia numerica no garantiza correspondencia
  semantica entre afirmaciones y covariables.
- Las tablas incompletas o ambiguas requieren revision humana.
- No se garantiza la recuperacion de toda la evidencia relevante.
- El conteo de tokens es aproximado.
- La disponibilidad de modelos gratuitos depende del proveedor.
- Las pruebas automatizadas no sustituyen la evaluacion
  experimental con modelos reales.
- La integracion definitiva con la interfaz y MultiRAGs
  no forma parte de este cierre.

## 11. Evaluacion experimental pendiente

Se deben completar tres escenarios:

1. Pregunta explicita con evidencia documental.
2. Pregunta parafraseada con evidencia documental.
3. Pregunta sin evidencia documental.

Se evaluara la recuperacion, la respuesta generada,
la trazabilidad, la correspondencia estadistica
y el comportamiento de abstencion.

Estado: pendiente por bloqueo del proveedor generativo.

## 12. Control de versiones

El desarrollo se mantiene en una rama independiente
del repositorio personal.

No se modifica el repositorio original del profesor.

Los documentos cientificos, bases vectoriales y credenciales
no se incluyen en este respaldo.

## 13. Estado de cierre

Implementacion y regresion automatizada aprobadas.

Evaluacion generativa real y configuracion definitiva
del modelo pendientes.

No se declara concluida la evaluacion integral del RAG
hasta resolver estos pendientes.
