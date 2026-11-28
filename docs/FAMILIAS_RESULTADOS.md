# Etapa 2: enrutador de familias con especialistas

Diseño en `docs/superpowers/specs/2026-11-25-modulaciones-digitales-design.md`. Código en `src/familias/` y
`experiments/exp_f1_especialistas.py`; resultados en `results/familias/resumen.json` y `filas_pliegues.json`; el modelo
final, entrenado con los seis generadores, en `results/familias/modelo/`.

## Resultado con generadores no vistos

Tres pliegues; cada uno deja fuera un par de generadores (`repo` + `gr_fir_mmse`, `procedural` + `gr_polifase`,
`frecuencia` + `analogico`). Son 6912 archivos conocidos del banco `data/banco/digitales`, con 6000 pasos de
entrenamiento por especialista.

| Exactitud | Fusión | Espectro | Potencias | Envolvente | Frecuencia |
|---|---|---|---|---|---|
| Familia, SNR ≥ 10 dB | **81,9 %** | 41,5 % | 69,2 % | 72,6 % | 65,5 % |
| Clase (18), SNR ≥ 10 dB | **65,5 %** | 25,0 % | 47,8 % | 45,0 % | 47,2 % |
| Familia, todas las SNR | 78,0 % | 40,4 % | 65,1 % | 67,5 % | 59,6 % |
| Clase, todas las SNR | 58,6 % | 23,0 % | 40,9 % | 37,4 % | 38,6 % |

La fusión supera al mejor especialista solo por 9 puntos en familia y 18 en clase: los especialistas se complementan.

**Familias a SNR ≥ 10 dB:**

| Familia | Exactitud |
|---|---|
| Amplitud | 95,5 % |
| Frecuencia | 93,7 % |
| Fase | 79,4 % |
| QAM | 78,7 % |
| APSK | 49,9 % |

**Clases a SNR ≥ 10 dB:**
- Las mejores son 2FSK (94,6 %), 4FSK (89,2 %), 4PAM, 4ASK, OOK y BPSK (81 % a 88 %).
- Las peores son las QAM densas: 64QAM (26,9 %) y 256QAM (21,5 %).

**Confusiones principales:**
- El orden de la QAM: 256 → 64, 256 → 16, 64 → 16.
- OOK con 4ASK.
- 16APSK con 32QAM.
- GMSK con MSK.
- QPSK con π/4-DQPSK.

Estas vistas resumen la señal: no ven la constelación, así que distinguir el orden de una QAM o separar APSK de QAM le
toca a la CNN de constelación de la cascada. El enrutador debe usarse para la familia y como prior, no como clasificador
final.

**Por canal:**
- Los canales con multitrayecto son el punto débil: `gr_multitrayecto` 28,7 %, `ecos_largos` 36,2 %, `mp_largo` 38,4 %,
  TDL 42–43 %.
- Ideal, IQ/DC, imperfecciones de GNU Radio y cuantización quedan entre 86 % y 89 %.

**Desconocidas (familia asignada, SNR ≥ 10 dB):**

| Desconocida | Familia asignada |
|---|---|
| 3FSK | frecuencia, 93,5 % |
| 8FSK | frecuencia, 97,2 % |
| 6PSK | fase, 60,1 % |
| 12PSK | fase, 57,7 % |
| 128QAM | QAM, 72,0 % |
| 24QAM | QAM, 79,2 % |
| HEX19 | se reparte entre QAM y APSK |
| ANILLOS12 | se reparte entre QAM y APSK |
| 8QAM_ESTRELLA | se reparte entre fase y QAM |
| ARB_B | se reparte entre fase y QAM |

Las desconocidas caen en la familia que les corresponde, lo que sirve para decir «parece de la familia X, pero no es
ninguna de las conocidas».

## Unidades nuevas (superteam, 2026-11-26)

| Unidad | Archivo | Qué hace | Estado |
|---|---|---|---|
| U7 | `src/familias/tasa.py` | Tasa de símbolo ciega también para envolvente constante (FSK, MSK, GMSK), con tres detectores cíclicos (envolvente, \|Δf\| y f²) | Contrato revisado; segundo intento implementado por Claude |
| U8 | `src/familias/tonos.py` | Cuenta los tonos de una FSK y estima el índice de modulación h con el histograma de la frecuencia instantánea en los tramos estables | Contrato revisado; aceptada al segundo intento de agy |
| U9 | `src/familias/conforme.py` | Lista conforme «también puede ser» (LAC) y salida final con equivalencias «misma señal que» | Aceptada al primer intento; criterio revisado |

**U7, tasa ciega.** La regla es:
1. Filtrar a la banda ocupada.
2. Aplicar los tres detectores.
3. Medir la prominencia de cada detector contra la mediana de su banda.
4. Entre los detectores fuertes, tomar la frecuencia más baja, para no caer en armónicos.

Resultados a SNR 20:
- MSK, 2FSK, 4FSK y QPSK a 4, 8 y 16 muestras por símbolo dan error < 2 % en los 36 casos.
- GMSK acierta con BT 0,5 y falla en los 3 casos con BT 0,3 (la semilla 1 sortea ese BT): estima de 26 a 37 muestras
  por símbolo. Con BT bajo, el pulso gaussiano borra casi todo el rasgo cíclico.

El puntaje no sirve para detectar si hay señal: el ruido puro da una mediana de 4,1 y el GMSK más débil 5,6.

**U8, tonos.**
- El primer intento contaba 5 tonos en 4FSK: las transiciones entre tonos llenaban el histograma y creaban un pico
  falso cerca de 0.
- El contrato se corrigió para usar solo los tramos con varianza local por debajo de la mediana.
- Con 16 muestras por símbolo, SNR 30 y semillas 0 a 2:

| Señal | Tonos | h estimado |
|---|---|---|
| 2FSK h = 1 | 2 | 0,975 |
| 4FSK h = 0,5 | 4 | 0,500 |
| 3FSK h = 0,8 | 3 | 0,788 |
| MSK | 2 | 0,475 |

**U9, conforme.**
- La cobertura queda a ±0,02 de max(1 − α, exactitud del argmax).
- El conjunto siempre incluye el argmax, así que la cobertura no puede bajar de esa exactitud.

Pruebas en `tests/test_familias_unidades.py`.

## Integración con la constelación (2026-11-27)

`experiments/exp_f2_integracion.py`, resultados en `results/familias/integracion/resumen.json` y el paquete en
`results/familias/integracion/paquete_integrado.joblib` (motor «Familias + constelación» de la interfaz, el de defecto).

**Cómo decide.** P(modulación) = P(familia) × P(modulación | familia).
- P(familia) es la del enrutador.
- Dentro de las familias de constelación, P(modulación | familia) es el producto enrutador × decisor de la cascada,
  renormalizado en la familia.
- La probabilidad de desconocida viene de la puerta del decisor.
- En la familia de frecuencia decide el enrutador. El contador de tonos marca desconocida si ve 3 tonos o más,
  distintos de 4, con puntaje ≥ 0,8.

**Datos.**
- El decisor aprendió las 14 modulaciones de constelación (OOK … 32APSK) con las huellas de `digitales_entreno`, sin
  reentrenar la CNN.
- El banco `digitales` se parte en dos:
  - Calibración: los archivos con índice 0 del catálogo y las desconocidas de validación.
  - Evaluación: los archivos con índice 1 y las desconocidas de prueba (128QAM, 12PSK, 8FSK, 8QAM estrella, ARB_A,
    ARB_B).
- Los generadores son los mismos del entrenamiento: estos números no son comparables con los de la tabla de arriba, que
  deja fuera pares de generadores.

**Decisiones tomadas con la partición de calibración.**

| Opción dentro de la familia | Exactitud dentro de la familia | Exactitud en las 14 clases |
|---|---|---|
| Enrutador solo | 74,9 % | 66,1 % |
| Decisor solo | 65,1 % | 57,6 % |
| Producto | **78,3 %** | **73,1 %** |

- El producto gana: la constelación sube APSK de 81 % a 88,5 % y QAM de 47 % a 56 %.
- Tonos: sin el corte de puntaje, la regla marcaba como desconocida el 40 % de las FSK conocidas. Con puntaje ≥ 0,8
  marca el 1,7 % y atrapa el 42,7 % de las 3FSK.
- Puerta: el intercepto se desplazó −1,7. Es el mayor desplazamiento que deja como mucho un 10 % de conocidas marcadas
  como desconocidas a SNR ≥ 10 dB.
- Umbral: 0,31, el mayor que deja como mucho un 10 % de conocidas sin decidir.
  - El criterio de la cascada (85 % de exactitud entre las aceptadas) daba un umbral de 0,89 y dejaba sin decidir el
    65 % de las conocidas.
  - Con 18 clases, la duda debería expresarse con la lista «también puede ser» de la etapa 3, no con un umbral alto.

**Resultado en la partición de evaluación, SNR ≥ 10 dB:**

| | Fusión | Fusión sin umbral | Enrutador solo | Cascada original (sus 6 clases) |
|---|---|---|---|---|
| Conocidas correctas | 69,7 % | 70,7 % | 69,6 % | 41,9 % |
| Conocidas sin decidir | 8,1 % | 0 % | 0 % | 47,5 % |
| Conocidas marcadas desconocidas | 3,9 % | 6,8 % | 0 % | 10,1 % |
| Desconocidas detectadas | 30,2 % | 36,9 % | 0 % | 43,6 % |
| Desconocidas no aceptadas como conocida | 48,1 % | 36,9 % | 0 % | 95,1 % |

- En las 6 clases que la cascada ya conocía, la fusión acierta 66,2 % frente al 41,9 % de la cascada original.
- En las 18 clases empata con el enrutador, pero agrega lo que el enrutador no tiene: puede decir «desconocida».
- Por familia, fusión frente a enrutador:

| Familia | Fusión | Enrutador |
|---|---|---|
| Amplitud | 88,9 % | 89,4 % |
| Frecuencia | 85,1 % | 86,1 % |
| Fase | 74,0 % | 73,1 % |
| APSK | 58,4 % | 63,0 % |
| QAM | 37,7 % | 34,7 % |

  Con umbral, las «sin decidir» cuentan como error.
- La 16QAM mejora de 38,9 % a 55,6 %. La 256QAM empeora de 36,7 % a 28,3 % por el umbral y la puerta.
- **Desconocidas:**

| Desconocida | Detectada | No aceptada como conocida |
|---|---|---|
| ARB_A | 63 % | 80 % |
| ARB_B | 57 % | 74 % |
| 8QAM estrella | 24 % | 42 % |
| 8FSK | 19 % | 19 % |
| 128QAM | 14 % | 56 % |
| 12PSK | 4 % | 17 % |

  Con 14 clases inscritas, una 12PSK o una 128QAM se parecen demasiado a 8PSK o 256QAM: la puerta casi no las separa.
- **Por canal:** de 91 % en ideal, LTE-EPA y deriva de portadora a 28 % en `mp_largo` y 36 % en `gr_multitrayecto`.

**Interfaz.**
- El motor nuevo devuelve `enrutador` con:
  - las familias;
  - la clase que vota cada especialista;
  - la rama (constelación o frecuencia);
  - en la rama de frecuencia, los tonos, h, muestras por símbolo y si el conteo es fiable.
- La tarjeta «Enrutador de familias» lo muestra entre la constelación y la salida de la CNN.
- El banco de ejemplos pasó a `data/banco/digitales`.
- Código:
  - Fusión: `src/familias/integracion.py` (U10, agy; contrato revisado al producto de expertos).
  - Tarjeta: `pintarEnrutador` en `src/interfaz/web/app.js` (U11, agy).
  - Pegamento: `src/interfaz/integrado.py`.

## Etapa 3: «también puede ser» y «misma señal que» (2026-11-27)

El motor integrado ahora devuelve, junto a la decisión:
- `tambien_puede_ser`: las otras modulaciones de la lista conforme, con su probabilidad.
- `misma_senal_que`: las equivalencias del catálogo (`EQUIVALENTES` en `src/banco/modulaciones.py`):
  - BPSK = DBPSK;
  - QPSK = DQPSK;
  - OOK = 2ASK unipolar;
  - MSK = OQPSK con pulso de medio seno = 2FSK de fase continua con h = 0,5.
- `mas_probable`, que se muestra cuando la decisión queda «sin decidir».

La interfaz lo escribe bajo la modulación detectada (`pintarAlternativas` en `app.js`, unidad U12 de agy).

**Cómo se calcula la lista.**
- Es una lista conforme LAC (`src/familias/conforme.py`, U9) sobre las 19 salidas de la fusión. Incluye «Desconocida»:
  para una señal no vista, la lista puede decir «también puede ser: desconocida».
- Se calibra con la partición de calibración en todas las SNR, con α = 0,1.
- El corte queda en 0,967: entra toda opción con probabilidad ≥ 3,3 %.
- Calibrar solo con SNR ≥ 10 dB daba listas algo más cortas (3,2 opciones), pero con 84 % de cobertura a SNR baja.

**Resultado en la partición de evaluación:**

| | La respuesta correcta está en la lista | Opciones de media | Una sola opción |
|---|---|---|---|
| SNR < 10 dB | 88,1 % | 4,9 | 10 % |
| SNR ≥ 10 dB | 90,3 % | 3,6 | 20 % |
| Conocidas, SNR ≥ 10 dB | 93,3 % | 3,2 | 23 % |
| Desconocidas, SNR ≥ 10 dB («Desconocida» en la lista) | 85,9 % | 4,2 | 16 % |

La cobertura cumple el 90 % pedido. Las listas son largas porque la fusión acierta cerca del 70 %: cuando duda, lo dice,
en vez de esconderlo detrás de una sola respuesta. Con canales difíciles (TDL Rician, multitrayecto) la lista llega a 8 o
9 opciones.

## Etapa 4: especialistas dentro de cada familia (2026-11-27)

`experiments/exp_f3_especialistas_familia.py`. Los modelos, `info.json` y `medicion.json` están en
`results/familias/especialistas_familia/`.

**Qué mira el especialista.**
- Toma los símbolos que recupera la cascada robusta, hasta 2048 por archivo.
- Con ellos arma cuatro histogramas finos de 256 casillas (`src/familias/detalle.py`, U13, agy): I, Q, |s| y fase.
- Antes de los histogramas normaliza la potencia y gira la constelación con la cuarta potencia. Así la rejilla de una
  QAM cae sobre los ejes y cada nivel es un pico.
- La red es la misma CNN 1-D de los especialistas de familia (`Especialista`).
- Se entrena con `digitales_entreno`, sin frecuencia. Cada archivo aporta 4 ventanas de largo aleatorio (≥ 256
  símbolos), para que aprenda también con capturas cortas.

**Medición dentro de la familia** (partición de calibración, SNR ≥ 10 dB):

| Grupo | n | Enrutador | Decisor | Especialista | Enr. × dec. | Enr. × dec. × esp. |
|---|---|---|---|---|---|---|
| Amplitud | 387 | **92,0 %** | 74,4 % | 76,7 % | **92,0 %** | 90,2 % |
| Fase | 637 | **84,3 %** | 56,7 % | 54,3 % | 83,7 % | 79,3 % |
| QAM | 509 | 47,0 % | 56,6 % | 50,1 % | 55,8 % | **58,9 %** |
| APSK | 269 | 81,0 % | 88,1 % | 85,5 % | 88,5 % | **88,9 %** |
| QAM + APSK juntas | 778 | 47,6 % | 60,2 % | 56,0 % | 59,1 % | **64,1 %** |

- El especialista solo vale la pena en QAM y APSK. En amplitud y fase el enrutador ya separa las clases, y el producto
  con el especialista empeora. En frecuencia no hay constelación que mirar.
- Lo mejor es tratar QAM y APSK como un solo grupo. El enrutador las confunde entre sí: un 16APSK cae en «QAM» con
  frecuencia. El especialista ve los anillos de la APSK y lo corrige.
- **Límite de la física.**
  - En señales limpias el especialista acierta el 74 % de las QAM, y entre 83 % y 88 % con 1024 símbolos o más.
  - 64QAM y 256QAM necesitan más SNR y más símbolos de los que tiene buena parte del banco: entre niveles vecinos de
    una 256QAM hay 1/15 de la amplitud.

**Cómo entra en la fusión.**
- `fusionar` recibe `grupos=[("qam", "apsk")]` y `p_especialista`. Dentro del grupo, P(m | grupo) es enrutador ×
  decisor × especialista, renormalizado.
- P(grupo) es la suma de P(qam) y P(apsk) del enrutador.
- Las demás familias siguen igual.
- Con el especialista se recalibró todo con la partición de calibración:
  - Puerta: el desplazamiento pasó a −1,5.
  - Umbral: pasó a 0,36.
  - Corte conforme: pasó a 0,975.

**Resultado en la partición de evaluación, SNR ≥ 10 dB:**

| | Fusión | Fusión sin umbral | Sin especialista, sin umbral | Enrutador solo |
|---|---|---|---|---|
| Conocidas correctas | **71,2 %** | **73,3 %** | 69,9 % | 69,6 % |
| Conocidas sin decidir | 8,9 % | 0 % | 0 % | 0 % |
| Conocidas marcadas desconocidas | 4,1 % | 6,9 % | 9,1 % | 0 % |
| Desconocidas detectadas | 30,2 % | 37,5 % | 42,6 % | 0 % |
| Desconocidas no aceptadas como conocida | 47,2 % | 37,5 % | 42,6 % | 0 % |

La columna «sin especialista» usa la misma puerta recalibrada; por eso detecta más desconocidas que en la sección de
integración.

| Familia | Antes | Con especialista | Enrutador |
|---|---|---|---|
| APSK | 58,4 % | **66,4 %** | 63,0 % |
| QAM | 37,7 % | **44,6 %** | 34,7 % |
| Amplitud | 88,9 % | 88,4 % | 89,4 % |
| Fase | 74,0 % | 71,7 % | 73,1 % |
| Frecuencia | 85,1 % | 84,9 % | 86,1 % |

- Por clase: 16QAM 58,7 %, 32QAM 47,5 %, 64QAM 27,1 %, 256QAM 42,5 % (antes 28,3 %), 16APSK 63,6 %, 32APSK 69,2 %.
- En las 6 clases de la cascada original, la fusión sube a 65,9 % (la cascada original daba 41,9 %).
- La lista «también puede ser» cubre el 90,5 % a SNR ≥ 10 dB con 3,5 opciones de media (antes 3,6).
- **Lo que cuesta.**
  - El especialista solo conoce 6 clases: ante una 128QAM o una 8QAM estrella elige la más parecida con mucha seguridad.
  - Eso le quita masa a la puerta: sin umbral, las desconocidas detectadas bajan de 42,6 % a 37,5 %.
  - La 128QAM detectada bajó a 11,7 %; la 8QAM estrella está en 24,1 %.

**Interfaz.**
- La tarjeta del enrutador suma la fila «Constelación (QAM/APSK)» cuando la familia más probable es QAM o APSK.
- Ejemplo: un 16APSK del banco en canal ideal.
  - El enrutador duda: QAM 51,9 %, APSK 46,3 %.
  - El especialista vota 16APSK con 89,5 %.
  - La fusión responde 16APSK con 95,2 %.

## Etapa 5: desconocidas parecidas a una conocida (2026-11-27)

`experiments/exp_f4_desconocidas.py` y `src/familias/ajuste.py` (U14, agy). Mediciones y selección en
`results/familias/desconocidas/`.

**La idea.** Antes de responder una clase, se comprueba que los símbolos recuperados caben en su constelación ideal.
Es física pura y no se entrena con desconocidas.

**Cómo se mide**, para cada clase de constelación (14 plantillas; PI4DQPSK se ve como 8PSK):
- **Error contra la plantilla.**
  - Se buscan el giro y la ganancia que mejor la ajustan: 48 giros más 3 pasos de mínimos cuadrados.
  - El error se divide por el de un ajuste libre, k-means con 64 puntos. Así no hace falta conocer la SNR.
  - Si los símbolos forman nubes apretadas que no caen sobre la plantilla, la razón se dispara. Es el caso de una
    12PSK contra 8PSK.
- **Ocupación.** Es el número efectivo de puntos de la plantilla que se usan (entropía de las cuentas). Una 128QAM
  cae sobre parte de la rejilla de 256QAM y deja vacías las esquinas.

**Dos intentos fallidos con el prototipo:**
- Tomar «la plantilla que mejor ajusta» no sirve: la de 256QAM ajusta cualquier señal, y la plantilla correcta ganaba
  solo el 8 % de las veces.
- Comparar con un k-means del doble de puntos que la plantilla tampoco: BPSK y OOK «pasaban» con cualquier señal.

**Calibración.**
- Umbrales de cada clase:
  - Salen de `digitales_entreno`: unos 400 archivos por clase a SNR ≥ 10 dB.
  - Con los ~100 archivos de la partición de calibración, el cuantil del 2 % era ruidoso.
  - Una clase no cabe si su razón supera el cuantil 1 − β de su propia clase, o su ocupación queda bajo el cuantil β.
- Fusión:
  - Una clase que no cabe conserva un peso w de su masa.
  - El resto pasa a «Desconocida» (`fusionar(..., consistentes=...)`, revisión U10d, agy).
- β y w:
  - Se eligieron con la partición de calibración y la misma regla de la puerta: como mucho un 10 % de conocidas
    marcadas desconocidas a SNR ≥ 10 dB.
  - Quedaron β = 0,02 y w = 0,5. Con β = 0,1 se detectaba más, pero marcaba el 14 % de las conocidas.
  - La puerta pasó a −1,6 y el umbral a 0,35.

**Selección en la partición de calibración** (SNR ≥ 10 dB; desconocidas de validación):

| | Sin ajuste | β 0,02, w 0,5 |
|---|---|---|
| Conocidas correctas | 70,8 % | 70,3 % |
| Conocidas marcadas desconocidas | 4,8 % | 5,8 % |
| Desconocidas detectadas | 30,6 % | 44,3 % |
| 6PSK | 3,5 % | 41,9 % |
| 24QAM | 23,8 % | 37,7 % |

**Resultado en la partición de evaluación**, SNR ≥ 10 dB. Es la primera vez que se miran 12PSK y 128QAM:

| | Etapa 4 | Con ajuste | Con ajuste, sin umbral |
|---|---|---|---|
| Conocidas correctas | 71,2 % | 70,4 % | 72,5 % |
| Conocidas sin decidir | 8,9 % | 8,7 % | 0 % |
| Conocidas marcadas desconocidas | 4,1 % | 5,1 % | 8,0 % |
| Desconocidas detectadas | 30,2 % | **38,4 %** | 44,4 % |
| Desconocidas no aceptadas como conocida | 47,2 % | **52,1 %** | 44,4 % |

| Desconocida | Etapa 4 | Con ajuste |
|---|---|---|
| 12PSK | 5,0 % | **25,4 %** |
| 8QAM estrella | 24,1 % | **48,2 %** |
| 128QAM | 11,7 % | 10,5 % |
| ARB_A | 64,2 % | 66,4 % |
| ARB_B | 56,5 % | 58,9 % |
| 8FSK | 19,0 % | 19,4 % |

- **128QAM** no mejora. En las sintéticas a 30 dB la ocupación la separa (0,68 frente a 0,94 de una 256QAM), pero a
  15–20 dB queda en 0,85–0,88 frente a 0,93. Las nubes de una 256QAM ya se tocan y la rejilla ocupada no se distingue.
  Es el mismo límite físico que tiene 256QAM frente a 64QAM.
- **Lo que cuesta.**
  - En conocidas se pierde 0,8 puntos. Casi todo es OOK, de 85,8 % a 78,7 %: 10 de sus 92 archivos de evaluación
    no caben, frente al ~4 % esperado (4,3 % en entreno y 3,9 % en calibración).
  - Los que fallan están repartidos entre generadores y canales; con 92 archivos parece azar. No se ajustó nada mirando
    la evaluación.
  - Las demás clases pierden de 0 a 2 puntos.
- La lista «también puede ser» cubre el 90,7 % con 3,4 opciones de media.
- **Tiempo:** la prueba agrega unos 0,8 s por señal en la interfaz (15 plantillas y un k-means).

**Interfaz.** Debajo de la decisión aparece una nota cuando una de las tres clases más probables no cabe. Por ejemplo,
con una 12PSK de `gr_polifase` con deriva de reloj, la respuesta es «Desconocida» y la nota dice: «Los símbolos no caben
en la constelación ideal de 8PSK, 32QAM, 64QAM».

## Matrices de confusión y comparación por etapas (2026-11-27)

**Cómo se generan.** `experiments/exp_f5_confusion.py` las calcula sobre los 5760 archivos de la partición de
evaluación de `digitales`.
- **Datos:** quedan en `results/familias/confusion/confusion.json`.
- **Cascadas viejas:** red y mixta se corrieron archivo por archivo, en unos 5 minutos cada una.
- **Etapas 2b y 4:** se reconstruyen quitándole piezas al paquete actual. Comparten su calibración: puerta −1,6 y
  umbral 0,35.

**Dónde se ven.**
- **Página `/confusion`** (`confusion.html`, `confusion.js`; U16, agy). Tiene estas opciones:
  - versión;
  - SNR;
  - nivel (modulación o familia);
  - celdas en porcentaje de la fila o en número de archivos;
  - con o sin umbral.

  La tabla de comparación cambia de matriz con un clic.
- **Analizador:** el selector «Modelo» ofrece cada etapa como motor. Así se puede meter una señal propia y ver qué
  responde cada versión.

| Versión | Conocidas, SNR ≥ 10 | Desconocidas, SNR ≥ 10 | Sin decidir, SNR ≥ 10 | Conocidas, todas | Desconocidas, todas | Sin decidir, todas |
|---|---|---|---|---|---|---|
| Cascada «Red + refino» | 14,3 % | 47,7 % | 44,7 % | 11,7 % | 49,3 % | 45,7 % |
| Cascada «Mixta + refino» | 14,1 % | 43,5 % | 47,5 % | 11,5 % | 42,0 % | 52,3 % |
| Cascada robusta | 14,3 % | 43,6 % | 57,0 % | 12,0 % | 39,9 % | 60,9 % |
| Enrutador de familias solo | 69,6 % | 0 % | 0 % | 62,1 % | 0 % | 0 % |
| Enrutador × decisor | 68,1 % | 29,7 % | 13,2 % | 59,5 % | 25,5 % | 19,9 % |
| + especialista QAM/APSK | 71,5 % | 28,7 % | 8,7 % | 63,7 % | 24,5 % | 12,8 % |
| + ajuste a la constelación (actual) | 70,4 % | 38,4 % | 8,7 % | 62,8 % | 32,1 % | 12,3 % |
| Actual sin umbral | 72,5 % | 44,4 % | 0 % | 64,9 % | 40,6 % | 0 % |

- **Columnas:** «Conocidas» es sobre las 18 clases. «Desconocidas» es el porcentaje de desconocidas respondidas como
  tales. «Sin decidir» cuenta las conocidas a las que no se respondió nada.
- **Las cascadas viejas solo conocen 6 clases** (BPSK, QPSK, 8PSK, 16QAM, 64QAM, 4PAM). Las otras 12 nunca pueden
  acertarlas; en sus 6 clases la robusta da 41,9 %. Su alta tasa de «desconocidas» viene de dudar de todo: dejan sin
  decidir casi la mitad de las conocidas.

## Regulador de ISI y entreno graduado (2026-11-28)

El diagnóstico de la matriz de confusión mostró que el multitrayecto explica casi toda la pérdida (95,6 % en canal
ideal, 84,2 % sin multitrayecto, 47,3 % con él). Midiendo la relación señal / ISI de cada canal (QPSK con RRC, sin
ruido, ganancia por bloque y el mejor retardo del trayecto principal), los ecos sorteados dejan una mediana de 0-4 dB en
casi todos los canales con multitrayecto: el eco llega casi tan fuerte como el trayecto directo.

**Regulador** (`src/banco/isi.py`, U17 por agy neon): `isi_db` fija la potencia del rayo más fuerte frente a la suma de
los ecos, en dB, en los 14 canales de `CANALES_CON_ECOS`; los ecos conservan sus proporciones y la energía total.
`armar_banco --isi-aleatorio f,a,b` le da a una fracción f de esos archivos un nivel U(a, b) y `--isi-niveles` asigna
niveles fijos en ciclo. El nivel sale de un generador aparte: sin regulador el banco es idéntico bit a bit al anterior
(96/96 archivos, también con GNU Radio). En `gr_multitrayecto` y `gr_dinamico` la medida queda en ~3 dB aun sin ecos:
es la deriva de reloj que les mete GNU Radio, no ISI.

**Experimento** (`exp_f6_isi`): entreno graduado = `digitales_entreno` con la mitad de sus archivos con ecos a
U(0, 30) dB y el resto idéntico (comparación pareada). Se reentrenaron el enrutador, el especialista QAM/APSK, la
inscripción del decisor, la calibración y los umbrales del ajuste; el recuperador y la CNN de la cascada no. Curva:
`data/banco/digitales_isi`, 9 072 archivos, 14 canales con ecos × 6 niveles × 18 clases, SNR 10-30 dB.

| Exactitud de conocidas (con umbral) | Entreno natural | Entreno graduado |
|---|---|---|
| Evaluación, SNR ≥ 10, todas | 70,4 % | 70,4 % |
| · canales con ecos / sin ecos | 52,2 % / 84,5 % | 51,3 % / 85,2 % |
| Desconocidas detectadas | 38,4 % | 38,5 % |
| Curva, ecos a 0 / 5 / 10 dB | 51,2 / 63,3 / 75,5 % | 51,1 / 63,5 / 75,7 % |
| Curva, ecos a 15 / 20 / 30 dB | 83,4 / 87,9 / 89,5 % | 85,9 / 88,2 / 88,9 % |

Entrenar con ISI graduada **no cambia nada medible** (±1 punto; el +2,5 a 15 dB es la única diferencia). La curva
explica por qué: con ecos a 30 dB todos los canales con multitrayecto llegan a ~89 %, lo mismo que los canales sin ecos,
aunque el entreno natural casi no tenía ecos suaves. El clasificador ya generaliza a ISI leve; con ISI fuerte la
información que recibe está destruida, porque los símbolos vienen del recuperador, que no ecualiza. Lo que puede mover
la aguja es un ecualizador ciego en la recuperación (o reentrenar recuperador y CNN con ISI graduada), no más variedad
en el entreno de las etapas de familias. Los modelos activos siguen siendo los naturales; los graduados quedan en
`results/familias_graduada` (sin subir) y el banco en `data/banco/digitales_entreno_graduado`.

**Clúster de dos PC** (`src/cluster.py`, `scripts/cluster.sh`): con `COM2_DASK=tcp://<ip>:8786` todo `joblib.Parallel`
de los experimentos reparte sus archivos entre esta PC y DAKE-PC por Dask. Las dos dan las mismas probabilidades del
enrutador (|ΔP| ≤ 6·10⁻⁷) y huellas de la cascada iguales hasta 10⁻³ (CPU Intel frente a AMD). Hay que sincronizar los
modelos de `results/` (no todos están en git) y reiniciar los trabajadores antes de cada corrida; el script lo hace.

## Ecualizador ciego y recuperador con ISI graduada (2026-11-28)

**Ecualizador lineal ciego** (prototipo, 1 800 archivos de la curva, exactitud del decisor de constelación): la ruta
actual (FSE T/2 de 17 coeficientes, autofoco y refino dirigido por los modos) da 56,1 %. Arrancar con CMA da 55,7 %, y
CMA con 33 coeficientes, 52,4 %. Como cota de diagnóstico (no es parte del sistema: en uso real no se conoce la
modulación) se le dio al refino el alfabeto verdadero: 58,3 %, apenas +2 a 4 puntos en cada nivel de ISI. Si ni con el
alfabeto correcto mejora, la ecualización lineal no es el camino. La tasa de símbolo ciega acierta 84 % con ecos a 0 dB
frente a 91 % a 30 dB: tampoco es la causa principal.

**Recuperador reentrenado** (`exp_c7_recuperador --isi-fraccion --rondas --base`): desde el recuperador robusto, 30
rondas (22 500 pasos) en cada GPU a la vez. Graduado (RTX 3080): la mitad de los ejemplos con ecos a U(0, 30) dB.
Control (RTX 5060, DAKE-PC): el mismo entreno con ecos naturales, para separar el efecto del regulador del de entrenar
más. Con cada uno se rehicieron símbolos, especialista QAM/APSK, huellas, mediciones, decisor y curva (modelos en
`results/cascada/modelos_isi`, resultados en `results/familias_rec_*`, sin subir).

| Conocidas, SNR ≥ 10 (con umbral) | Actual | Control | Graduado |
|---|---|---|---|
| Pérdida de validación del recuperador | 0,1245 | 0,1222 | 0,1228 |
| Evaluación, todas | 70,4 % | 71,0 % | 70,1 % |
| · canales con ecos / sin ecos | 52,2 / 84,5 % | 52,6 / 85,3 % | 50,9 / 85,0 % |
| Desconocidas detectadas | 38,4 % | 37,3 % | 38,6 % |
| Curva, ecos a 0 / 5 / 10 dB | 51,2 / 63,3 / 75,5 % | 51,0 / 62,8 / 76,5 % | 50,8 / 63,2 / 75,7 % |
| Curva, ecos a 15 / 20 / 30 dB | 83,4 / 87,9 / 89,5 % | 83,1 / 87,8 / 89,5 % | 84,1 / 88,0 / 89,6 % |

Tampoco cambia nada: todas las diferencias están dentro del ruido (±1,2 puntos con 1 512 archivos por nivel). Con la
arquitectura actual (8 muestras por símbolo, ventana de 1 024) el recuperador no aprende a deshacer ecos
fuertes ni viéndolos más seguido. Siguen activos el recuperador y los modelos de siempre.

## Falta
- 128QAM frente a 256QAM: haría falta más SNR o más símbolos; la prueba no puede inventar la separación.
- GMSK frente a MSK: U8 no separa BT 0,3.
- El multitrayecto sigue débil, como en la cascada: ni entrenar las etapas con ISI graduada, ni un ecualizador lineal ciego, ni reentrenar el recuperador con ISI lo arreglan (ver arriba). Lo que queda es un cambio de arquitectura (ecualizador no lineal / decisión realimentada, o más contexto que 1 024 muestras).
