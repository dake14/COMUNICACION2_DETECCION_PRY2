# Reparto de la presentación

Son 22 diapositivas para tres personas. Cada una explica un proceso completo y sus diapositivas van seguidas. Las notas
del orador traen el detalle de cada diapositiva (tecla N en el HTML).

| | Proceso | Diapositivas |
|---|---|---|
| **Persona 1** | Cómo se genera la señal | 1 a 7 |
| **Persona 2** | Cómo se clasifica | 8 a 14 |
| **Persona 3** | Cómo se mide y la demostración | 15 a 22 |

## Persona 1: generar la señal

| Diapositiva | Tema |
|---|---|
| 1 y 2 | Portada y problema: llega una grabación I/Q y no se conoce la modulación, la tasa, la portadora ni el canal |
| 3 y 4 | Resultado principal (70,4 %) y línea de tiempo; van rápido |
| 5 | Generación: símbolos, pulso, canal, desvío de portadora y fase, y ruido. Seis transmisores |
| 6 | 14 canales con ecos y el origen de cada modelo |
| 7 | 18 canales sin ecos y el origen de cada modelo |

**Debe dominar:** pulso conformador, SNR, ISI, Rayleigh y Rician, y qué canales son diseño propio.

**Para pasar a la Persona 2:** «Ya tenemos la señal dañada por el canal; ahora veamos cómo el sistema la identifica».

## Persona 2: clasificar la señal

| Diapositiva | Tema |
|---|---|
| 8 | Esquema general: dos caminos miran la misma señal |
| 9 | Normalizador, red recuperadora y enfoque: de la nube de puntos a la constelación (tres pasos en el HTML) |
| 10 | Cuatro especialistas: espectro, potencias, envolvente y frecuencia |
| 11 | Fusión y prueba de ajuste, con una 16QAM y una 12PSK de ejemplo |
| 12 | Cuánto mejora recuperar los símbolos frente a la SVM |
| 13 | Cuánto mejora unir los cuatro especialistas |
| 14 | Cuánto aporta la prueba de ajuste |

**Debe dominar:** por qué hay dos caminos. Las FSK no tienen una constelación útil, y las QAM no se distinguen bien solo
por la envolvente.

**Cuidado con la 11:** es un ejemplo donde el sistema acierta. En general la 12PSK solo se detecta como desconocida el
25,4 % de las veces (diapositiva 19).

**Para pasar a la Persona 3:** «Ese es el proceso completo; ahora veamos cuánto acierta y dónde falla».

## Persona 3: medir el sistema y demostrarlo

| Diapositiva | Tema |
|---|---|
| 15 | Acierto por modulación |
| 16 | Matriz de confusión |
| 17 | Efecto de los ecos: el acierto baja de 89,5 % a 51,2 % |
| 18 | El mismo efecto visto en la constelación (cuatro pasos en el HTML) |
| 19 | Modulaciones que el sistema nunca vio |
| 20 | Tres intentos contra los ecos que no ayudaron |
| 21 | Demostración: abrir `abrir_interfaz.bat` y cargar un archivo de prueba |
| 22 | Cierre: lo logrado, los límites y lo que sigue |

**Debe dominar:** leer la matriz de confusión, la diferencia entre «Desconocida» (no se parece a ninguna) e
«Indeterminada» (ninguna opción llega al 35 %), y que todo se midió con señales simuladas.
