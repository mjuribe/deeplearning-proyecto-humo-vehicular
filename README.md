# Detección de emisiones visibles de vehículos con deep learning

Proyecto final del curso de Deep Learning (maestría). Comparamos dos detectores de objetos, **YOLO11s** (CNN de una etapa) y **RT-DETR-L** (detector basado en transformers), para detectar y clasificar el humo visible que emiten los vehículos, usando dos datasets públicos de Roboflow.

**Equipo:** 
Andrés Stevens Arrieta Muñoz     
Isaac Mesa Maya      
María José Uribe Henao     
Brayan Valencia Quintero      
Juan Castillo Pedreros   

> El modelo detecta **humo visible**, no gases. El humo negro o gris se asocia con material particulado de motores diésel mal calibrados; el blanco puede ser vapor de agua, aceite quemado o humo de llantas.

## Datasets

No se mezclaron para entrenar porque sus cajas encierran cosas distintas.

| | Dataset A: vehicle-smoke 3 | Dataset B: Car Smoke Detection |
|---|---|---|
| Fuente | [Roboflow Universe](https://universe.roboflow.com/big-qcovt/vehicle-smoke-3-ex490), versión v4 | [Roboflow Universe](https://universe.roboflow.com/national-university-of-computer-and-emerging-sciences-lahore/car-smoke-detection) |
| Licencia | CC BY 4.0 | CC BY 4.0 |
| Imágenes | 919 | 357 |
| Partición train / valid / test | 640 / 140 / 139 | 249 / 54 / 54 |
| Clases | NoSmoke, WhiteSmoke, GreySmoke, BlackSmoke | No Emission, White-Car-Emissions, Black-Cars-emissions |
| Qué encierra la caja | Humo: la nube. NoSmoke: el vehículo | El vehículo completo |

Las imágenes no están en este repositorio. En [`datos/README.md`](datos/README.md) se explica cómo descargarlas y prepararlas.

## Metodología

1. **Revisión de fugas.** En la partición original de Roboflow del dataset A, el 30 % de las imágenes de test tenía una casi idéntica en train. Re-partimos el dataset agrupando las imágenes casi iguales (hash perceptual, distancia ≤ 4) y asignando grupos completos a cada split (70/15/15), con lo que la fuga quedó en 0 %. En el dataset B la fuga era de 1,9 % y la partición se dejó igual.
2. **Entrenamiento** con pesos preentrenados en COCO y los mismos parámetros para todos los modelos: `imgsz=640`, `epochs=100`, `patience=20`, `seed=42`, `batch=16` (8 para RT-DETR-L), aumentaciones por defecto de Ultralytics.
3. **Experimentos** (elegidos con valid, nunca con test):
   - juntar GreySmoke y BlackSmoke en una clase DarkSmoke (humo oscuro): **se adoptó**;
   - reducir la aumentación de color (brillo ±20 %, saturación ±30 %): **se descartó**, porque empeoró el mAP en valid.
4. **Evaluación en test una sola vez** por configuración final.

## Resultados

### Dataset A (test: 139 imágenes)

| Modelo | Clases | mAP@50 | mAP@50-95 | Precisión | Recall | F1 | ms/imagen (T4) |
|---|---|---|---|---|---|---|---|
| YOLO11s | 4 | 0,531 | 0,282 | 0,465 | 0,591 | 0,520 | 10,0 |
| RT-DETR-L | 4 | 0,568 | 0,319 | 0,567 | 0,561 | 0,564 | 43,0 |
| YOLO11s | 3 | 0,571 | 0,289 | 0,579 | 0,568 | 0,573 | 10,7 |
| RT-DETR-L (color suave) | 3 | _sin evaluación en test (ver nota)_ | | | | | 43,8 |

**Nota:** RT-DETR-L con 3 clases solo tiene resultados en **valid** (mAP@50 = 0,570, mAP@50-95 = 0,310; ver la tabla siguiente). Los pesos de esa corrida se sobrescribieron por accidente con un entrenamiento interrumpido de 2 épocas antes de la evaluación en test, y no se volvió a entrenar. Por eso no se reporta su resultado en test.

### Dataset A: comparación de corridas en valid (140 imágenes)

Mejor época de cada corrida en valid, que es lo que se usó para decidir qué configuración se queda.

| Corrida | Clases | Color suave | valid mAP@50 | valid mAP@50-95 | Mejor época / épocas | Entrenamiento |
|---|---|---|---|---|---|---|
| YOLO11s | 3 | No | 0,568 | 0,309 | — / 68 | 20 min |
| YOLO11s | 3 | Sí | 0,533 | 0,293 | — / 53 | 16 min |
| RT-DETR-L | 4 | No | 0,531 | 0,285 | 50 / 70 | 65 min |
| RT-DETR-L | 3 | Sí | 0,570 | 0,310 | 50 / 70 | 66 min |

El RT-DETR-L de 3 clases se entrenó con la aumentación de color reducida, a diferencia del YOLO11s de 3 clases, que la usa normal. Para RT-DETR-L no se probó la variante de 3 clases sin color suave.

### Dataset B (test: 54 imágenes, 88 cajas)

| Modelo | mAP@50 | mAP@50-95 | Precisión | Recall | F1 | ms/imagen (T4) | Entrenamiento |
|---|---|---|---|---|---|---|---|
| YOLO11s | 0,735 | 0,386 | 0,735 | 0,696 | 0,715 | — | 100 épocas máx., `patience=20` |
| RT-DETR-L | 0,732 | 0,432 | 0,726 | 0,692 | 0,709 | 44,0 | 31 min, 100 épocas (mejor: 97) |

Los valores globales de YOLO11s son el promedio de sus métricas por clase, que es como los calcula Ultralytics.

**YOLO11s por clase en test:**

| Clase | Precisión | Recall | mAP@50 | mAP@50-95 | Cajas en test |
|---|---|---|---|---|---|
| No Emission | 0,775 | 0,875 | 0,870 | 0,630 | 40 |
| White-Car-Emissions | 0,681 | 0,548 | 0,666 | 0,246 | 39 |
| Black-Cars-emissions | 0,749 | 0,663 | 0,669 | 0,282 | 9 |

**RT-DETR-L, matriz de confusión en test** (confianza 0,25): acierta 39 de 40 No Emission, 30 de 39 White-Car-Emissions y 5 de 9 Black-Cars-emissions. La mayoría de sus errores son detecciones sobre el fondo (62 cajas White-Car-Emissions, 24 No Emission y 17 Black-Cars-emissions donde no había objeto etiquetado).

### Validación cruzada entre datasets

Cada modelo base se evaluó en el test del otro dataset, traduciendo las etiquetas a las clases equivalentes: NoSmoke ↔ No Emission, WhiteSmoke ↔ White-Car-Emissions y BlackSmoke ↔ Black-Cars-emissions. Las cajas de GreySmoke se descartaron porque no tienen equivalente en el dataset B. Se usaron los modelos de 4 clases del dataset A.

| Modelo | Entrenado → evaluado | mAP@50 | mAP@50-95 | F1 | NoSmoke / No Emission | WhiteSmoke / White | BlackSmoke / Black |
|---|---|---|---|---|---|---|---|
| YOLO11s | A → B | 0,403 | 0,248 | 0,399 | 0,905 | 0,087 | 0,217 |
| RT-DETR-L | A → B | 0,393 | 0,252 | 0,454 | 0,816 | 0,134 | 0,229 |
| YOLO11s | B → A | 0,359 | 0,233 | 0,419 | 0,919 | 0,077 | 0,082 |
| RT-DETR-L | B → A | 0,359 | 0,227 | 0,381 | 0,922 | 0,076 | 0,081 |

Las columnas por clase son mAP@50.

**Cómo leerla:**

- **La clase sin emisión se transfiere bien** (mAP@50 entre 0,82 y 0,92 en las cuatro direcciones), porque en los dos datasets la caja encierra el vehículo completo. Puede estar algo inflada: las imágenes NoSmoke del dataset A parecen venir de la misma fuente que el dataset B.
- **Las clases de humo casi no se transfieren** (mAP@50 entre 0,08 y 0,23). La causa principal es que las cajas significan cosas distintas: el modelo del dataset A dibuja la caja sobre la nube y el dataset B la espera sobre el vehículo, así que una detección correcta no alcanza el IoU de 0,5. Esta prueba mide sobre todo esa diferencia de anotación, no solo la capacidad de generalizar.
- **Los dos modelos se comportan casi igual**, lo que indica que el límite lo ponen los datos y no la arquitectura.

### Hallazgos

- **RT-DETR-L ubica mejor las cajas; YOLO11s es unas 4 veces más rápido** (10 ms frente a 44 ms por imagen). En los dos datasets, RT-DETR-L tiene mejor mAP@50-95 (A: 0,319 frente a 0,282; B: 0,432 frente a 0,386), mientras que el mAP@50 queda parejo o con ventajas pequeñas. Con tests de 139 y 54 imágenes, diferencias de 3 a 4 puntos son indicativas, no concluyentes.
- **RT-DETR-L en el dataset B no llegó a parar:** su mejor época fue la 97 de 100, así que probablemente se beneficiaría de entrenar más.
- **El color del humo es la parte difícil.** GreySmoke fue la peor clase con los dos modelos. Juntarla con BlackSmoke subió el mAP@50 de YOLO11s en 4 puntos y la precisión en 11, pero desplazó la confusión: el 39 % del humo blanco pasó a clasificarse como oscuro.
- **Los resultados de A y B no son comparables entre sí.** B detecta vehículos, que tienen bordes claros y que el modelo ya sabe encontrar desde el preentrenamiento; A detecta nubes, que no tienen bordes definidos.

### Limitaciones

- Datasets pequeños; Black-Cars-emissions tiene solo 9 cajas en el test de B.
- En el dataset A, WhiteSmoke incluye humo de llantas (derrapes), y las imágenes NoSmoke parecen provenir del dataset B.
- El humo tenue (motos, escapes con poco humo) no se detecta.

## Estructura del repositorio

```
├── README.md
├── requirements.txt
├── datos/
│   └── README.md                         # cómo obtener y preparar los datasets
├── docs/
│   └── decisiones_dsA.md                 # decisiones de datos del dataset A
├── notebooks/
│   ├── 01_preparar_dataset_A.ipynb       # versiones, conteo, fugas, re-partición, zip final
│   ├── 02_revisar_fugas_dataset_B.ipynb  # revisión de fugas del dataset B
│   ├── 03_entrenar_detector.ipynb        # YOLO11s / YOLO11m / RT-DETR-L en A o B
│   ├── 04_dsB_yolo11s_entrenamiento.ipynb  # YOLO11s en el dataset B
│   ├── 06_dsB_RTDETR_L_entrenamiento.ipynb # RT-DETR-L en el dataset B (Kaggle)
│   ├── 08_dsA_3_Clases_RTDETR_L_entrenamiento.ipynb  # RT-DETR-L con 3 clases en el dataset A
│   └── 09_validacion_cruzada.ipynb       # cada modelo evaluado en el test del otro dataset
└── resultados/
    ├── README.md
    └── figuras/                          # curvas, matrices de confusión, predicciones
```

## Cómo reproducir

1. **Preparar el dataset A:** `notebooks/01_preparar_dataset_A.ipynb`. Se necesita una cuenta de Roboflow; la API key se pide al ejecutar y no se guarda en el notebook.
2. **Revisar el dataset B:** `notebooks/02_revisar_fugas_dataset_B.ipynb`.
3. **Entrenar y evaluar:** `notebooks/03_entrenar_detector.ipynb`. Se elige el modelo y el dataset en la celda de configuración:
   ```python
   MODELO = "yolo11s"          # o "rtdetr-l"
   DATASET = "dsA"             # o "dsB"
   JUNTAR_GRIS_NEGRO = True    # variante de 3 clases (solo dataset A)
   EVALUAR_EN_TEST = False     # True solo para la configuración final
   ```

## Pesos de los modelos

Los archivos `best.pt` no se suben al repositorio por su tamaño (unos 19 MB para YOLO11s y unos 66 MB para RT-DETR-L). Están en la sección **Releases** del repositorio.

## Atribución

- vehicle-smoke 3, por "big", Roboflow Universe, licencia CC BY 4.0.
- Car Smoke Detection, por National University of Computer and Emerging Sciences (Lahore), Roboflow Universe, licencia CC BY 4.0.
- Modelos y entrenamiento con [Ultralytics](https://github.com/ultralytics/ultralytics).
