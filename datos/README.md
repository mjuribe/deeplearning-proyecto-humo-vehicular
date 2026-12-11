# Datos

Las imágenes no se suben al repositorio. Se descargan de Roboflow Universe (licencia CC BY 4.0).

## Dataset A: vehicle-smoke 3

- Enlace: https://universe.roboflow.com/big-qcovt/vehicle-smoke-3-ex490
- Versión usada: **v4** (919 imágenes, sin aumentaciones), formato YOLOv11.
- Preparación: `notebooks/01_preparar_dataset_A.ipynb`. Descarga las versiones, cuenta cajas por clase, busca casi duplicados entre splits, re-parte por grupos (70/15/15, semilla 42) y genera `dsA_final.zip`.
- Decisiones: ver [`docs/decisiones_dsA.md`](../docs/decisiones_dsA.md).

## Dataset B: Car Smoke Detection

- Enlace: https://universe.roboflow.com/national-university-of-computer-and-emerging-sciences-lahore/car-smoke-detection
- 357 imágenes, partición 70/15/15 (249 / 54 / 54) en `dsB_70_15_15.zip`.
- Clases usadas: No Emission, White-Car-Emissions, Black-Cars-emissions.
- Clase Cars-emissions del original: _pendiente de documentar si se eliminó o se reasignó_.
- Revisión de fugas: `notebooks/02_revisar_fugas_dataset_B.ipynb` (1 de 54 imágenes de test con casi duplicado en train).

## Estructura esperada después de descomprimir

```
dsA_final/
├── data.yaml
├── train/{images,labels}
├── valid/{images,labels}
└── test/{images,labels}
```
