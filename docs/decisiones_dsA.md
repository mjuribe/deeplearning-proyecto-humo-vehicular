# Decisiones de datos: dataset A (vehicle-smoke 3)

- Versión elegida: v4 (919 imágenes; sin aumentaciones; auto-orient)
- Versiones comparadas: v1, v2, v3, v4, v5, v6, v7
- Qué encierran las cajas: las cajas de humo encierran la nube; NoSmoke encierra el vehículo completo. WhiteSmoke incluye humo de llantas (derrapes). Las imágenes NoSmoke parecen venir del dataset de Lahore (dataset B); no está confirmado.
- GreySmoke: se dejó como clase aparte en el dataset (más de 40 cajas). La variante de 3 clases (GreySmoke + BlackSmoke = DarkSmoke) se genera al entrenar, sin cambiar la partición.
- Clases finales: NoSmoke, WhiteSmoke, GreySmoke, BlackSmoke
- Partición de Roboflow: 73 pares de casi duplicados entre splits; 28 imágenes de test (30,4 %) tenían un casi duplicado en train o valid
- Partición usada: nueva, 70/15/15 por grupos de imágenes casi iguales (semilla 42, umbral de hash 4); casi duplicados entre splits después: 0
- Polígonos convertidos a cajas: 169

## Conteo final por split y clase

| split | imágenes | NoSmoke | WhiteSmoke | GreySmoke | BlackSmoke |
|---|---|---|---|---|---|
| train | 640 | 93 | 311 | 190 | 334 |
| valid | 140 | 19 | 64 | 40 | 68 |
| test | 139 | 19 | 64 | 40 | 72 |
| total | 919 | 131 | 439 | 270 | 474 |

## Comparación de versiones de Roboflow

| versión | imágenes | test | test con casi duplicado | % test duplicado |
|---|---|---|---|---|
| v1 | 2612 | 253 | 129 | 51,0 |
| v2 | 1590 | 154 | 64 | 41,6 |
| v3 | 1342 | 130 | 50 | 38,5 |
| v4 | 919 | 92 | 28 | 30,4 |
| v5 | 752 | 76 | 27 | 35,5 |
| v6 | 627 | 63 | 17 | 27,0 |
| v7 | 447 | 44 | 7 | 15,9 |
