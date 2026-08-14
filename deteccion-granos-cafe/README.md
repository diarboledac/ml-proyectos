# Detección de granos de café con YOLO

Detección del estado de madurez de granos de café mediante visión por computadora con
un modelo YOLO (Ultralytics). El sistema identifica y clasifica los granos en tres
clases: **maduro**, **no maduro** y **maduro defectuoso**.

## Dataset

- **Fuente:** Roboflow (COFFEE-BEANS-9).
- **Split:** 1728 imágenes de entrenamiento · 141 de validación · set de prueba.
- **Clases (3):** `Maduro`, `No maduro`, `Maduro defectuoso`.

## Modelo

- **Arquitectura:** YOLOv10 (Ultralytics) partiendo del preentrenado `yolov8n.pt`.
- **Configuración de entrenamiento:**
  - Tamaño de imagen: 640 × 640.
  - Optimizador: AdamW (lr inicial 0.001429) seleccionado automáticamente.
  - Aumento de datos: Blur, MedianBlur, ToGray y CLAHE.
- **Hardware:** GPU Tesla T4 (CUDA, 15 GB) en Kaggle.

## Resultados (validación)

| Clase | Imágenes | Instancias | Precisión (P) | Recall (R) | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| **Maduro** | 54 | 54 | 0.827 | 0.963 | 0.941 | 0.773 |
| **Maduro defectuoso** | 37 | 37 | 0.952 | 0.535 | 0.901 | 0.607 |
| **No maduro** | 50 | 50 | 0.972 | 0.691 | 0.965 | 0.644 |
| **Total** | 141 | 141 | **0.917** | **0.730** | **0.936** | **0.675** |

El entrenamiento (1 época, 108 batches) tardó 0.010 horas en GPU.

## Inferencia y exportación

- El modelo se exportó a **TorchScript** (`best.torchscript`).
- Inferencia en CPU: **185.33 ms** por imagen, con **4 detecciones** mostradas en la
  prueba realizada.
- También se generaron la **matriz de confusión** y la **curva F1** durante la
  validación.

## Cómo usar

1. Descargar el dataset COFFEE-BEANS-9 desde Roboflow y configurarlo en el notebook.
2. Ejecutar el notebook `entrenamiento_yolov10_granos_cafe.ipynb` en Kaggle o Colab
   (requiere GPU recomendada).
3. El notebook entrena, valida, inspecciona resultados y exporta el modelo a TorchScript.

## Dependencias

- Python 3.11+
- Ultralytics 8.3.169
- PyTorch 2.6.0+cu124
- Roboflow API

## Autor

Diego Alejandro Arboleda Cuero