# E7 · Clasificador de aprendizaje automático

- Generado: 2026-12-16T15:21:53+00:00
- Metas: Accuracy ≥ 70%, F1 ≥ 0.65, AUC ≥ 0.7
- **Veredicto: INCONCLUSO**

## Diagnóstico de datos

- Entrenamiento (`datasets\etiquetas_factores.csv`): 4 filas, 2 oradores, clases {'truth': 2, 'deviation': 2}.
  - Videos referenciados faltantes: ['videos/discurso.mp4'].
  - Conflictos de etiqueta para el mismo video/orador: 2.
- Anotación independiente (`datasets\anotacion_independiente.csv`): 6 filas, 3 discursos, 3 oradores; anotación a nivel sector / segmento.

## Modelos

| Modelo | Accuracy | F1 | AUC | Estado |
| --- | --- | --- | --- | --- |
| logistic_regression | — | — | — | NO EVALUABLE |
| random_forest | — | — | — | NO EVALUABLE |

## Motivos

- El dataset de entrenamiento referencia videos inexistentes: videos/discurso.mp4
- Hay etiquetas contradictorias para el mismo video y orador.
- Solo hay 4 filas etiquetadas para GroupKFold.
- La anotación independiente tiene 6 filas a nivel de sector.

No se ejecutó GroupKFold ni se rellenaron métricas con valores de respaldo. El veredicto quedaría INCONCLUSO por tamaño muestral incluso con los archivos presentes.
