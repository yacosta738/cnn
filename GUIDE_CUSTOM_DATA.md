Guía rápida: entrenar este repo con tus propias imágenes (no sólo dogs/cats)

Resumen rápido

- Objetivo: usar la misma infraestructura (scripts/clean_images.py, cnn.py, scripts/train.py, scripts/infer.py) para cualquier conjunto de imágenes organizadas por carpetas.

Checklist (rápido)

- Preparar carpetas: `datasets/training_set/<class_name>/...` y `datasets/test_set/<class_name>/...` — Done
- Limpiar archivos no-imagen: `python scripts/clean_images.py` — recomendado
- Ajustar `cnn.py` para binario o multiclase (cambiar última Dense + loss) — ver ejemplos
- Ejecutar entrenamiento: `EPOCHS=... python scripts/train.py`
- Inferir: `python scripts/infer.py path/to/image.jpg`

1) Estructura de datos

- Crea carpetas así (ejemplo para 3 clases: apple/orange/banana):

```text
datasets/
├── training_set/
│   ├── apple/
│   ├── orange/
│   └── banana/
└── test_set/
    ├── apple/
    ├── orange/
    └── banana/
```

- `flow_from_directory` asigna etiquetas automáticamente según el nombre de carpeta y expone `training_set.class_indices`.

2) Clasificación binaria vs multiclase

- Binaria (2 clases): salida actual en `cnn.py` está configurada con `Dense(1, activation='sigmoid')` y `loss='binary_crossentropy'`.
- Multiclase (>2 clases): cambia la última capa y la pérdida:
  - Última capa: `Dense(num_classes, activation='softmax')`
  - Compilación: `loss='categorical_crossentropy'`
  - Y en `flow_from_directory(...)` usa `class_mode='categorical'` para one-hot.

Ejemplo (modificación mínima en `cnn.py`):

```python
# para 5 clases
num_classes = 5
# ... en la definición del modelo ...
Dense(units=num_classes, activation='softmax')
# compile
classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
```

3) Tamaño de imagen y batch

- `target_size=(64,64)` es pequeño y rápido; para mejores resultados usa 128/160/224.
- Ajusta `batch_size` según memoria GPU/CPU.

4) Desequilibrio de clases

- Opciones fáciles:
  - Oversampling: duplicar imágenes de clases pequeñas en carpetas de entrenamiento.
  - Usar `class_weight` en `fit(...)` (si no usas `flow_from_directory` con un dataset nativo, puedes calcular y pasar class_weight).
  - Ajustar `ImageDataGenerator` para generar más transformaciones de la clase minoritaria.

5) Aumentos (augmentation)

- Current `train_datagen` ya aplica rescale, shear, zoom y horizontal_flip.
- Añade `rotation_range`, `width_shift_range`, `height_shift_range`, `brightness_range` si aplica.

6) Transfer learning (recomendado para datasets pequeños)

- Reemplaza la arquitectura por un backbone pre-entrenado (MobileNetV2, ResNet50) y añade una cabeza personalizada.
- Ejemplo es: `base = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights='imagenet'); base.trainable=False`.

7) Guardar mapeo de etiquetas para inferencia

- Durante entrenamiento imprime y guarda `training_set.class_indices` en JSON para usar en `infer.py` y mostrar etiquetas legibles.

8) Comandos útiles

```bash
# limpiar
python scripts/clean_images.py
# entrenar
EPOCHS=5 python scripts/train.py
# inferir
python scripts/infer.py datasets/test_set/<class>/<example.jpg>
```

9) Tips rápidos de validación

- Usa `validation_split` o carpetas separadas.
- Visualiza curvas de entrenamiento con TensorBoard.

10) Problemas comunes

- Archivos ocultos (.DS_Store, Thumbs.db) -> `scripts/clean_images.py` los mueve a `datasets/_corrupt`.
- Si usas multiclase, asegúrate `class_mode='categorical'` y que la última Dense tenga `num_classes` unidades.

Si quieres, actualizo `scripts/infer.py` para cargar y mostrar `class_indices` desde un `class_map.json` que guarde `training_set.class_indices` después del `fit()` y adaptar la salida a etiquetas legibles; ¿lo añado ahora?  
