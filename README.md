# CNN - Perros vs Gatos

Proyecto de ejemplo que contiene una CNN entrenada con Keras/TensorFlow para clasificación binaria (perro vs gato).

## Contenido

- `cnn.py`: script principal que construye, compila y entrena la CNN.
- `requirements.txt`: lista de dependencias detectadas (tensorflow, keras, pillow, h5py, numpy).

## Requisitos

- macOS / Linux / Windows con Python 3.8+ (se probó con Python 3.11/3.13).
- Espacio libre para descargar paquetes (TensorFlow ≈200 MB).

## Estructura esperada del dataset

Coloca tus imágenes con esta estructura en la raíz del proyecto:

# CNN - Perros vs Gatos

Proyecto de ejemplo que contiene una CNN entrenada con TensorFlow/Keras para clasificación binaria (perro vs gato).

## Qué hay de nuevo

- `cnn.py`: mantiene la definición del modelo y el pipeline de datos.
- `scripts/clean_images.py`: detecta y mueve imágenes corruptas a `datasets/_corrupt`.
- `scripts/train.py`: script de entrenamiento que añade callbacks y guarda el mejor modelo en `models/best_model.h5`.
- `scripts/infer.py`: carga el modelo guardado y hace inferencia sobre una imagen.

## Requisitos

- Python 3.8+
- Dependencias en `requirements.txt` (tensorflow, pillow, h5py, numpy). Usa un virtualenv.

## Estructura esperada del dataset

Coloca tus imágenes con esta estructura en la raíz del proyecto:

```text
datasets/
├── training_set/
│   ├── cats/
│   └── dogs/
└── test_set/
    ├── cats/
    └── dogs/
```

## Comandos principales

Crear virtualenv e instalar dependencias:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install -r requirements.txt
```

Limpiar archivos corruptos o no-imagenes (recomendado antes de entrenar):

```bash
python scripts/clean_images.py
```

Entrenar (guarda el mejor modelo en `models/best_model.h5`):

```bash
EPOCHS=3 python scripts/train.py
```

Inferencia sobre una imagen:

```bash
python scripts/infer.py datasets/test_set/cats/11925.jpg
```

## Notas técnicas y mejoras aplicadas

- El script calcula automáticamente `steps_per_epoch` y `validation_steps` desde el conteo de imágenes.
- Se agregó `ModelCheckpoint` (monitor=`val_accuracy`) y `EarlyStopping` (patience=3).
- `scripts/clean_images.py` detecta archivos que PIL no puede abrir o que generan "Truncated File Read" y los mueve a `datasets/_corrupt`.

## Recomendaciones

- Añadir `TensorBoard` como callback para monitorizar training.
- Ajustar arquitectura y data augmentation si quieres mejor precisión.
- Para entrenamientos largos, usa checkpoints y/o resume desde `models/best_model.h5`.

---
README actualizado automáticamente.
    print('tensorflow', tf.__version__)
