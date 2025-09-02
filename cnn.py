#----------------------------------------------------
# PASO 1: IMPORTAR LAS LIBRERÍAS
#----------------------------------------------------
import os
import math
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

#----------------------------------------------------
# PASO 2: CONSTRUIR EL MODELO DE LA CNN
#----------------------------------------------------

# Inicializar la CNN como una secuencia de capas
classifier = Sequential([
    Input(shape=(64, 64, 3)),
    # --- Capa 1: Primera Capa de Convolución y Pooling ---
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    # --- Capa 2: Segunda Capa de Convolución y Pooling ---
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    # --- Capa 3: Flattening ---
    Flatten(),

    # --- Capa 4: Capa Totalmente Conectada (Full Connection) ---
    Dense(units=128, activation='relu'),

    # --- Capa 5: Capa de Salida ---
    Dense(units=1, activation='sigmoid')
])

#----------------------------------------------------
# PASO 3: COMPILAR LA CNN
#----------------------------------------------------
# 'optimizer="adam"': Adam es un algoritmo de optimización eficiente.
# 'loss="binary_crossentropy"': Función de pérdida para clasificación binaria.
# 'metrics=["accuracy"]': Se monitorizará la precisión durante el entrenamiento.
classifier.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Imprime un resumen de la arquitectura del modelo
print("Resumen del Modelo:")
classifier.summary()

#----------------------------------------------------
# PASO 4: PREPROCESAMIENTO DE IMÁGENES
#----------------------------------------------------
# Se utiliza ImageDataGenerator para aumentar el dataset y evitar el sobreajuste.
# Esto crea nuevas imágenes a partir de las existentes aplicándoles transformaciones.
train_datagen = ImageDataGenerator(
    rescale=1./255,       # Normaliza los valores de los píxeles a [0, 1]
    shear_range=0.2,      # Aplica transformaciones de corte
    zoom_range=0.2,       # Aplica zoom aleatorio
    horizontal_flip=True  # Invierte imágenes horizontalmente
)

# Para el set de validación, solo se normalizan los píxeles.
test_datagen = ImageDataGenerator(rescale=1./255)

# Cargar las imágenes de entrenamiento desde el directorio
# Asegúrate de que la ruta 'dataset/training_set' sea correcta.
training_set = train_datagen.flow_from_directory(
    'datasets/training_set', # Ruta a la carpeta de entrenamiento
    target_size=(64, 64),   # Redimensiona todas las imágenes a 64x64
    batch_size=32,          # Número de imágenes a procesar en cada lote
    class_mode='binary'     # El modo es binario (perros y gatos)
)

# Cargar las imágenes de validación desde el directorio
# Asegúrate de que la ruta 'dataset/test_set' sea correcta.
test_set = test_datagen.flow_from_directory(
    'datasets/test_set',     # Ruta a la carpeta de validación
    target_size=(64, 64),
    batch_size=32,
    class_mode='binary'
)

# Calcular dinámicamente los pasos por época a partir de los generadores
batch_size = training_set.batch_size
steps_per_epoch = math.ceil(training_set.samples / batch_size)
validation_steps = math.ceil(test_set.samples / test_set.batch_size)

#----------------------------------------------------
# PASO 5: ENTRENAR EL MODELO
#----------------------------------------------------
# Inicia el proceso de entrenamiento.
# 'steps_per_epoch': Número de lotes por época (total de imágenes de ent. / tamaño de lote).
# 'epochs': Número de veces que el modelo verá el dataset completo.
# 'validation_data': Datos para evaluar el rendimiento del modelo después de cada época.
# 'validation_steps': Número de lotes para la validación.
classifier.fit(
    training_set,
    steps_per_epoch=steps_per_epoch,
    epochs=int(os.environ.get('EPOCHS', 25)),
    validation_data=test_set,
    validation_steps=validation_steps
)