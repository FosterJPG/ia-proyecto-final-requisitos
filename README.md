# Clasificación automática de requisitos de software

Proyecto final de la experiencia educativa de Inteligencia Artificial.
Licenciatura en Ingeniería de Software, Facultad de Estadística e Informática, Universidad Veracruzana.

**Autor:** Isaac Adriano Vázquez Torres

## Descripción

Modelo de aprendizaje automático que clasifica requisitos de software escritos en lenguaje natural (inglés) en cuatro categorías: **Funcional**, **Seguridad**, **Rendimiento** y **Usabilidad**. Se comparan dos clasificadores supervisados, Naive Bayes multinomial y Random Forest, usando una representación Bag of Words. Incluye un prototipo web para clasificar requisitos nuevos.

## Conjunto de datos

[Software Requirements Dataset](https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset) (Kaggle), basado en el corpus PROMISE NFR. Contiene 626 requisitos en 12 categorías, repartidos en `datos/nfr.txt` y `datos/test.txt` con el formato `ETIQUETA:texto`.

Se unen ambos archivos, se conservan las categorías F, SE, PE y US, se eliminan los duplicados y se toma una muestra aleatoria de 40 requisitos por categoría (160 en total, semilla 42).

## Estructura

```
├── clasificacion_requisitos.ipynb   Análisis, preprocesamiento, experimentos y evaluación
├── app.py                           Prototipo en Streamlit
├── modelo.joblib                    Modelo final entrenado
├── requirements.txt                 Dependencias
├── datos/                           Archivos originales del conjunto de datos
└── figuras/                         Gráficas generadas por el notebook
```

## Metodología

1. Análisis del conjunto de datos: distribución de clases, faltantes, duplicados, etiquetas inconsistentes y longitud de los textos.
2. Preprocesamiento: eliminación de duplicados, minúsculas, eliminación de puntuación y caracteres no alfanuméricos, tokenización y Bag of Words (`CountVectorizer`).
3. Partición estratificada 80/20: 128 requisitos de entrenamiento y 32 de prueba.
4. Experimentos: 11 configuraciones evaluadas con validación cruzada estratificada de 5 particiones sobre el conjunto de entrenamiento. El vectorizador forma parte del `Pipeline`, por lo que se ajusta solo con los datos de entrenamiento de cada partición.
   - Naive Bayes (E1–E6): `alpha` de 1.0, 0.5 y 0.1, conservando o eliminando stop words.
   - Random Forest (E7–E11): 50, 100 y 200 árboles con profundidad máxima de 10, 20 o libre.
5. Selección de la mejor configuración de cada clasificador por F1 macro de validación y evaluación final con el conjunto de prueba.

## Resultados

| Modelo | Configuración | F1 macro (validación) | F1 macro (prueba) | Accuracy (prueba) |
|---|---|---|---|---|
| Naive Bayes (E5) | alpha=0.5, eliminando stop words | 0.7773 | 0.6951 | 0.6875 |
| Random Forest (E11) | 200 árboles, profundidad libre | 0.7357 | 0.7175 | 0.7188 |

El modelo final es Naive Bayes (E5), seleccionado por su desempeño en validación. Las métricas por clase, las matrices de confusión y el análisis de errores están en el notebook.

## Ejecución

### Notebook en Google Colab

1. Abrir `clasificacion_requisitos.ipynb` en [Google Colab](https://colab.research.google.com) (Archivo → Abrir cuaderno → GitHub).
2. Insertar al inicio una celda que descargue el repositorio para tener acceso a la carpeta `datos/`:

```python
!git clone https://github.com/FosterJPG/ia-proyecto-final-requisitos.git
%cd ia-proyecto-final-requisitos
```

3. Ejecutar todas las celdas (Entorno de ejecución → Ejecutar todas).

La primera celda del notebook instala `scikit-learn==1.9.1`. Los resultados de Random Forest varían entre versiones de la biblioteca, por lo que se fija la versión para reproducir los valores reportados.

### Notebook en local

```bash
pip install -r requirements.txt
jupyter notebook clasificacion_requisitos.ipynb
```

### Prototipo

```bash
pip install -r requirements.txt
streamlit run app.py
```

El prototipo recibe un requisito en inglés y muestra la categoría predicha y la probabilidad estimada para cada categoría.

![Prototipo](figuras/prototipo.png)
