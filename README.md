# Clasificacion automatica de requisitos de software

Proyecto final de la materia de Inteligencia Artificial.
Licenciatura en Ingenieria de Software, Facultad de Estadistica e Informatica, Universidad Veracruzana.

**Autor:** Isaac Adriano Vazquez Torres

## De que trata

Este proyecto clasifica requisitos de software escritos en ingles en cuatro categorias: **Funcional**, **Seguridad**, **Rendimiento** y **Usabilidad**. Compare dos clasificadores, Naive Bayes multinomial y Random Forest, usando Bag of Words para representar el texto. Tambien hice un prototipo web sensillo para clasificar requisitos nuevos.

## Datos

Use el [Software Requirements Dataset](https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset) de Kaggle, que esta basado en el corpus PROMISE NFR. Trae 626 requisitos en 12 categorias, repartidos en `datos/nfr.txt` y `datos/test.txt` con el formato `ETIQUETA:texto`.

Junte los dos archivos, me quede solo con las categorias F, SE, PE y US, quite los duplicdos y saque una muestra aleatoria de 40 requisitos por categoria (160 en total, con semilla 42).

## Estructura del repo

```
├── clasificacion_requisitos.ipynb   Analisis, preprocesamiento, experimentos y evaluacion
├── app.py                           Prototipo en Streamlit
├── modelo.joblib                    Modelo final ya entrenado
├── requirements.txt                 Dependencias
├── datos/                           Archivos originales del dataset
└── figuras/                         Graficas que genera el notebook
```

## Como lo hice

1. Analisis de los datos: distribucion de clases, valores faltantes, duplicados, etiquetas inconsistentes y longitud de los textos.
2. Preprocesamiento: quite duplicados, pase todo a minusculas, quite la puntuacion y los caracteres que no son letras ni numeros, y converti los textos a Bag of Words con `CountVectorizer`.
3. Particion estratificada 80/20: 128 requisitos para entrenaminto y 32 para prueba.
4. Experimentos: probe 11 configuraciones con validacion cruzada estratificada de 5 particiones, solo con el conjunto de entrenamiento. El vectorizador va dentro del `Pipeline`, asi que el vocabulario se aprende solo con los datos de entrenamiento de cada particion.
   - Naive Bayes (E1–E6): `alpha` de 1.0, 0.5 y 0.1, conservando o quitando stop words.
   - Random Forest (E7–E11): 50, 100 y 200 arboles con profundidad maxima de 10, 20 o libre.
5. Escogi la mejor configuracion de cada clasificador por F1 macro en validacion y despues las evalue con el conjunto de prueba.

## Resultados

| Modelo | Configuracion | F1 macro (validacion) | F1 macro (prueba) | Accuracy (prueba) |
|---|---|---|---|---|
| Naive Bayes (E5) | alpha=0.5, eliminando stop words | 0.7773 | 0.6951 | 0.6875 |
| Random Forest (E11) | 200 arboles, profundidad libre | 0.7357 | 0.7175 | 0.7188 |

El modelo final es Naive Bayes (E5) porque fue el mejor en validacion. Las metricas por clase, las matrices de confusion y el analisis de errores estan en el notebook.

## Como ejecutarlo

### Notebook en Google Colab

1. Abrir `clasificacion_requisitos.ipynb` en [Google Colab](https://colab.research.google.com) (Archivo → Abrir cuaderno → GitHub).
2. Agregar al inicio una celda que clone el repositorio, para tener acceso a la carpeta `datos/`:

```python
!git clone https://github.com/FosterJPG/ia-proyecto-final-requisitos.git
%cd ia-proyecto-final-requisitos
```

3. Ejecutar todas las celdas (Entorno de ejecucion → Ejecutar todas).

La primera celda del notebook instala `scikit-learn==1.9.1`. Fije esa version porque los resultados de Random Forest cambian entre versiones de la libreria, y asi salen los mismos valores que reporto.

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

El prototipo recibe un requisito en ingles y muestra la categoria predicha y la probabilidad de cada categoria.

![Prototipo](figuras/prototipo.png)
