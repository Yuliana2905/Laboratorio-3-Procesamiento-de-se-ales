# Laboratorio 3 Procesamiento de señales 
## Análisis espectral de la voz 
## Docente: Carolina Corredor Bedoya
## Integrantes:
## ·Liseth Yuliana Clavijo 
## ·Maria Camila Rodriguez
## ·Adriana Valentina Alarcon 
## Fecha: Octubre 2025

# Introducción
La voz humana es una señal compleja que contiene información fisiológica, emocional y lingüística. Su análisis mediante técnicas de procesamiento digital permite caracterizarla en términos de frecuencia, intensidad, brillo y estabilidad.

En esta práctica se estudia la señal de voz de seis personas —tres hombres y tres mujeres— con el fin de identificar diferencias entre ambos géneros a partir de su espectro de frecuencias. Se utiliza Python y la librería Librosa para realizar la adquisición, análisis temporal y frecuencial, y la estimación de parámetros característicos como la frecuencia fundamental (F0), el brillo espectral, la intensidad, el jitter y el shimmer. A través de este análisis se busca comprender cómo los aspectos anatómicos y fisiológicos de las cuerdas vocales influyen en las propiedades espectrales de la voz, y cómo las herramientas digitales pueden emplearse para cuantificar dichas diferencias con fines clínicos o de diagnóstico.

# Marco teorico
## Señal de voz
La voz es una señal acústica generada por la vibración de las cuerdas vocales al paso del aire exhalado desde los pulmones. Su forma y frecuencia dependen de factores anatómicos (longitud y tensión de las cuerdas vocales) y de las cavidades de resonancia. En el dominio temporal, la voz se observa como una onda periódica cuasiarmónica, mientras que en el dominio frecuencial presenta un conjunto de armónicos distribuidos en torno a una frecuencia fundamental.

## Frecuencia fundamental (F0)
Corresponde a la frecuencia más baja del espectro de la voz y representa el número de vibraciones por segundo de las cuerdas vocales. En promedio, las voces masculinas presentan valores entre 85 y 180 Hz, mientras que las femeninas se encuentran entre 165 y 255 Hz, debido a diferencias fisiológicas en la masa y longitud de las cuerdas vocales. Su análisis permite distinguir el tono de la voz y detectar posibles alteraciones vocales.

## Transformada de Fourier
La Transformada de Fourier (FFT) es una herramienta matemática que permite convertir una señal del dominio del tiempo al dominio de la frecuencia. Su aplicación en el análisis de la voz permite identificar los componentes espectrales y determinar la energía concentrada en cada rango de frecuencia, facilitando el estudio de las características tonales y tímbricas.

## Brillo espectral (centroide espectral)
El brillo o centroide espectral es una medida que indica qué tan “aguda” o “brillante” suena una voz. Se calcula como la media ponderada de las frecuencias, donde las amplitudes de los componentes espectrales actúan como pesos. Valores altos corresponden a voces con mayor energía en frecuencias altas, lo cual se asocia con voces femeninas o con mayor tensión glótica.

## Intensidad o energía RMS
La intensidad refleja la energía promedio de la señal y se calcula a partir de la raíz cuadrática media (Root Mean Square, RMS). Permite evaluar el volumen o potencia de la voz y está relacionada con el esfuerzo fonatorio.

## Jitter y Shimmer
El jitter y el shimmer son medidas de estabilidad vocal:
Jitter: mide la variabilidad entre los periodos consecutivos de vibración de las cuerdas vocales (inestabilidad en la frecuencia).
Shimmer: mide la variabilidad en la amplitud entre ciclos consecutivos (inestabilidad en la intensidad).
Valores de jitter superiores al 1 % o de shimmer mayores al 3–5 % pueden indicar alteraciones en el control vocal o patologías laríngeas. Estas medidas son de gran importancia en el ámbito clínico para la evaluación de la calidad vocal.

## La diferencia de fonación entre generos  
Las diferencias entre las voces masculinas y femeninas se deben principalmente a las características anatómicas del aparato fonador. Los hombres suelen presentar frecuencias fundamentales más bajas y espectros con armónicos más densos, mientras que las mujeres presentan un brillo mayor y energía más concentrada en frecuencias altas. El análisis espectral permite visualizar estas diferencias y cuantificarlas objetivamente.

# Objetivos:
- Capturar y procesar señales de voz masculinas y femeninas.
- Aplicar la Transformada de Fourier como herramienta de análisis espectral de la
voz.
- Extraer parámetros característicos de la señal de voz: frecuencia fundamental,
frecuencia media, brillo, intensidad, jitter y shimmer.
- Comparar las diferencias principales entre señales de voz de hombres y mujeres
a partir de su análisis en frecuencia.
- Desarrollar conclusiones sobre el comportamiento espectral de la voz humana
en función del género. 

# Procedimiento y resultados: 
## PARTE A Adquisición de las señales de voz
Se Grabaron con un micrófono la misma frase corta "Ingenieria Biomedica diseñando salud, construllendo esperanza" (aproximadamente de 4 segundos) en 6
personas distintas: 3 hombres y 3 mujeres.


Guardamos cada archivo de voz en formato .wav con un nombre identificador
claro (ejemplo: CAMILA.wav, RAUL.wav).

Importamos las señales de voz en Python y graficarlas en el dominio del tiempo.
Calculamos la Transformada de Fourier de cada señal y graficamos su espectro de
magnitudes frecuenciales.

Identificar y reportar las siguientes características de cada señal en una tabla:
a. Frecuencia fundamental.
b. Frecuencia media.
c. Brillo.
d. Intensidad (energía)
```# Librerias usadas
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import pandas as pd
from scipy.signal import find_peaks, butter, filtfilt
#  Rutas de los audios
rutas = {
    "CHARLIE":"/CHARLIE.wav",
    "KEVIN":"/KEVIN.wav",
    "RAUL":"/RAUL.wav",
    "VALENTINA":"/VALENTINA.wav",
    "YULIANA":"/YULIANA.wav",
    "CAMILA":"/CAMILA.wav"
}
# Función para análisis
def analizar_voz(nombre, ruta):
    # Cargar señal
    señal, fs=librosa.load(ruta, sr=None)
    duracion=len(señal)/fs

    # Gráfica en dominio del tiempo
    plt.figure(figsize=(10, 3))
    librosa.display.waveshow(señal, sr=fs)
    plt.title(f"Onda temporal - {nombre}")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud")
    plt.show()
 # Transformada de Fourier
    fft = np.fft.fft(señal)
    freqs = np.fft.fftfreq(len(fft), 1/fs)
    magnitud = np.abs(fft)
    idx = np.where(freqs >= 0)

    plt.figure(figsize=(8, 3))
    plt.plot(freqs[idx], magnitud[idx])
    plt.title(f"Espectro de Frecuencia - {nombre}")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud")
    plt.show()

    # Frecuencia fundamental (F0)
    f0, _, _=librosa.pyin(señal, fmin=80, fmax=400)
    f0_mean=np.nanmean(f0)
    #  Brillo (centroide espectral)
    brillo=np.mean(librosa.feature.spectral_centroid(y=señal, sr=fs))
    # Intensidad (energía RMS)
    intensidad=np.mean(librosa.feature.rms(y=señal))

    return {
        "Nombre":nombre,
        "Frecuencia_muestreo":fs,
        "Duración_s":round(duracion, 2),
        "F0_Hz":round(f0_mean, 2),
        "Brillo_Hz":round(brillo, 2),
        "Intensidad_RMS":round(intensidad, 5)
    }
# Analizar todas las grabaciones
resultados = []
for nombre, ruta in rutas.items():
    print(f"Graficas {nombre}...")
    resultados.append(analizar_voz(nombre, ruta))

#  Tabla de resultados
tabla = pd.DataFrame(resultados)
print("\n Resultados de las señales ")
display(tabla)
```
Obteniendo asi las siguientes graficas: 
Primero de los hombres
## Hombre 1 (Charlie) 
<img width="458" height="325" alt="image" src="https://github.com/user-attachments/assets/9ef65583-1a3c-472f-96eb-cab5c47d1eef" />


##  Hombre 2 (Kevin)
<img width="443" height="315" alt="image" src="https://github.com/user-attachments/assets/f09a21be-83f1-4e0b-8116-3996220ea403" />


##  Hombre 3 (Raul)
<img width="439" height="318" alt="image" src="https://github.com/user-attachments/assets/20bbb246-c024-41a6-83c9-9f9136865a71" />
Despues la de las mujeres:

## Mujer 1 (Valentina)
<img width="443" height="311" alt="image" src="https://github.com/user-attachments/assets/2067a42e-b8f3-4c3f-a202-001526a7fe13" />



## Mujer 2 (Yuliana)
<img width="438" height="318" alt="image" src="https://github.com/user-attachments/assets/b239375b-3832-48c0-97ef-f2c0fe472aa9" />



## Mujer 3 (Camila)
<img width="440" height="316" alt="image" src="https://github.com/user-attachments/assets/cea9feda-57e2-4416-ad8c-8643ef11918c" />



## Tabla con los datos de las señales: 
<img width="567" height="209" alt="image" src="https://github.com/user-attachments/assets/00230032-4ccb-48a0-b991-58d94a0822da" />



## PARTE B – Medición de Jitter y Shimmer
Seleccione una de las grabaciones realizadas en la Parte A por cada género
(una voz de hombre(Hombre 3) y una de mujer (mujer 1).
Aplicamos un filtro pasa-banda en el rango de la voz (80–400 Hz para hombres, 150–500 Hz para mujeres) para eliminar ruido no deseado.
Medición del Jitter (variación en la frecuencia fundamental):
- Detectamos los periodos de vibración de la señal (usando cruces por cero
o picos sucesivos).
- Calcule los periodos Ti de la señal de voz.
- Obtenga el jitter absoluto, Calcule el jitter relativo (%)
  
Medición del Shimmer (variación en la amplitud):
- Detecte los picos de amplitud Ai en cada ciclo.
- Obtenga el shimmer absoluto: Calcule el shimmer relativo (%)
```
def medir_jitter_shimmer_pyin(y, fs):
    # Recortar silencio
    y, _=librosa.effects.trim(y, top_db=30)
    y=y / np.max(np.abs(y))

    # Estimar frecuencia fundamental (f0) y amplitud
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=80, fmax=400)
    f0 = f0[~np.isnan(f0)]  # quitar valores NaN
    if len(f0) < 2:
        return np.nan, np.nan

    # Calcular periodos
    T = 1 / f0

    # Jitter relativo (%)
    jitter_abs = np.mean(np.abs(np.diff(T)))
    jitter_rel = (jitter_abs / np.mean(T)) * 100

    # Shimmer relativo (%)
    frame_length = 2048
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    shimmer_abs = np.mean(np.abs(np.diff(rms)))
    shimmer_rel = (shimmer_abs / np.mean(rms)) * 100

    return jitter_rel, shimmer_rel

# Ejecuta en los elegidos
for nombre, (low, high) in {"RAUL": (80, 400), "VALENTINA": (150, 500)}.items():
    y, fs = librosa.load(f"/{nombre}.wav", sr=None)
    y_filtrada = aplicar_filtro(y, fs, low, high)
    jitter, shimmer = medir_jitter_shimmer_pyin(y_filtrada, fs)
    print(f"\nAnalizado {nombre}.wav:")
    print(f"  Jitter relativo:  {jitter:.2f} %")
    print(f"  Shimmer relativo: {shimmer:.2f} %")
```



## Resultado de el shimmer y Jitter 
<img width="230" height="124" alt="image" src="https://github.com/user-attachments/assets/03a62243-38cf-41ff-ae44-d9512db0bf36" />


## PARTE C – Comparación y conclusiones
Comparacion de los resultados obtenidos entre las voces masculinas y femeninas.  
### ¿Qué diferencias se observan en la frecuencia fundamental? 
-Al analizar los valores obtenidos, observamos que las voces masculinas (Charlie, Kevin y Raúl) tienen una frecuencia fundamental con un promedio entre 83 y 85 Hz, mientras que las voces femeninas (Valentina, Yuliana y Camila) se encuentran en un rango más alto, entre 101 y 110 Hz.
Esto evidencia una diferencia clara entre ambos grupos, ya que la frecuencia fundamental está directamente relacionada con el tono percibido de la voz: a mayor frecuencia, el tono es más agudo.
En este caso, las mujeres presentan una frecuencia fundamental más elevada debido a que sus cuerdas vocales son más cortas y delgadas, lo que genera vibraciones más rápidas. En cambio, los hombres tienen cuerdas vocales más largas y gruesas, por lo que las vibraciones son más lentas y el tono resultante es más grave.
Estas diferencias fisiológicas explican por qué las voces femeninas suenan más agudas y las masculinas más graves, y además concuerdan con los valores teóricos promedio que se manejan para cada género.

### ¿Qué otras diferencias notan en términos de brillo, media o intensidad? 
-En cuanto al brillo de las voces femeninas muestran valores más altos (entre 3350 y 4222 Hz) que las masculinas (entre 2695 y 3654 Hz). Esto significa que las voces de las mujeres poseen mayor presencia de componentes en altas frecuencias, lo que les da un timbre más claro, agudo y “brillante”.
Por el contrario, las voces masculinas tienden a concentrar más energía en las frecuencias bajas, lo que genera un sonido más opaco o profundo.
La frecuencia media también refleja este comportamiento: las mujeres tienen una mayor concentración de energía en frecuencias superiores, mientras que los hombres presentan un espectro más concentrado en las zonas graves.
Respecto a la intensidad (RMS), se nota que las voces masculinas presentan valores más altos (alrededor de 0.05) en comparación con las femeninas (entre 0.03 y 0.04). Esto indica que las voces de los hombres tienen mayor potencia acústica y energía promedio, lo que puede deberse tanto a la anatomía del aparato fonador como a la forma en que proyectan la voz durante la grabación.
Las voces femeninas son más agudas, brillantes y con menos intensidad, mientras que las masculinas son más graves, potentes y estables en frecuencia.


### -Redactar conclusiones sobre el comportamiento de la voz en hombres y mujeres a partir de los análisis realizados. 
-las voces femeninas se caracterizan por tener una frecuencia fundamental más alta, mayor brillo y menor intensidad, mientras que las voces masculinas presentan una frecuencia más baja, menor brillo y mayor energía.
Los valores de jitter y shimmer mostraron ligeras variaciones que, aunque están por encima del rango ideal, representan condiciones reales de grabación y producción vocal.
Este laboratorio permitió entender de manera práctica cómo las diferencias anatómicas y fisiológicas entre hombres y mujeres se reflejan directamente en las propiedades espectrales de la voz, y cómo el análisis digital puede utilizarse para evaluar y comparar su comportamiento desde un enfoque biomédico y técnico.


### -Importancia clínica del jitter y shimmer en el análisis de la voz.
-En el análisis de estabilidad vocal, se obtuvieron los siguientes resultados:

Raúl: Jitter relativo de 1.93 % y Shimmer relativo de 11.63 %.

Valentina: Jitter relativo de 2.72 % y Shimmer relativo de 13.14 %.

Estos valores son un poco más altos que los rangos típicos de una voz completamente estable (jitter < 1 %, shimmer < 5 %). Esto indica que existe cierta variabilidad en la frecuencia y la amplitud de la señal de voz, que puede deberse a factores como ruido ambiental, movimientos del hablante o incluso pequeñas irregularidades en la fonación.
El hecho de que la voz femenina tenga valores más altos puede relacionarse con su frecuencia fundamental más elevada, ya que una vibración más rápida de las cuerdas vocales puede generar una ligera inestabilidad natural.

Desde el punto de vista clínico, el jitter y el shimmer son parámetros muy importantes, ya que permiten evaluar la calidad y estabilidad de la voz. Un aumento significativo de estos valores puede indicar trastornos fonatorios, disfonías o fatiga vocal. Por eso, su análisis es muy útil en aplicaciones biomédicas, especialmente en la evaluación de la salud de las cuerdas vocales.
