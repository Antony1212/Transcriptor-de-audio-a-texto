# =============================================================
#  TRANSCRIPTOR DE AUDIOS CON DIARIZACIÓN
#  Para Spyder en Windows - RTX 5060 (CUDA 12.8)
# =============================================================
#
#  INSTRUCCIONES:
#  1. Cambia AUDIO_PATH con la ruta de tu archivo de audio
#  2. Pon tu token de Hugging Face en HF_TOKEN
#  3. Ejecuta el script completo (F5)
#
# =============================================================
 
import os
import subprocess
import time
import torch
import whisper
from pyannote.audio import Pipeline
from collections import Counter, defaultdict
from pyannote.core import Segment
 
# ─────────────────────────────────────────────
#  CONFIGURACIÓN — Edita solo esta sección
# ─────────────────────────────────────────────
 
AUDIO_PATH    = r"C:\Users\Antony\Downloads\vos.m4a" 
HF_TOKEN      = ""                         
WHISPER_MODEL = "medium"   # tiny | base | small | medium | large-v3
LANGUAGE      = "es"       # 'es' español | 'en' inglés | None = autodetectar
NUM_SPEAKERS  = None       # Ej: 2, 3, 4  |  None = autodetectar
 
# ─────────────────────────────────────────────
#  DETECTAR GPU
# ─────────────────────────────────────────────
 
if torch.cuda.is_available():
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ GPU detectada: {gpu_name}")
    print(f"✅ CUDA version: {torch.version.cuda}")
else:
    device = "cpu"
    print("⚠️  No se detectó GPU, usando CPU")
 
# ─────────────────────────────────────────────
#  FUNCIONES
# ─────────────────────────────────────────────
 
def convertir_a_wav(input_path):
    """Convierte el audio a WAV 16kHz mono."""
    output_path = input_path.rsplit(".", 1)[0] + "_converted.wav"
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        output_path
    ]
    subprocess.run(cmd, capture_output=True)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  → WAV generado: {output_path} ({size_mb:.1f} MB)")
    return output_path
 
 
def transcribir_audio(wav_path, model, language=None):
    """Transcribe el audio con Whisper."""
    print("  → Transcribiendo con Whisper...")
    result = model.transcribe(
        wav_path,
        language=language,
        verbose=False,
        word_timestamps=True,
        condition_on_previous_text=True,
        fp16=(device == "cuda")   # fp16 solo en GPU, mejora velocidad
    )
    print(f"  → Idioma detectado: {result.get('language', 'desconocido').upper()}")
    print(f"  → Segmentos encontrados: {len(result['segments'])}")
    return result
 



def diarizar_audio(wav_path, pipeline, num_speakers=None):
    """Identifica los turnos de cada hablante."""
    print("  → Identificando hablantes...")
    params = {}
    if num_speakers:
        params["num_speakers"] = num_speakers
    output = pipeline(wav_path, **params)
    
    # Extraer la anotación de diarización
    diarization = output.speaker_diarization
    
    hablantes = set()
    for _, _, speaker in diarization.itertracks(yield_label=True):
        hablantes.add(speaker)
    
    print(f"  → Hablantes detectados: {len(hablantes)} → {sorted(hablantes)}")
    return diarization


def asignar_hablante(inicio, fin, diarization):
    """Asigna el hablante que más tiempo habló en un intervalo."""
    segment = Segment(inicio, fin)
    conteo = Counter()
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        overlap = segment & turn
        if overlap:
            conteo[speaker] += overlap.duration
    return conteo.most_common(1)[0][0] if conteo else "DESCONOCIDO"
 
def fusionar(whisper_result, diarization):
    """Combina texto de Whisper con los hablantes de pyannote."""
    print("  → Fusionando resultados...")
    lineas = []
    hablante_anterior = None
    texto_acumulado   = ""
    inicio_acumulado  = None
 
    for seg in whisper_result["segments"]:
        inicio   = seg["start"]
        fin      = seg["end"]
        texto    = seg["text"].strip()
        hablante = asignar_hablante(inicio, fin, diarization)
 
        if hablante == hablante_anterior:
            texto_acumulado += " " + texto
        else:
            if hablante_anterior and texto_acumulado.strip():
                lineas.append({
                    "hablante": hablante_anterior,
                    "inicio":   inicio_acumulado,
                    "texto":    texto_acumulado.strip()
                })
            hablante_anterior = hablante
            texto_acumulado   = texto
            inicio_acumulado  = inicio
 
    if texto_acumulado.strip():
        lineas.append({
            "hablante": hablante_anterior,
            "inicio":   inicio_acumulado,
            "texto":    texto_acumulado.strip()
        })
    return lineas
 
 
def formatear_tiempo(segundos):
    """Convierte segundos a HH:MM:SS."""
    h = int(segundos // 3600)
    m = int((segundos % 3600) // 60)
    s = int(segundos % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
 
 
def guardar_transcripcion(lineas, ruta_salida):
    """Guarda la transcripción en un archivo .txt."""
    with open(ruta_salida, "w", encoding="utf-8") as f:
        for linea in lineas:
            tiempo = formatear_tiempo(linea['inicio'])
            f.write(f"[{tiempo}] [{linea['hablante']}]\n")
            f.write(f"{linea['texto']}\n\n")
    print(f"\n💾 Guardado en: {ruta_salida}")
 
 
def mostrar_estadisticas(lineas):
    """Muestra estadísticas por hablante."""
    stats = defaultdict(lambda: {"palabras": 0, "turnos": 0})
    for linea in lineas:
        h = linea["hablante"]
        stats[h]["palabras"] += len(linea["texto"].split())
        stats[h]["turnos"]   += 1
 
    total_palabras = sum(s["palabras"] for s in stats.values())
    print("\n📊 ESTADÍSTICAS POR HABLANTE")
    print("─" * 45)
    print(f"{'Hablante':<15} {'Palabras':>10} {'%':>8} {'Turnos':>8}")
    print("─" * 45)
    for hablante, s in sorted(stats.items()):
        pct = (s['palabras'] / total_palabras * 100) if total_palabras > 0 else 0
        print(f"{hablante:<15} {s['palabras']:>10} {pct:>7.1f}% {s['turnos']:>8}")
    print("─" * 45)
    print(f"{'TOTAL':<15} {total_palabras:>10} {'100%':>8}")
 
 
# ─────────────────────────────────────────────
#  VALIDACIONES
# ─────────────────────────────────────────────
 
if not os.path.exists(AUDIO_PATH):
    raise FileNotFoundError(f"No se encontró el archivo: {AUDIO_PATH}")
 
if HF_TOKEN == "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":
    raise ValueError("Debes reemplazar HF_TOKEN con tu token real de Hugging Face")
 
# ─────────────────────────────────────────────
#  PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
 
print("=" * 55)
print("  🎙️  TRANSCRIPTOR DE AUDIOS CON DIARIZACIÓN")
print("=" * 55)
print(f"\n📂 Archivo    : {AUDIO_PATH}")
print(f"🤖 Modelo     : Whisper {WHISPER_MODEL}")
print(f"🌐 Idioma     : {LANGUAGE or 'autodetectar'}")
print(f"🖥️  Dispositivo: {device.upper()}")
 
t_inicio = time.time()
 
# PASO 1: Convertir audio
print("\n[1/4] Preprocesando audio...")
wav_path = convertir_a_wav(AUDIO_PATH)
 
# PASO 2: Cargar modelos
print("\n[2/4] Cargando modelos...")
print("  → Cargando Whisper...")
whisper_model = whisper.load_model(WHISPER_MODEL, device=device)
print("  → Whisper listo")
 
print("  → Cargando pipeline de diarización...")
diarization_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HF_TOKEN
)
diarization_pipeline = diarization_pipeline.to(torch.device(device))
print("  → Diarización lista")
 
# PASO 3: Transcribir
print("\n[3/4] Transcribiendo...")
whisper_result = transcribir_audio(wav_path, whisper_model, LANGUAGE)
 
# PASO 4: Diarizar y fusionar
print("\n[4/4] Identificando hablantes y fusionando...")
diarization = diarizar_audio(wav_path, diarization_pipeline, NUM_SPEAKERS)
lineas = fusionar(whisper_result, diarization)
 
# Guardar resultado
nombre_salida = AUDIO_PATH.rsplit(".", 1)[0] + "_transcripcion.txt"
guardar_transcripcion(lineas, nombre_salida)
 
# Estadísticas
mostrar_estadisticas(lineas)
 
t_total = time.time() - t_inicio
print(f"\n⏱️  Tiempo total: {t_total/60:.1f} minutos")
print("=" * 55)
 
# Vista previa
print("\n📄 VISTA PREVIA (primeras 10 intervenciones):")
print("-" * 55)
for linea in lineas[:10]:
    tiempo = formatear_tiempo(linea['inicio'])
    texto  = linea['texto'][:100] + ('...' if len(linea['texto']) > 100 else '')
    print(f"[{tiempo}] [{linea['hablante']}]")
    print(f"  {texto}")
    print()
 
print(f"\n✅ Transcripción completa guardada en:\n   {nombre_salida}")