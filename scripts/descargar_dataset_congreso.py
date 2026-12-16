from __future__ import annotations

import csv
import io
import re
import ssl
from pathlib import Path
from urllib.request import Request, urlopen

from pdfminer.high_level import extract_text

CATALOGO_CONGRESO = [
    {
        "id": "ppk_2016_07_28_asuncion",
        "speaker": "Pedro Pablo Kuczynski",
        "year": 2016,
        "fecha": "2016-07-28",
        "evento": "Mensaje de asunción de mando ante el Congreso",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2001-2020/files/mensaje-2016-ppk.pdf",
    },
    {
        "id": "ppk_2017_02_12_odebrecht",
        "speaker": "Pedro Pablo Kuczynski",
        "year": 2017,
        "fecha": "2017-02-12",
        "evento": "Mensaje a la Nación sobre caso Odebrecht y corrupción",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2001-2020/files/2001-2020/mensaje-2017-02-12_ppk_-_mensaje_a_la_nacion.pdf",
    },
    {
        "id": "ppk_2017_12_21_vacancia_1",
        "speaker": "Pedro Pablo Kuczynski",
        "year": 2017,
        "fecha": "2017-12-21",
        "evento": "Mensaje a la Nación ante primera moción de vacancia",
        "formato": "youtube",
        "url": "https://youtube.com",
    },
    {
        "id": "ppk_2018_03_15_vacancia_2",
        "speaker": "Pedro Pablo Kuczynski",
        "year": 2018,
        "fecha": "2018-03-15",
        "evento": "Sesión de admisión de segunda moción de vacancia presidencial",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2001-2020/files/2001-2020/mensaje-2018_mocion_de_vacancia_ppk_2018-03-15.pdf",
    },
    {
        "id": "ppk_2018_03_21_renuncia",
        "speaker": "Pedro Pablo Kuczynski",
        "year": 2018,
        "fecha": "2018-03-21",
        "evento": "Mensaje a la Nación y renuncia a la Presidencia",
        "formato": "youtube",
        "url": "https://youtube.com",
    },
    {
        "id": "vizcarra_2018_07_28_fiestas_patrias",
        "speaker": "Martín Vizcarra",
        "year": 2018,
        "fecha": "2018-07-28",
        "evento": "Mensaje a la Nación por Fiestas Patrias y referéndum",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2001-2020/files/mensaje-2018-4.pdf",
    },
    {
        "id": "vizcarra_2019_09_30_disolucion",
        "speaker": "Martín Vizcarra",
        "year": 2019,
        "fecha": "2019-09-30",
        "evento": "Mensaje a la Nación (Disolución Constitucional del Congreso)",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2001-2020/mensaje-2019-09-30_mart%C3%ADn_vizcarra.pdf",
    },
    {
        "id": "vizcarra_2020_07_28_covid_fiestas_patrias",
        "speaker": "Martín Vizcarra",
        "year": 2020,
        "fecha": "2020-07-28",
        "evento": "Mensaje a la Nación por Fiestas Patrias y pandemia COVID-19",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2001-2020/mensaje-2020-07-28_mart%C3%ADn_vizcarra.pdf",
    },
    {
        "id": "vizcarra_2020_11_09_vacancia_despedida",
        "speaker": "Martín Vizcarra",
        "year": 2020,
        "fecha": "2020-11-09",
        "evento": "Mensaje a la Nación tras segunda vacancia y despedida",
        "formato": "youtube",
        "url": "https://youtube.com",
    },
    {
        "id": "sagasti_2020_11_17_asuncion",
        "speaker": "Francisco Sagasti",
        "year": 2020,
        "fecha": "2020-11-17",
        "evento": "Discurso de asunción de mando ante el Congreso",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2021-2040/sagasti_2_2020-11-17.pdf",
    },
    {
        "id": "castillo_2021_07_28_asuncion",
        "speaker": "Pedro Castillo",
        "year": 2021,
        "fecha": "2021-07-28",
        "evento": "Discurso de asunción de mando ante el Congreso",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2021-2040/castillo_1_2021-07-28.pdf",
    },
    {
        "id": "castillo_2022_03_15_mensaje_congreso",
        "speaker": "Pedro Castillo",
        "year": 2022,
        "fecha": "2022-03-15",
        "evento": "Mensaje ante el Pleno del Congreso por 2 años de pandemia",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2021-2040/castillo_2_2022-03-15.pdf",
    },
    {
        "id": "castillo_2022_07_28_fiestas_patrias",
        "speaker": "Pedro Castillo",
        "year": 2022,
        "fecha": "2022-07-28",
        "evento": "Mensaje a la Nación por Fiestas Patrias ante el Congreso",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2021-2040/castillo_3_2022-07-28.pdf",
    },
    {
        "id": "castillo_2022_12_07_disolucion_congreso",
        "speaker": "Pedro Castillo",
        "year": 2022,
        "fecha": "2022-12-07",
        "evento": "Mensaje a la Nación (Disolución temporal del Congreso)",
        "formato": "pdf",
        "url": "https://www3.congreso.gob.pe/Docs/participacion/museo/congreso/files/mensajes/2021-2040/castillo_4_2022-12-07.pdf",
    },
    {
        "id": "boluarte_2025_07_28_fiestas_patrias",
        "speaker": "Dina Boluarte",
        "year": 2025,
        "fecha": "2025-07-28",
        "evento": "Mensaje a la Nación por Fiestas Patrias ante el Congreso",
        "formato": "pdf",
        "url": "https://lpderecho.pe",
    },
]

OUT_DIR = Path("datasets/congreso_presidentes")


def _fetch_bytes(url: str) -> bytes:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (Academic-Audit-UPAO)"})
    with urlopen(req, timeout=30, context=ctx) as resp:
        return resp.read()


def _extraer_youtube_segmentos(url: str) -> list[str]:
    from youtube_transcript_api import YouTubeTranscriptApi

    video_id = url.split("v=")[1].split("&")[0]
    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id, languages=["es", "es-419", "es-PE"])
    bloques, actual = [], []
    for entry in fetched:
        texto = entry.text if hasattr(entry, "text") else entry["text"]
        actual.append(texto.strip())
        if len(" ".join(actual).split()) >= 22:
            bloques.append(re.sub(r"\s+", " ", " ".join(actual)).strip())
            actual = []
    if actual:
        bloques.append(re.sub(r"\s+", " ", " ".join(actual)).strip())
    return bloques


def _limpiar_y_segmentar(raw_text: str) -> list[str]:
    texto = re.sub(r"\r\n?", "\n", raw_text)
    texto = re.sub(r"-\n([a-záéíóúñ])", r"\1", texto)
    parrafos = []
    for bloque in re.split(r"\n{2,}", texto):
        limpio = re.sub(r"\s+", " ", bloque).strip()
        if len(limpio.split()) < 14:
            continue
        if re.match(r"^(Page \d+|Página \d+|El señor PRESIDENTE|El RELATOR)", limpio):
            continue
        parrafos.append(limpio)
    return parrafos


def _escribir_srt(segmentos: list[str], ruta_srt: Path) -> None:
    lineas = []
    for idx, seg in enumerate(segmentos, start=1):
        ini, fin = (idx - 1) * 12, idx * 12
        h1, m1, s1 = ini // 3600, (ini % 3600) // 60, ini % 60
        h2, m2, s2 = fin // 3600, (fin % 3600) // 60, fin % 60
        lineas.append(f"{idx}\n{h1:02d}:{m1:02d}:{s1:02d},000 --> {h2:02d}:{m2:02d}:{s2:02d},000\n{seg}\n")
    ruta_srt.write_text("\n".join(lineas), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalogo_out = []
    for doc in CATALOGO_CONGRESO:
        try:
            if doc["formato"] == "youtube":
                segmentos = _extraer_youtube_segmentos(doc["url"])
            else:
                data = _fetch_bytes(doc["url"])
                texto_crudo = extract_text(io.BytesIO(data))
                segmentos = _limpiar_y_segmentar(texto_crudo)

            if len(segmentos) >= 5:
                ruta_srt = OUT_DIR / f"{doc['id']}.srt"
                _escribir_srt(segmentos, ruta_srt)
                catalogo_out.append({
                    "id": doc["id"],
                    "speaker": doc["speaker"],
                    "year": doc["year"],
                    "fecha": doc["fecha"],
                    "evento": doc["evento"],
                    "segmentos": len(segmentos),
                    "archivo_srt": str(ruta_srt).replace("\\", "/"),
                    "url": doc["url"],
                })
                print(f"[OK] {doc['speaker']} ({doc['fecha']}): {len(segmentos)} segs")
            else:
                print(f"[AVISO] {doc['id']}: solo {len(segmentos)} segmentos extraídos.")
        except Exception as exc:
            print(f"[ERROR] {doc['id']}: {exc}")

    csv_path = OUT_DIR / "catalogo_discursos_congreso.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "speaker", "year", "fecha", "evento", "segmentos", "archivo_srt", "url"],
        )
        writer.writeheader()
        writer.writerows(catalogo_out)
    print(f"\nCatálogo completo guardado en: {csv_path} ({len(catalogo_out)} discursos oficiales)")


if __name__ == "__main__":
    main()

