from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_health_check_funcional():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["estado"] == "activo"
    assert "supervisor" in data["arquitecturas_soportadas"]

def test_listar_videos_corpus():
    response = client.get("/api/videos")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

def test_analizar_caja_negra_archivo_inexistente():
    response = client.post(
        "/api/analizar",
        json={
            "video_path": "videos/no_existe_este_archivo.srt",
            "architecture": "supervisor",
        },
    )
    assert response.status_code == 404

def test_analizar_end_to_end_agentic():
    response = client.post(
        "/api/analizar",
        json={
            "video_path": "videos/discurso_prueba.srt",
            "speaker": "Prueba Institucional",
            "architecture": "supervisor",
            "algorithm_mode": "heuristic",
            "speech_year": 2023,
            "output_dir": "results",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["architecture"] == "supervisor"
    assert "verdict" in body
    assert "opacity_index" in body["verdict"]
