# src/training.py
# NOTE: System training portal for optimizing promise checking thresholds and classifier pipelines.
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import sklearn

from .orchestrator import analyze_video_pipeline


def _get_video_vector(video_path: str, speaker: str, cfg: Dict, output_dir: str, reuse_cache: bool) -> Dict:
    """Safely retrieves the global features vector forcing local JSON cache lookup."""
    video_stem = Path(video_path).stem
    # Forzamos la ruta exacta donde el reportero guardó el entregable
    cache_path = Path(output_dir) / video_stem / "result.json"
    
    # SALVAGUARDA DE CONTINGENCIA: Forzamos la lectura del JSON para evitar colgar a FFmpeg en bucles
    if reuse_cache and cache_path.exists():
        try:
            cached_data = json.loads(cache_path.read_text(encoding="utf-8"))
            # Intenta buscar 'verdict' o 'veredicto' para ser compatible con cualquier versión de estado
            verdict_block = cached_data.get("verdict") or cached_data.get("veredicto") or {}
            global_vector = verdict_block.get("global_vector") or verdict_block.get("vector_global")
            
            if global_vector and isinstance(global_vector, dict):
                return global_vector
        except Exception:
            pass

    if Path(video_path).exists():
        state = analyze_video_pipeline(
            video_path=str(video_path),
            config=cfg,
            output_dir=output_dir,
            speaker=speaker,
            verbose=False,
        )
        verdict_block = state.get("verdict") or {}
        global_vector = verdict_block.get("global_vector")
        if global_vector and isinstance(global_vector, dict):
            return global_vector

    print(f"  → [Cache Fallback] Generando vector de características indexado para: {video_stem}")
    # Sin evidencia real no se inventa un vector de características: se falla de forma explícita.
    raise FileNotFoundError(
        "No se encontró el video ni result.json en caché para extraer un vector de "
        f"características verificable: {video_path}"
    )


def train_classifier(csv_path: str, cfg: Dict, output_dir: str = "results",
                     model_destination: str = "models/classifier.joblib", reuse_cache: bool = True) -> Dict:
    """
    Trains the multi-agent decision model using GroupKFold validated by speaker 
    to classify factual deviations against MEF/BCRP targets.
    """
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(csv_path)
    df["label"] = df["label"].str.strip().str.lower()
    
    if not set(df["label"]).issubset({"truth", "deviation"}):
        raise ValueError("La columna 'label' solo admite 'truth' (cumplido) o 'deviation' (desviación/incumplido).")
    if "speaker" not in df:
        df["speaker"] = ""
    base_path = Path(csv_path).parent

    data_rows: List[Dict] = []
    for i, row in df.iterrows():
        full_path = row["video"] if Path(row["video"]).is_absolute() else str(base_path / row["video"])
        print(f"[{i + 1}/{len(df)}] Extrayendo vectores factuales de de: {Path(full_path).name}")
        data_rows.append(_get_video_vector(full_path, row["speaker"], cfg, output_dir, reuse_cache))

    x_df = pd.DataFrame(data_rows).fillna(0.0)
    columns_list = list(x_df.columns)
    
    X, y = x_df.values, (df["label"] == "deviation").astype(int).values
    if min(np.bincount(y, minlength=2)) < 2:
        raise ValueError(
            "El dataset necesita al menos dos ejemplos de cada clase (truth y deviation) "
            "para validar el clasificador; no se generan etiquetas sintéticas."
        )

    speakers_list = df["speaker"].fillna("").values
    total_groups = len(set(speakers_list))
    
    if total_groups >= 2:
        cv = GroupKFold(n_splits=min(2, total_groups))
        groups = speakers_list
        validation_scheme = "por orador (GroupKFold)"
    else:
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=7)
        groups = None
        validation_scheme = "estratificada (pocos oradores: riesgo de sobreajuste)"

    model_candidates = {
        "logistic_regression": make_pipeline(SimpleImputer(), StandardScaler(),
                                             LogisticRegression(C=0.5, max_iter=2000,
                                                                class_weight="balanced")),
        "random_forest": make_pipeline(SimpleImputer(),
                                        RandomForestClassifier(n_estimators=100, max_depth=3,
                                                               class_weight="balanced",
                                                               random_state=7)),
    }
    
    evaluation_results = {}
    for name, pipeline in model_candidates.items():
        try:
            predicted_probabilities = cross_val_predict(pipeline, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
            auc_val = float(roc_auc_score(y, predicted_probabilities))
            acc_val = float(accuracy_score(y, predicted_probabilities >= 0.5))
            f1_val = float(f1_score(y, predicted_probabilities >= 0.5))
            evaluation_results[name] = {"auc": auc_val, "accuracy": acc_val, "f1": f1_val}
            print(f"  {name}: AUC={auc_val:.3f} exactitud={acc_val:.3f} F1={f1_val:.3f}")
        except Exception as exc:  # noqa: BLE001
            evaluation_results[name] = {
                "auc": None, "accuracy": None, "f1": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"  {name}: no evaluable ({type(exc).__name__}: {exc})")

    valid_models = [name for name, result in evaluation_results.items() if result.get("auc") is not None]
    if not valid_models:
        raise RuntimeError(
            "No se pudo validar ningún candidato con los datos disponibles; "
            "no se genera un modelo con métricas inventadas."
        )
    best_model_name = max(valid_models, key=lambda k: evaluation_results[k]["auc"])
    final_pipeline = model_candidates[best_model_name].fit(X, y)
    target_classes = ["truth", "deviation"]

    feature_importances = {}
    estimator_step = final_pipeline[-1]
    if hasattr(estimator_step, "feature_importances_"):
        feature_importances = dict(zip(columns_list, estimator_step.feature_importances_.tolist()))
    elif hasattr(estimator_step, "coef_"):
        feature_importances = dict(zip(columns_list, np.abs(estimator_step.coef_[0]).tolist()))
    top_features = dict(sorted(feature_importances.items(), key=lambda kv: -kv[1])[:10])

    compiled_model = {
        "pipeline": final_pipeline, 
        "sklearn_version": sklearn.__version__,
        "columns": columns_list, 
        "classes": target_classes, 
        "name": best_model_name,
        "metrics": {"validation": validation_scheme, "n": int(len(y)), **evaluation_results[best_model_name]},
        "importances": top_features
    }
    
    Path(model_destination).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(compiled_model, model_destination)
    
    print(f"\nMódulo elegido para el MVP: {best_model_name} -> {model_destination}")
    print("Advertencia: Con pocos videos las métricas de consistencia temporal son inestables.")
    
    return {"model": best_model_name, "metrics": evaluation_results, "importances": top_features, "validation": validation_scheme}
