from __future__ import annotations

import argparse
import array
import csv
import json
import os
import sys
import threading
import time
import unicodedata
import uuid
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import oracledb


def load_dotenv() -> None:
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as env_file:
        for line in env_file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, value = stripped.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


load_dotenv()

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

USERNAME = os.environ.get("ORACLE_USER")
PASSWORD = os.environ.get("ORACLE_PASSWORD")
DSN = os.environ.get("ORACLE_DSN")
CSV_FILE_NAME = os.environ.get(
    "PRODUCT_SALES_CSV", "ventas_productos_realistas_1200.csv")
CSV_PATH = os.path.join(os.path.dirname(__file__), CSV_FILE_NAME)


def load_csv_records() -> list[dict[str, str]]:
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as csv_file:
        return list(csv.DictReader(csv_file))


CSV_RECORDS = load_csv_records()
CSV_PRODUCT_COUNT = len({row["sku"] for row in CSV_RECORDS})
CSV_SALES_COUNT = len(CSV_RECORDS)
APP_VERSION = "2026-07-17-vector-demo-v2"


def resolve_model_name(value: str) -> str:
    local_path = os.path.join(os.path.dirname(__file__), value)
    return local_path if os.path.exists(local_path) else value


LOCAL_MODEL_NAME = os.path.join(os.path.dirname(__file__), "modelo_local")
MODEL_NAME = resolve_model_name(os.environ.get("EMBEDDING_MODEL", LOCAL_MODEL_NAME))
FALLBACK_MODEL_NAME = resolve_model_name(
    os.environ.get("EMBEDDING_FALLBACK_MODEL", LOCAL_MODEL_NAME))
EMBEDDING_LOCAL_FILES_ONLY = os.environ.get(
    "EMBEDDING_LOCAL_FILES_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}
EMBEDDING_DIMS = 384
EMBEDDING_VECTOR_TYPE = "int8"
TABLE_NAME = "PRODUCTS"
SALES_TABLE_NAME = "PRODUCT_SALES"
INVENTORY_TARGET = CSV_PRODUCT_COUNT
SALES_TARGET = CSV_SALES_COUNT
INSTALL_TARGET = INVENTORY_TARGET + SALES_TARGET
INSTALL_STATUS_LOCK = threading.Lock()
INSTALL_STATUS: dict[str, Any] = {
    "ok": True,
    "job_id": None,
    "status": "idle",
    "step": "idle",
    "embeddings_generated": 0,
    "rows_inserted": 0,
    "target_count": INSTALL_TARGET,
    "message": "No install job has run.",
}


# Controlled vocabulary used to enrich short product text before embedding.
# Keep these terms domain-specific: generic words make unrelated products look
# artificially close in vector space.

CATEGORY_SEARCH_TERMS = {
    "abarrotes": [
        "despensa", "supermercado", "tienda", "comida", "alimento",
        "producto basico", "hogar", "consumo diario",
    ],
    "belleza y cuidado personal": [
        "cuidado personal", "higiene", "belleza", "rutina diaria",
        "aseo", "cosmetico", "producto personal",
    ],
    "deportes": [
        "ejercicio", "entrenamiento", "actividad fisica", "deporte",
        "fitness", "aire libre", "equipo deportivo",
    ],
    "electronicos": [
        "tecnologia", "dispositivo", "gadgets", "computo",
        "escuela", "trabajo", "entretenimiento", "clases",
    ],
    "electrã³nicos": [
        "tecnologia", "dispositivo", "gadgets", "computo",
        "escuela", "trabajo", "entretenimiento", "clases",
    ],
    "hogar": [
        "casa", "decoracion", "muebles", "cocina", "limpieza",
        "home office", "organizacion", "uso domestico",
    ],
    "juguetes y bebe": [
        "ninos", "infantil", "bebe", "juego", "regalo",
        "familia", "aprendizaje", "entretenimiento infantil",
    ],
    "juguetes y bebã©": [
        "ninos", "infantil", "bebe", "juego", "regalo",
        "familia", "aprendizaje", "entretenimiento infantil",
    ],
    "ropa y calzado": [
        "vestimenta", "moda", "ropa", "calzado", "accesorio",
        "uso diario", "outfit", "comodidad",
    ],
}

SUBCATEGORY_SEARCH_TERMS = {
    "accesorios": ["complemento", "periferico", "pieza adicional", "uso diario"],
    "bebe": ["bebe", "infantil", "cuidado de bebe", "familia"],
    "cabello": ["pelo", "tratamiento capilar", "hidratacion", "cuidado del cabello"],
    "chamarras": ["chaqueta", "abrigo", "frio", "lluvia", "ropa exterior"],
    "ciclismo": ["bicicleta", "bike", "rodada", "guantes para bici"],
    "cocina": ["preparar comida", "electrodomestico", "utensilio", "casa"],
    "cuidado facial": ["cara", "piel", "skincare", "limpieza facial"],
    "decoracion": ["decoracion", "cojines", "sala", "recamara", "ambiente del hogar"],
    "fitness": ["pesas", "mancuernas", "gimnasio", "fuerza", "entrenar en casa"],
    "futbol": ["balon", "cancha", "partido", "equipo deportivo"],
    "higiene": ["limpieza personal", "desodorante", "proteccion", "uso diario"],
    "juguetes didã¡cticos": ["didactico", "aprendizaje", "rompecabezas", "educativo"],
    "maquillaje": ["cosmetico", "base", "rostro", "acabado natural"],
    "montables": ["scooter", "patin", "juego exterior", "ninos"],
    "muebles": ["escritorio", "mesa", "home office", "oficina en casa"],
    "outdoor": ["campamento", "senderismo", "emergencias", "aire libre", "excursion"],
    "pc": ["computadora", "gaming", "juegos", "gabinete", "equipo de computo"],
    "smartphone": ["telefono", "celular", "llamadas", "mensajeria", "redes sociales"],
    "tablet": ["tableta", "clases", "lectura", "escuela", "entretenimiento", "estudiar"],
}


def normalized_lookup(value: str) -> str:
    # Normalize accents and common mojibake so CSV labels match the lookup maps.
    clean = value.strip().lower()
    try:
        clean = clean.encode("latin1").decode("utf-8")
    except UnicodeError:
        pass
    replacements = {
        "ã¡": "a",
        "ã©": "e",
        "ã­": "i",
        "ã³": "o",
        "ãº": "u",
        "ã±": "n",
        "ã¼": "u",
    }
    for source, target in replacements.items():
        clean = clean.replace(source, target)
    clean = unicodedata.normalize("NFKD", clean)
    return "".join(character for character in clean if not unicodedata.combining(character))


def search_terms_for(category: str, subcategory: str, product_name: str, description: str) -> list[str]:
    # Combine category intent, subcategory intent, and product-specific synonyms.
    terms: list[str] = []
    for source in (
        CATEGORY_SEARCH_TERMS.get(normalized_lookup(category), []),
        SUBCATEGORY_SEARCH_TERMS.get(normalized_lookup(subcategory), []),
    ):
        terms.extend(source)

    combined = f"{product_name} {description}".lower()
    keyword_terms = {
        "tablet": ["clases en linea", "leer libros", "ver videos", "escuela"],
        "tableta": ["tablet", "clases en linea", "lectura", "escuela"],
        "clase": ["tablet", "tableta", "escuela", "estudiar", "lectura", "clases en linea"],
        "clases": ["tablet", "tableta", "escuela", "estudiar", "lectura", "clases en linea"],
        "escuela": ["tablet", "tableta", "clases", "estudiar", "lectura"],
        "estudiar": ["tablet", "tableta", "clases", "escuela", "lectura"],
        "lectura": ["tablet", "tableta", "leer libros", "escuela", "entretenimiento"],
        "leer": ["tablet", "tableta", "lectura", "libros", "escuela"],
        "linterna": ["luz portatil", "apagones", "camping", "emergencia"],
        "mancuerna": ["pesas", "ejercicio de fuerza", "gimnasio en casa", "dumbbells", "home workout"],
        "mancuernas": ["pesas", "ejercicio de fuerza", "gimnasio en casa", "dumbbells", "home workout"],
        "entrenamiento": ["mancuernas", "pesas", "ejercicio", "fitness", "fuerza", "gimnasio en casa", "training", "workout", "home gym"],
        "entrenar": ["mancuernas", "pesas", "ejercicio", "fitness", "fuerza", "gimnasio en casa", "training", "workout"],
        "ejercicio": ["mancuernas", "pesas", "entrenamiento", "fitness", "fuerza", "gimnasio en casa", "exercise", "workout"],
        "fitness": ["mancuernas", "pesas", "entrenamiento", "ejercicio de fuerza", "gimnasio en casa", "workout"],
        "gimnasio": ["mancuernas", "pesas", "entrenamiento", "fitness", "fuerza", "home gym"],
        "pesas": ["mancuernas", "entrenamiento", "ejercicio de fuerza", "fitness", "weights", "dumbbells"],
        "cojin": ["cojin decorativo", "sillon", "sala", "comodidad"],
        "desodorante": ["antitranspirante", "sudor", "olor corporal", "higiene diaria"],
        "leche": ["lacteo", "desayuno", "bebida", "abarrotes"],
        "frijol": ["despensa", "comida mexicana", "legumbre", "abarrotes"],
        "mayonesa": ["aderezo", "sandwich", "cocina", "despensa"],
    }
    for keyword, keyword_values in keyword_terms.items():
        if keyword in combined:
            terms.extend(keyword_values)

    deduped = []
    seen = set()
    for term in terms:
        clean = term.strip()
        if clean and clean not in seen:
            deduped.append(clean)
            seen.add(clean)
    return deduped


def semantic_query_text(query: str) -> str:
    # Use the same enrichment strategy for user queries and stored rows.
    # Literal search intentionally bypasses this function.
    terms = search_terms_for("", "", query, query)
    if not terms:
        return query
    return (
        f"Consulta de busqueda: {query}. "
        f"Terminos relacionados en espanol: {', '.join(terms)}. "
        f"Intencion: encontrar productos por significado, uso, necesidad y sinonimos."
    )


def parse_csv_number(value: str) -> float:
    return float(value.replace(",", "").strip())


def parse_csv_sale_date(value: str) -> str:
    return datetime.strptime(value.strip(), "%d/%m/%y").date().isoformat()


def product_description_from_csv(row: dict[str, str]) -> str:
    return (
        f"{row['descripcion']}. Categoria: {row['categoria']}. "
        f"Subcategoria: {row['subcategoria']}."
    )


def product_embedding_text_from_csv(row: dict[str, str]) -> str:
    # The embedding source is richer than the UI description. It includes search
    # intent and synonyms so semantic search can match meaning, not only wording.
    terms = search_terms_for(
        row["categoria"],
        row["subcategoria"],
        row["producto"],
        row["descripcion"],
    )
    return (
        f"Producto: {row['producto']}. "
        f"SKU: {row['sku']}. "
        f"Categoria principal: {row['categoria']}. "
        f"Subcategoria especifica: {row['subcategoria']}. "
        f"Descripcion del producto: {row['descripcion']}. "
        f"Consultas relacionadas en espanol: {', '.join(terms)}. "
        f"Intencion de busqueda: encontrar {row['producto']} por uso, necesidad, categoria, sinonimos y contexto de compra."
    )


def build_inventory_parts() -> list[dict[str, Any]]:
    # The CSV contains sales rows; PRODUCTS stores one catalog row per SKU.
    products_by_sku: dict[str, dict[str, Any]] = {}
    for row in CSV_RECORDS:
        sku = row["sku"].strip()
        if sku in products_by_sku:
            continue
        products_by_sku[sku] = {
            "part_number": sku,
            "name": row["producto"].strip(),
            "category": row["categoria"].strip(),
            "description": product_description_from_csv(row),
            "embedding_source": product_embedding_text_from_csv(row),
            "unit_price": parse_csv_number(row["precio_unitario"]),
        }
    return list(products_by_sku.values())


def build_sales_rows(products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Each sale receives its own semantic context so Oracle can search commercial
    # situations, not only product names.
    rows = []
    for index, row in enumerate(CSV_RECORDS):
        product_name = row["producto"].strip()
        category = row["categoria"].strip()
        subcategory = row["subcategoria"].strip()
        description = row["descripcion"].strip()
        related_terms = search_terms_for(category, subcategory, product_name, description)
        quantity = int(parse_csv_number(row["cantidad_vendida"]))
        unit_price = parse_csv_number(row["precio_unitario"])
        sale_total = parse_csv_number(row["total_venta"])
        sale_date = parse_csv_sale_date(row["fecha_de_venta"])
        context = (
            f"Venta de {product_name}. Descripcion: {description}. "
            f"Categoria: {category}. Subcategoria: {subcategory}. "
            f"Terminos relacionados: {', '.join(related_terms)}. "
            f"SKU: {row['sku'].strip()}. Cantidad vendida: {quantity}. "
            f"Precio unitario: {unit_price}. Total de venta: {sale_total}. "
            f"Fecha de venta: {sale_date}."
        )
        rows.append(
            {
                "sale_code": f"CSV-{index + 1:05d}",
                "part_number": row["sku"].strip(),
                "sale_date": sale_date,
                "store_location": CSV_FILE_NAME,
                "customer_segment": category,
                "channel": "csv",
                "occasion": subcategory,
                "quantity": quantity,
                "unit_price": unit_price,
                "sale_total": sale_total,
                "customer_note": description,
                "sale_context": context,
            }
        )
    return rows


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Busqueda de Productos con Vectores</title>
  <script crossorigin src="https://unpkg.com/react@18/umd/react.development.js"></script>
  <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.development.js"></script>
  <script crossorigin src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
  <style>
    :root {
      color-scheme: light;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f6f7f9;
      color: #172026;
    }
    * { box-sizing: border-box; }
    body { margin: 0; }
    button, input, select { font: inherit; }
    button { cursor: pointer; }
    button:disabled { cursor: wait; opacity: .65; }
    .shell { max-width: 1160px; margin: 0 auto; padding: 28px 18px 44px; }
    .topbar { display: flex; justify-content: space-between; gap: 16px; align-items: end; margin-bottom: 16px; }
    h1 { margin: 0; font-size: clamp(28px, 4vw, 42px); letter-spacing: 0; }
    h2 { margin: 0 0 12px; font-size: 22px; letter-spacing: 0; }
    h3 { margin: 0; font-size: 16px; letter-spacing: 0; }
    .meta { margin: 6px 0 0; color: #52616b; }
    .pill { display: inline-flex; align-items: center; gap: 6px; border: 1px solid #cfd7df; border-radius: 999px; padding: 6px 10px; background: white; color: #33424c; font-size: 13px; }
    .tabs { display: flex; gap: 8px; border-bottom: 1px solid #d7dee5; margin-bottom: 20px; overflow-x: auto; }
    .tab {
      border: 0; border-bottom: 3px solid transparent; background: transparent; padding: 12px 10px 10px;
      color: #52616b;
    }
    .tab.active { border-color: #125e54; color: #172026; font-weight: 750; }
    .panel { margin-top: 18px; }
    .search { display: grid; grid-template-columns: 1fr 96px 120px; gap: 10px; margin: 0 0 16px; }
    .search input, .search select, .input {
      border: 1px solid #cfd7df; border-radius: 8px; padding: 12px 14px; background: white; min-width: 0;
    }
    .primary {
      border: 0; border-radius: 8px; padding: 12px 14px; background: #125e54; color: white;
    }
    .secondary {
      border: 1px solid #b8c4ce; border-radius: 8px; padding: 12px 14px; background: white; color: #172026;
    }
    .danger {
      border: 1px solid #c5564a; border-radius: 8px; padding: 12px 14px; background: #fff7f5; color: #922b21;
    }
    .status { min-height: 24px; color: #52616b; margin-bottom: 14px; }
    .notice {
      display: flex; justify-content: space-between; align-items: center; gap: 12px; border: 1px solid #d5b55f;
      background: #fff8e1; border-radius: 8px; padding: 14px; margin-bottom: 16px;
    }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; }
    .card {
      background: white; border: 1px solid #dfe5eb; border-radius: 8px; padding: 16px;
      display: flex; flex-direction: column; gap: 10px;
    }
    .card header { display: flex; justify-content: space-between; gap: 12px; align-items: start; }
    .name { font-weight: 750; line-height: 1.25; }
    .distance { color: #125e54; font-variant-numeric: tabular-nums; white-space: nowrap; }
    .part { color: #52616b; font-size: 13px; }
    .category { width: fit-content; background: #e8eef3; border-radius: 999px; padding: 4px 9px; font-size: 12px; }
    .desc { color: #33424c; line-height: 1.45; margin: 0; }
    .price { margin-top: auto; font-weight: 700; }
    .install-layout { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 16px; align-items: start; }
    .toolbar { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
    .search-options { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: -4px 0 14px; }
    .segmented { display: inline-flex; border: 1px solid #b8c4ce; border-radius: 8px; overflow: hidden; background: white; }
    .segment { border: 0; border-right: 1px solid #d7dee5; background: white; padding: 9px 12px; color: #33424c; }
    .segment:last-child { border-right: 0; }
    .segment.active { background: #125e54; color: white; font-weight: 750; }
    .check { display: inline-flex; align-items: center; gap: 8px; color: #33424c; font-size: 14px; }
    .progress-wrap { margin: 12px 0 8px; height: 12px; border-radius: 999px; background: #dfe5eb; overflow: hidden; }
    .progress-bar { height: 100%; background: #2f7d32; transition: width .2s ease; }
    .kv { display: grid; grid-template-columns: 140px 1fr; gap: 8px 12px; font-size: 14px; }
    .kv dt { color: #52616b; }
    .kv dd { margin: 0; overflow-wrap: anywhere; }
    .details-layout { display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: 14px; align-items: start; }
    .sql {
      background: #111820; color: #e8eef3; border-radius: 8px; padding: 14px; overflow-x: auto; font-size: 13px; line-height: 1.45;
    }
    .vector {
      background: #f1f4f7; border: 1px solid #dbe2e8; border-radius: 8px; padding: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px; line-height: 1.55; overflow-wrap: anywhere; white-space: pre-wrap;
    }
    .vector-chart {
      border: 1px solid #dbe2e8; border-radius: 8px; background: #fbfcfd; padding: 10px; margin: 8px 0;
    }
    .vector-axis { height: 1px; background: #c7d1da; margin-top: 36px; }
    .vector-bars {
      display: grid; grid-template-columns: repeat(16, minmax(8px, 1fr)); gap: 4px;
      align-items: center; min-height: 84px; margin-top: -42px;
    }
    .vector-slot { height: 84px; display: flex; align-items: center; justify-content: center; }
    .vector-bar { width: 100%; max-width: 14px; min-height: 3px; border-radius: 4px; background: #125e54; opacity: .88; }
    .vector-bar.positive { align-self: flex-start; margin-top: 42px; }
    .vector-bar.negative { align-self: flex-end; margin-bottom: 42px; background: #8a3ffc; }
    .vector-legend { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; color: #52616b; font-size: 12px; }
    .legend-item { display: inline-flex; align-items: center; gap: 5px; }
    .legend-swatch { width: 10px; height: 10px; border-radius: 2px; background: #125e54; }
    .legend-swatch.negative { background: #8a3ffc; }
    .vector-toggle { border: 0; background: transparent; color: #125e54; padding: 4px 0; font-weight: 700; }
    @media (max-width: 820px) {
      .topbar, .notice { display: block; }
      .search, .install-layout, .details-layout { grid-template-columns: 1fr; }
      .notice .secondary, .notice .primary { margin-top: 10px; width: 100%; }
    }
  </style>
</head>
<body>
  <div id="root"></div>
  <script type="text/babel">
    const { useEffect, useMemo, useState } = React;

    const EXAMPLES = [
      "tablet para clases",
      "mancuernas ajustables para entrenamiento en casa",
      "cojines decorativos con fundas lavables",
      "desodorante con proteccion de 48 horas",
      "linterna recargable para campamento",
    ];

    const SALES_EXAMPLES = [
      "ventas de electronicos para clases y entretenimiento",
      "productos deportivos vendidos en cantidad",
      "articulos de hogar para decoracion",
      "cuidado personal e higiene",
      "productos de camping y emergencias",
    ];

    function TabButton({ id, activeTab, setActiveTab, children }) {
      return <button type="button" className={activeTab === id ? "tab active" : "tab"} onClick={() => setActiveTab(id)}>{children}</button>;
    }

    function SearchForm({ query, setQuery, limit, setLimit, onSubmit, loading, buttonLabel = "Buscar" }) {
      const disabled = loading || !query.trim();
      return (
        <form className="search" onSubmit={onSubmit}>
          <input value={query} onChange={event => setQuery(event.target.value)} placeholder="Busca por significado, descripcion, categoria o contexto de venta..." />
          <select value={limit} onChange={event => setLimit(event.target.value)}>
            {[3, 6, 9, 12].map(value => <option key={value} value={value}>{value}</option>)}
          </select>
          <button type="submit" className="primary" disabled={disabled}>{loading ? "Buscando" : buttonLabel}</button>
        </form>
      );
    }

    function ProductSearchOptions({ searchMode, setSearchMode, semanticSensitivity, setSemanticSensitivity, showMode = true }) {
      return (
        <div className="search-options">
          {showMode && (
            <div className="segmented" aria-label="Modo de busqueda">
              <button type="button" className={searchMode === "literal" ? "segment active" : "segment"} onClick={() => setSearchMode("literal")}>Literal</button>
              <button type="button" className={searchMode === "vector" ? "segment active" : "segment"} onClick={() => setSearchMode("vector")}>Vectorial</button>
            </div>
          )}
          {searchMode !== "literal" && (
            <label className="check">
              Sensibilidad semantica
              <select value={semanticSensitivity} onChange={event => setSemanticSensitivity(event.target.value)}>
                <option value="strict">Estricta</option>
                <option value="balanced">Balanceada</option>
                <option value="broad">Amplia</option>
              </select>
            </label>
          )}
        </div>
      );
    }

    function statusLabel(value) {
      return ({
        idle: "inactivo",
        queued: "en cola",
        running: "en ejecucion",
        complete: "completo",
        failed: "fallido",
      })[value] || value || "inactivo";
    }

    function sensitivityLabel(value) {
      return ({
        strict: "estricta",
        balanced: "balanceada",
        broad: "amplia",
      })[value] || value;
    }

    function ResultCard({ part, details = false, scoreType = "cosine_distance" }) {
      const scoreText = scoreType === "literal_match" ? `${part.lexical_score || 0} pts` : part.distance.toFixed(4);
      return (
        <article className="card">
          <header>
            <div>
              <div className="name">{part.name}</div>
              <div className="part">{part.part_number}</div>
            </div>
            <div className="distance">{scoreText}</div>
          </header>
          <span className="category">{part.category}</span>
          <p className="desc">{part.description}</p>
          {details && <VectorPreview label="Vector de fila" vector={part.embedding || []} />}
          <div className="price">${part.unit_price.toFixed(2)}</div>
        </article>
      );
    }

    function SalesCard({ sale }) {
      return (
        <article className="card">
          <header>
            <div>
              <div className="name">{sale.product_name}</div>
              <div className="part">{sale.sale_code} - {sale.sale_date} - {sale.part_number}</div>
            </div>
            <div className="distance">{sale.distance.toFixed(4)}</div>
          </header>
          <span className="category">{sale.category}</span>
          <dl className="kv">
            <dt>Fuente</dt><dd>{sale.store_location}</dd>
            <dt>Categoria</dt><dd>{sale.customer_segment}</dd>
            <dt>Canal</dt><dd>{sale.channel}</dd>
            <dt>Subcategoria</dt><dd>{sale.occasion}</dd>
            <dt>Cantidad</dt><dd>{sale.quantity}</dd>
            <dt>Total</dt><dd>${sale.sale_total.toFixed(2)}</dd>
          </dl>
          <p className="desc">{sale.sale_context}</p>
        </article>
      );
    }

    function VectorPreview({ label, vector }) {
      const [expanded, setExpanded] = useState(false);
      const values = expanded ? vector : vector.slice(0, 32);
      const suffix = expanded || vector.length <= 32 ? "" : " ...";
      const bars = vector.slice(0, 32);
      const vectorLines = [];
      for (let index = 0; index < values.length; index += 12) {
        vectorLines.push(values.slice(index, index + 12).join(", "));
      }
      const vectorText = `[${vectorLines.join(",\\n")}${suffix}]`;
      return (
        <div>
          <div className="part">{label}: {vector.length} valores</div>
          <div className="vector-chart">
            <div className="vector-axis" />
            <div className="vector-bars" aria-label={`${label} en barras`}>
              {bars.map((value, index) => {
                const magnitude = Math.abs(Number(value) || 0);
                const normalized = Math.min(1, magnitude / 127);
                const height = magnitude === 0 ? 2 : Math.max(3, normalized * 40);
                const signClass = value < 0 ? "negative" : "positive";
                return (
                  <div key={index} className="vector-slot" title={`Dimension ${index + 1}: ${value}`}>
                    <div className={`vector-bar ${signClass}`} style={{ height: `${height}px` }} />
                  </div>
                );
              })}
            </div>
            <div className="vector-legend">
              <span className="legend-item"><span className="legend-swatch" /> Valor positivo</span>
              <span className="legend-item"><span className="legend-swatch negative" /> Valor negativo</span>
              <span>Altura = magnitud del valor</span>
            </div>
          </div>
          <div className="vector">{vectorText}</div>
          {vector.length > 32 && (
            <button type="button" className="vector-toggle" onClick={() => setExpanded(!expanded)}>
              {expanded ? "Contraer vector" : "Mostrar vector completo"}
            </button>
          )}
        </div>
      );
    }

    function InstallNotice({ health, startInstall }) {
      if (health?.installed) return null;
      return (
        <div className="notice">
          <div>
            <strong>Los datos de muestra no estan instalados.</strong>
            <div className="meta">
              {health ? `${(health.part_count || 0) + (health.sale_count || 0)} de ${health.target_count || 1316} filas indexadas.` : "No se conoce el estado de las tablas."}
            </div>
          </div>
          <button type="button" className="primary" onClick={() => startInstall(false)}>Instalar ahora</button>
        </div>
      );
    }

    function ProgressBar({ label, value, target }) {
      const pct = Math.max(0, Math.min(100, Math.round((value / target) * 100)));
      return (
        <div>
          <div className="part">{label}: {value} de {target} ({pct}%)</div>
          <div className="progress-wrap"><div className="progress-bar" style={{ width: pct + "%" }} /></div>
        </div>
      );
    }

    function Progress({ status }) {
      const target = status?.target_count || 1316;
      const rows = status?.rows_inserted || 0;
      const embeddings = status?.embeddings_generated || 0;
      return (
        <div>
          <ProgressBar label="Embeddings generados" value={embeddings} target={target} />
          <ProgressBar label="Filas insertadas" value={rows} target={target} />
          <div className="meta">
            {statusLabel(status?.step)}{status?.elapsed_seconds != null ? `, ${status.elapsed_seconds}s transcurridos` : ""}
          </div>
        </div>
      );
    }

    function App() {
      const [activeTab, setActiveTab] = useState("search");
      const [query, setQuery] = useState("");
      const [limit, setLimit] = useState("6");
      const [searchMode, setSearchMode] = useState("vector");
      const [semanticSensitivity, setSemanticSensitivity] = useState("balanced");
      const [results, setResults] = useState([]);
      const [resultScoreType, setResultScoreType] = useState("cosine_distance");
      const [salesQuery, setSalesQuery] = useState("");
      const [salesResults, setSalesResults] = useState([]);
      const [detailsPayload, setDetailsPayload] = useState(null);
      const [health, setHealth] = useState(null);
      const [installStatus, setInstallStatus] = useState(null);
      const [loading, setLoading] = useState(false);
      const [salesLoading, setSalesLoading] = useState(false);
      const [detailsLoading, setDetailsLoading] = useState(false);
      const [error, setError] = useState("");

      const installRunning = installStatus?.status === "queued" || installStatus?.status === "running";
      const sensitivityDistance = {
        strict: 0.30,
        balanced: 0.45,
        broad: 0.58,
      }[semanticSensitivity] || 0.45;

      async function loadHealth() {
        const response = await fetch("/api/health");
        const payload = await response.json();
        setHealth(payload);
        if (!response.ok || payload.ok === false) throw new Error(payload.error || "Fallo la verificacion de estado");
        return payload;
      }

      async function pollInstallStatus() {
        const response = await fetch("/api/admin/install-status");
        const payload = await response.json();
        setInstallStatus(payload);
        if (payload.status === "complete" || payload.status === "failed") {
          loadHealth().catch(err => setError(err.message));
        }
        return payload;
      }

      async function search(event) {
        event?.preventDefault();
        if (!query.trim()) return;
        setLoading(true);
        setError("");
        try {
          const response = await fetch("/api/search", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              query,
              limit: Number(limit),
              mode: searchMode,
              max_distance: sensitivityDistance,
            }),
          });
          const payload = await response.json();
          if (!response.ok) throw new Error(payload.error || "Fallo la busqueda");
          setResults(payload.results);
          setResultScoreType(payload.score_type);
        } catch (err) {
          setError(err.message);
          setResults([]);
          setResultScoreType("cosine_distance");
        } finally {
          setLoading(false);
        }
      }

      async function detailsSearch(event) {
        event?.preventDefault();
        if (!query.trim()) return;
        setDetailsLoading(true);
        setError("");
        try {
          const response = await fetch("/api/search", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              query,
              limit: Number(limit),
              include_vectors: true,
              mode: "vector",
              max_distance: sensitivityDistance,
            }),
          });
          const payload = await response.json();
          if (!response.ok) throw new Error(payload.error || "Fallo la busqueda de detalles");
          setDetailsPayload(payload);
        } catch (err) {
          setError(err.message);
          setDetailsPayload(null);
        } finally {
          setDetailsLoading(false);
        }
      }

      async function salesSearch(event) {
        event?.preventDefault();
        if (!salesQuery.trim()) return;
        setSalesLoading(true);
        setError("");
        try {
          const response = await fetch("/api/sales/search", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query: salesQuery, limit: Number(limit) }),
          });
          const payload = await response.json();
          if (!response.ok) throw new Error(payload.error || "Fallo la busqueda de ventas");
          setSalesResults(payload.results);
        } catch (err) {
          setError(err.message);
          setSalesResults([]);
        } finally {
          setSalesLoading(false);
        }
      }

      async function startInstall(reset) {
        if (reset && !window.confirm("Reinstalar elimina y recrea PRODUCTS y PRODUCT_SALES. Continuar?")) return;
        setActiveTab("install");
        setError("");
        try {
          const response = await fetch("/api/admin/install", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ reset }),
          });
          const payload = await response.json();
          if (!response.ok) throw new Error(payload.error || "No se pudo iniciar la instalacion");
          setInstallStatus(payload);
          pollInstallStatus();
        } catch (err) {
          setError(err.message);
        }
      }

      function useExample(value) {
        setQuery(value);
        setActiveTab("search");
      }

      function useSalesExample(value) {
        setSalesQuery(value);
        setActiveTab("sales");
      }

      useEffect(() => {
        setResults([]);
        setSalesResults([]);
        setDetailsPayload(null);
        loadHealth()
          .catch(err => setError(err.message));
        pollInstallStatus().catch(() => {});
      }, []);

      useEffect(() => {
        if (!installRunning) return;
        const timer = setInterval(() => pollInstallStatus().catch(err => setError(err.message)), 1500);
        return () => clearInterval(timer);
      }, [installRunning]);

      const sqlText = `select *
from (
    select
        id,
        part_number,
        name,
        category,
        description,
        unit_price,
        vector_distance(embedding, :query_vector, cosine) as distance
    from products
    where :max_distance >= 999
       or vector_distance(embedding, :query_vector, cosine) <= :max_distance
    order by distance
)
where rownum <= :result_limit`;

      const salesSqlText = `select *
from (
    select
        s.sale_code,
        s.sale_date,
        s.store_location,
        s.customer_segment,
        s.channel,
        s.occasion,
        s.sale_total,
        p.name as product_name,
        p.category,
        vector_distance(s.embedding, :query_vector, cosine) as distance
    from product_sales s
    join products p on p.id = s.product_id
    order by distance
)
where rownum <= :result_limit`;

      return (
        <main className="shell">
          <section className="topbar">
            <div>
              <h1>Busqueda de Productos usando Vectores</h1>
              <p className="meta">
                Busqueda por vectores sobre productos y ventas usando el modelo local.
              </p>
              <p className="meta">Version app: {health?.app_version || "local"}</p>
            </div>
            <div className="pill">
              {health ? `${(health.part_count || 0) + (health.sale_count || 0)}/${health.target_count || 1316} filas indexadas` : "Revisando indice"}
            </div>
          </section>

          <nav className="tabs" aria-label="Secciones de la aplicacion">
            <TabButton id="search" activeTab={activeTab} setActiveTab={setActiveTab}>Buscar</TabButton>
            <TabButton id="sales" activeTab={activeTab} setActiveTab={setActiveTab}>Ventas</TabButton>
            <TabButton id="install" activeTab={activeTab} setActiveTab={setActiveTab}>Instalar/Reinstalar</TabButton>
            <TabButton id="details" activeTab={activeTab} setActiveTab={setActiveTab}>Detalles</TabButton>
          </nav>

          {error && <div className="notice"><div><strong>Error</strong><div className="meta">{error}</div></div></div>}

          {activeTab === "search" && (
            <section className="panel">
              <InstallNotice health={health} startInstall={startInstall} />
              <SearchForm query={query} setQuery={setQuery} limit={limit} setLimit={setLimit} onSubmit={search} loading={loading || !health?.installed} />
              <ProductSearchOptions searchMode={searchMode} setSearchMode={setSearchMode} semanticSensitivity={semanticSensitivity} setSemanticSensitivity={setSemanticSensitivity} />
              <div className="toolbar">
                {EXAMPLES.map(example => <button type="button" key={example} className="secondary" onClick={() => useExample(example)}>{example}</button>)}
              </div>
              <div className="status">{results.length ? (
                searchMode === "literal"
                  ? `${results.length} productos usando busqueda literal con INSTR`
                  : `${results.length} productos con busqueda vectorial y sensibilidad ${sensitivityLabel(semanticSensitivity)}`
              ) : ""}</div>
              <section className="grid">
                {results.map(part => <ResultCard key={part.id} part={part} scoreType={resultScoreType} />)}
              </section>
            </section>
          )}

          {activeTab === "sales" && (
            <section className="panel">
              <InstallNotice health={health} startInstall={startInstall} />
              <SearchForm query={salesQuery} setQuery={setSalesQuery} limit={limit} setLimit={setLimit} onSubmit={salesSearch} loading={salesLoading || !health?.installed} buttonLabel="Buscar ventas" />
              <div className="toolbar">
                {SALES_EXAMPLES.map(example => <button type="button" key={example} className="secondary" onClick={() => useSalesExample(example)}>{example}</button>)}
              </div>
              <div className="details-layout">
                <div>
                  <div className="status">{salesResults.length ? `${salesResults.length} contextos de venta mas cercanos por distancia coseno` : ""}</div>
                  <section className="grid">
                    {salesResults.map(sale => <SalesCard key={sale.id} sale={sale} />)}
                  </section>
                </div>
                <aside>
                  <div className="card">
                    <h3>Datos de ventas</h3>
                    <dl className="kv">
                      <dt>Tabla ventas</dt><dd>{health?.sales_table_name || "PRODUCT_SALES"}</dd>
                      <dt>Filas ventas</dt><dd>{health ? `${health.sale_count || 0} de ${health.sales_target_count || 1200}` : "Desconocido"}</dd>
                      <dt>Productos</dt><dd>{health ? `${health.part_count || 0} de ${health.product_target_count || 116}` : "Desconocido"}</dd>
                    </dl>
                  </div>
                  <pre className="sql">{salesSqlText}</pre>
                </aside>
              </div>
            </section>
          )}

          {activeTab === "install" && (
            <section className="panel install-layout">
              <div className="card">
                <h2>Instalar/Reinstalar datos</h2>
                <p className="desc">
                  Crea las tablas de demo, genera embeddings locales e inserta exactamente los productos y ventas de ventas_productos_realistas_1200.csv.
                  Reinstalar elimina y reconstruye solo las tablas de demo.
                </p>
                <div className="toolbar">
                  <button type="button" className="primary" disabled={installRunning} onClick={() => startInstall(false)}>Instalar datos</button>
                  <button type="button" className="danger" disabled={installRunning} onClick={() => startInstall(true)}>Reinstalar datos</button>
                </div>
                {installStatus && (
                  <div>
                    <Progress status={installStatus} />
                    <p className="meta">{installStatus.message || statusLabel(installStatus.status)}</p>
                  </div>
                )}
              </div>
              <aside className="card">
                <h3>Estado</h3>
                <dl className="kv">
                  <dt>Tabla</dt><dd>{health?.table_name || "PRODUCTS"}</dd>
                  <dt>Tabla ventas</dt><dd>{health?.sales_table_name || "PRODUCT_SALES"}</dd>
                  <dt>Estado</dt><dd>{health?.installed ? "Instalado" : "No instalado"}</dd>
                  <dt>Productos</dt><dd>{health ? `${health.part_count || 0} de ${health.product_target_count || 116}` : "Desconocido"}</dd>
                  <dt>Ventas</dt><dd>{health ? `${health.sale_count || 0} de ${health.sales_target_count || 1200}` : "Desconocido"}</dd>
                  <dt>Trabajo</dt><dd>{statusLabel(installStatus?.status)}</dd>
                  <dt>Paso</dt><dd>{statusLabel(installStatus?.step)}</dd>
                  <dt>Vectorizado</dt><dd>{installStatus?.embeddings_generated || 0}</dd>
                  <dt>Tiempo</dt><dd>{installStatus?.elapsed_seconds != null ? `${installStatus.elapsed_seconds}s` : "0s"}</dd>
                </dl>
              </aside>
            </section>
          )}

          {activeTab === "details" && (
            <section className="panel">
              <InstallNotice health={health} startInstall={startInstall} />
              <div className="details-layout">
                <div>
                  <SearchForm query={query} setQuery={setQuery} limit={limit} setLimit={setLimit} onSubmit={detailsSearch} loading={detailsLoading || !health?.installed} buttonLabel="Inspeccionar" />
                  <ProductSearchOptions searchMode="vector" setSearchMode={() => {}} semanticSensitivity={semanticSensitivity} setSemanticSensitivity={setSemanticSensitivity} showMode={false} />
                  {detailsPayload?.query_vector && (
                    <div className="card">
                      <h3>Vector de consulta</h3>
                      <p className="desc">
                        Una distancia coseno menor significa que la fila esta mas cerca del embedding de la consulta.
                        Los vectores se normalizan, cuantizan y almacenan como VECTOR({detailsPayload.embedding_dims}, {detailsPayload.embedding_vector_type}).
                      </p>
                      <VectorPreview label="Vector de consulta" vector={detailsPayload.query_vector} />
                    </div>
                  )}
                  <section className="grid" style={{ marginTop: "12px" }}>
                    {(detailsPayload?.results || []).map(part => <ResultCard key={part.id} part={part} details />)}
                  </section>
                </div>
                <aside>
                  <div className="card">
                    <h3>Conjunto de datos</h3>
                    <dl className="kv">
                      <dt>Modelo configurado</dt><dd>{health?.model || "modelo_local"}</dd>
                      <dt>Modelo activo</dt><dd>{health?.active_model || "modelo_local"}</dd>
                      <dt>Dimensiones</dt><dd>{health?.embedding_dims || 384}</dd>
                      <dt>Tipo vector</dt><dd>{health?.embedding_vector_type || "int8"}</dd>
                      <dt>Productos</dt><dd>{health ? `${health.part_count || 0}` : "Desconocido"}</dd>
                      <dt>Ventas</dt><dd>{health ? `${health.sale_count || 0}` : "Desconocido"}</dd>
                    </dl>
                  </div>
                  <pre className="sql">{sqlText}</pre>
                </aside>
              </div>
            </section>
          )}
        </main>
      );
    }

    ReactDOM.createRoot(document.getElementById("root")).render(<App />);
  </script>
</body>
</html>
"""


def get_connection() -> oracledb.Connection:
    missing = [name for name, value in (
        ("ORACLE_USER", USERNAME), ("ORACLE_PASSWORD", PASSWORD), ("ORACLE_DSN", DSN)) if not value]
    if missing:
        raise RuntimeError(f"Faltan variables de entorno requeridas: {
                           ', '.join(missing)}")
    return oracledb.connect(user=USERNAME, password=PASSWORD, dsn=DSN)


def embedding_text(part: dict[str, Any]) -> str:
    if part.get("embedding_source"):
        return str(part["embedding_source"])
    return f"{part['name']}. Categoria: {part['category']}. Descripcion: {part['description']}"


def sales_embedding_text(sale: dict[str, Any]) -> str:
    return sale["sale_context"]


class Embedder:
    """Lazy wrapper around Sentence Transformers with an offline fallback."""

    def __init__(
        self,
        model_name: str,
        fallback_model_name: str,
        expected_dims: int,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.fallback_model_name = fallback_model_name
        self.expected_dims = expected_dims
        self.local_files_only = local_files_only
        self.active_model_name = model_name
        self.load_error: str | None = None
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = self._load_model(self.model_name)
        return self._model

    def _load_model(self, model_name: str) -> Any:
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(
                model_name, local_files_only=self.local_files_only)
            self._validate_dimensions(model, model_name)
            self.active_model_name = (
                f"{model_name} (cache local)" if self.local_files_only else model_name
            )
            self.load_error = None
            return model
        except Exception as exc:
            try:
                model = SentenceTransformer(model_name, local_files_only=True)
                self._validate_dimensions(model, model_name)
                self.active_model_name = f"{model_name} (cache local)"
                self.load_error = str(exc)
                print(
                    f"No hubo acceso online para '{model_name}', "
                    "pero se cargo desde el cache local.",
                    file=sys.stderr,
                )
                return model
            except Exception as local_exc:
                self.load_error = f"{exc}; cache local: {local_exc}"

            if model_name == self.fallback_model_name:
                raise
            print(
                f"No se pudo cargar el modelo '{model_name}'. "
                f"Usando fallback local '{self.fallback_model_name}'. Error: {self.load_error}",
                file=sys.stderr,
            )
            model = SentenceTransformer(self.fallback_model_name)
            self._validate_dimensions(model, self.fallback_model_name)
            self.active_model_name = self.fallback_model_name
            return model

    def _validate_dimensions(self, model: Any, model_name: str) -> None:
        get_dimensions = getattr(model, "get_embedding_dimension", None)
        if get_dimensions is None:
            get_dimensions = model.get_sentence_embedding_dimension
        dimensions = int(get_dimensions())
        if dimensions != self.expected_dims:
            raise RuntimeError(
                f"El modelo '{model_name}' genera {dimensions} dimensiones, "
                f"pero la tabla Oracle usa VECTOR({self.expected_dims}, {EMBEDDING_VECTOR_TYPE})."
            )

    def encode(self, text: str) -> array.array:
        # Normalized embeddings work naturally with cosine distance.
        vector = self.model.encode(text, normalize_embeddings=True)
        return quantize_embedding(vector.tolist())

    def encode_many(self, texts: list[str]) -> list[array.array]:
        vectors = self.model.encode(
            texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        return [quantize_embedding(vector.tolist()) for vector in vectors]


embedder = Embedder(
    MODEL_NAME, FALLBACK_MODEL_NAME, EMBEDDING_DIMS, EMBEDDING_LOCAL_FILES_ONLY)


def quantize_embedding(vector: list[float]) -> array.array:
    # Store compact int8 vectors in Oracle. Values are clipped to the signed
    # byte range expected by VECTOR(384, int8).
    return array.array("b", [max(-127, min(127, round(value * 127))) for value in vector])


def vector_to_json(vector: Any) -> list[int]:
    # Convert Oracle/Python vector representations into JSON-friendly lists for
    # the details tab.
    if vector is None:
        return []
    if isinstance(vector, array.array):
        return list(vector)
    if isinstance(vector, bytes):
        return [value - 256 if value > 127 else value for value in vector]
    if isinstance(vector, memoryview):
        return vector_to_json(vector.tobytes())
    if isinstance(vector, list):
        return [int(value) for value in vector]
    if isinstance(vector, tuple):
        return [int(value) for value in vector]
    return [int(value) for value in vector]


def execute_ddl(cursor: oracledb.Cursor, ddl: str, ignored_errors: tuple[str, ...] = ()) -> None:
    try:
        cursor.execute(ddl)
    except oracledb.Error as exc:
        message = str(exc)
        if not any(error in message for error in ignored_errors):
            raise


def reset_schema(connection: oracledb.Connection) -> None:
    with connection.cursor() as cursor:
        execute_ddl(cursor, f"drop table {SALES_TABLE_NAME} purge", ("ORA-00942",))
        execute_ddl(cursor, f"drop table {TABLE_NAME} purge", ("ORA-00942",))
        execute_ddl(cursor, "drop table TAPATIO_PRODUCTS purge", ("ORA-00942",))
    connection.commit()


def ensure_schema(connection: oracledb.Connection) -> None:
    with connection.cursor() as cursor:
        # Oracle 26ai stores embeddings in native VECTOR columns, so similarity
        # search can run directly in SQL with vector_distance.
        execute_ddl(
            cursor,
            f"""
            create table {TABLE_NAME} (
                id number generated by default on null as identity primary key,
                part_number varchar2(40) not null unique,
                name varchar2(200) not null,
                category varchar2(80) not null,
                description varchar2(1000) not null,
                unit_price number(10, 2) not null,
                embedding vector({EMBEDDING_DIMS}, {EMBEDDING_VECTOR_TYPE}) not null
            )
            """,
            ("ORA-00955",),
        )
        execute_ddl(
            cursor,
            f"""
            create table {SALES_TABLE_NAME} (
                id number generated by default on null as identity primary key,
                sale_code varchar2(40) not null unique,
                product_id number not null references {TABLE_NAME}(id),
                sale_date date not null,
                store_location varchar2(160) not null,
                customer_segment varchar2(80) not null,
                channel varchar2(80) not null,
                occasion varchar2(120) not null,
                quantity number(8) not null,
                unit_price number(10, 2) not null,
                sale_total number(12, 2) not null,
                customer_note varchar2(500) not null,
                sale_context varchar2(1200) not null,
                embedding vector({EMBEDDING_DIMS}, {EMBEDDING_VECTOR_TYPE}) not null
            )
            """,
            ("ORA-00955",),
        )
    connection.commit()


def table_exists(connection: oracledb.Connection, table_name: str = TABLE_NAME) -> bool:
    with connection.cursor() as cursor:
        cursor.execute(
            "select count(*) from user_tables where table_name = :table_name",
            table_name=table_name.upper(),
        )
        return int(cursor.fetchone()[0]) > 0


def seed_parts(connection: oracledb.Connection, progress: Callable[[str, int, int, str], None] | None = None) -> int:
    parts = build_inventory_parts()
    rows_inserted = 0
    embeddings_generated = 0
    batch_size = 64
    merge_sql = f"""
        merge into {TABLE_NAME} dest
        using (
            select
                :part_number part_number,
                :name name,
                :category category,
                :description description,
                :unit_price unit_price,
                :embedding embedding
            from dual
        ) src
        on (dest.part_number = src.part_number)
        when matched then update set
            dest.name = src.name,
            dest.category = src.category,
            dest.description = src.description,
            dest.unit_price = src.unit_price,
            dest.embedding = src.embedding
        when not matched then insert (
            part_number, name, category, description, unit_price, embedding
        ) values (
            src.part_number, src.name, src.category, src.description, src.unit_price, src.embedding
        )
    """
    for start in range(0, len(parts), batch_size):
        batch = parts[start: start + batch_size]
        if progress:
            progress(
                "generando embeddings",
                embeddings_generated,
                rows_inserted,
                f"Vectorizando filas {start + 1}-{start + len(batch)}",
            )
        embeddings = embedder.encode_many(
            [embedding_text(part) for part in batch])
        embeddings_generated += len(embeddings)
        if progress:
            progress(
                "generando embeddings",
                embeddings_generated,
                rows_inserted,
                f"Embeddings generados para {
                    embeddings_generated} de {len(parts)} filas",
            )
        rows = [
            {
                "part_number": part["part_number"],
                "name": part["name"],
                "category": part["category"],
                "description": part["description"],
                "unit_price": part["unit_price"],
                "embedding": embedding,
            }
            for part, embedding in zip(batch, embeddings)
        ]
        if progress:
            progress("insertando filas", embeddings_generated, rows_inserted,
                     f"Insertando filas {start + 1}-{start + len(batch)}")
        with connection.cursor() as cursor:
            cursor.executemany(merge_sql, rows)
        connection.commit()
        rows_inserted += len(rows)
        if progress:
            progress("insertando filas", embeddings_generated, rows_inserted,
                     f"Insertadas {rows_inserted} de {len(parts)} filas")
    return rows_inserted


def seed_sales(
    connection: oracledb.Connection,
    products: list[dict[str, Any]],
    progress: Callable[[str, int, int, str], None] | None = None,
    base_count: int = 0,
) -> int:
    # Sales are loaded after PRODUCTS because each sale references product_id.
    sales = build_sales_rows(products)
    rows_inserted = 0
    embeddings_generated = 0
    batch_size = 64
    merge_sql = f"""
        merge into {SALES_TABLE_NAME} dest
        using (
            select
                :sale_code sale_code,
                (select id from {TABLE_NAME} where part_number = :part_number) product_id,
                to_date(:sale_date, 'YYYY-MM-DD') sale_date,
                :store_location store_location,
                :customer_segment customer_segment,
                :channel channel,
                :occasion occasion,
                :quantity quantity,
                :unit_price unit_price,
                :sale_total sale_total,
                :customer_note customer_note,
                :sale_context sale_context,
                :embedding embedding
            from dual
        ) src
        on (dest.sale_code = src.sale_code)
        when matched then update set
            dest.product_id = src.product_id,
            dest.sale_date = src.sale_date,
            dest.store_location = src.store_location,
            dest.customer_segment = src.customer_segment,
            dest.channel = src.channel,
            dest.occasion = src.occasion,
            dest.quantity = src.quantity,
            dest.unit_price = src.unit_price,
            dest.sale_total = src.sale_total,
            dest.customer_note = src.customer_note,
            dest.sale_context = src.sale_context,
            dest.embedding = src.embedding
        when not matched then insert (
            sale_code, product_id, sale_date, store_location, customer_segment,
            channel, occasion, quantity, unit_price, sale_total, customer_note,
            sale_context, embedding
        ) values (
            src.sale_code, src.product_id, src.sale_date, src.store_location,
            src.customer_segment, src.channel, src.occasion, src.quantity,
            src.unit_price, src.sale_total, src.customer_note, src.sale_context,
            src.embedding
        )
    """
    for start in range(0, len(sales), batch_size):
        batch = sales[start: start + batch_size]
        if progress:
            progress(
                "generando embeddings de ventas",
                base_count + embeddings_generated,
                base_count + rows_inserted,
                f"Vectorizando ventas {start + 1}-{start + len(batch)}",
            )
        embeddings = embedder.encode_many(
            [sales_embedding_text(sale) for sale in batch])
        embeddings_generated += len(embeddings)
        if progress:
            progress(
                "generando embeddings de ventas",
                base_count + embeddings_generated,
                base_count + rows_inserted,
                f"Embeddings de ventas generados para {embeddings_generated} de {len(sales)} filas",
            )
        rows = [
            {
                **sale,
                "embedding": embedding,
            }
            for sale, embedding in zip(batch, embeddings)
        ]
        if progress:
            progress(
                "insertando ventas",
                base_count + embeddings_generated,
                base_count + rows_inserted,
                f"Insertando ventas {start + 1}-{start + len(batch)}",
            )
        with connection.cursor() as cursor:
            cursor.executemany(merge_sql, rows)
        connection.commit()
        rows_inserted += len(rows)
        if progress:
            progress(
                "insertando ventas",
                base_count + embeddings_generated,
                base_count + rows_inserted,
                f"Insertadas {rows_inserted} de {len(sales)} filas de ventas",
            )
    return rows_inserted


def count_parts(connection: oracledb.Connection) -> int:
    if not table_exists(connection):
        return 0
    with connection.cursor() as cursor:
        cursor.execute(f"select count(*) from {TABLE_NAME}")
        return int(cursor.fetchone()[0])


def count_sales(connection: oracledb.Connection) -> int:
    if not table_exists(connection, SALES_TABLE_NAME):
        return 0
    with connection.cursor() as cursor:
        cursor.execute(f"select count(*) from {SALES_TABLE_NAME}")
        return int(cursor.fetchone()[0])


def search_parts(
    connection: oracledb.Connection,
    query: str,
    limit: int,
    include_vectors: bool = False,
    mode: str = "vector",
    max_distance: float | None = None,
) -> dict[str, Any]:
    if not table_exists(connection) or count_parts(connection) < INVENTORY_TARGET:
        raise RuntimeError(
            f"{TABLE_NAME} no esta instalada. Instala los datos antes de buscar.")
    query_text = query.lower()
    result_limit = max(1, min(limit, 25))
    if mode == "literal":
        # Baseline search for the presentation: exact text containment with
        # INSTR, similar to a LIKE-based product search.
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                select *
                from (
                    select
                        id,
                        part_number,
                        name,
                        category,
                        description,
                        unit_price,
                        case
                            when lower(part_number) = :query_text then 100
                            when lower(name) = :query_text then 95
                            when instr(lower(part_number), :query_text) > 0 then 90
                            when instr(lower(name), :query_text) > 0 then 80
                            when instr(lower(description), :query_text) > 0 then 70
                            when instr(lower(category), :query_text) > 0 then 60
                            else 0
                        end as lexical_score
                    from {TABLE_NAME}
                    where instr(lower(part_number), :query_text) > 0
                       or instr(lower(name), :query_text) > 0
                       or instr(lower(description), :query_text) > 0
                       or instr(lower(category), :query_text) > 0
                    order by lexical_score desc, name
                )
                where rownum <= :result_limit
                """,
                query_text=query_text,
                result_limit=result_limit,
            )
            results = []
            for row in cursor.fetchall():
                results.append({
                    "id": int(row[0]),
                    "part_number": row[1],
                    "name": row[2],
                    "category": row[3],
                    "description": row[4],
                    "unit_price": float(row[5]),
                    "lexical_score": int(row[6]),
                    "distance": 0.0,
                })
            return {
                "query": query,
                "mode": "literal",
                "score_type": "literal_match",
                "max_distance": None,
                "results": results,
            }

    # Semantic search path: enrich the query, generate its embedding, and let
    # Oracle rank rows by cosine distance against stored VECTOR values.
    vector = embedder.encode(semantic_query_text(query))
    embedding_select = ", embedding" if include_vectors else ""
    max_distance_filter = max_distance if max_distance is not None else 999.0
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            select *
            from (
                select ranked.*
                from (
                    select
                        scored.id,
                        scored.part_number,
                        scored.name,
                        scored.category,
                        scored.description,
                        scored.unit_price,
                        scored.lexical_score,
                        vector_distance(scored.embedding, :query_vector, cosine) as distance
                        {embedding_select}
                    from (
                        select
                            id,
                            part_number,
                            name,
                            category,
                            description,
                            unit_price,
                            embedding,
                            case
                                when lower(part_number) = :query_text then 100
                                when lower(name) = :query_text then 95
                                when instr(lower(part_number), :query_text) > 0 then 90
                                when instr(lower(name), :query_text) > 0 then 80
                                when instr(lower(description), :query_text) > 0 then 70
                                when instr(lower(category), :query_text) > 0 then 60
                                else 0
                            end as lexical_score
                        from {TABLE_NAME}
                    ) scored
                ) ranked
                where (:max_distance >= 999 or ranked.distance <= :max_distance)
                order by distance
            )
            where rownum <= :result_limit
            """,
            query_vector=vector,
            query_text=query_text,
            max_distance=max_distance_filter,
            result_limit=result_limit,
        )
        results = []
        for row in cursor.fetchall():
            result = {
                "id": int(row[0]),
                "part_number": row[1],
                "name": row[2],
                "category": row[3],
                "description": row[4],
                "unit_price": float(row[5]),
                "lexical_score": int(row[6]),
                "distance": float(row[7]),
            }
            if include_vectors:
                result["embedding"] = vector_to_json(row[8])
            results.append(result)
        payload = {
            "query": query,
            "mode": "vector",
            "score_type": "cosine_distance",
            "max_distance": max_distance,
            "results": results,
        }
        if include_vectors:
            payload["query_vector"] = vector_to_json(vector)
            payload["embedding_dims"] = EMBEDDING_DIMS
            payload["embedding_vector_type"] = EMBEDDING_VECTOR_TYPE
        return payload


def search_sales(connection: oracledb.Connection, query: str, limit: int) -> dict[str, Any]:
    if (
        not table_exists(connection)
        or not table_exists(connection, SALES_TABLE_NAME)
        or count_parts(connection) < INVENTORY_TARGET
        or count_sales(connection) < SALES_TARGET
    ):
        raise RuntimeError(
            f"{TABLE_NAME} y {SALES_TABLE_NAME} no estan instaladas. Instala los datos antes de buscar ventas.")
    # Sales search uses the same vector technique, but the embedded text is the
    # full business context of each sale.
    vector = embedder.encode(semantic_query_text(query))
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            select *
            from (
                select
                    s.id,
                    s.sale_code,
                    s.sale_date,
                    s.store_location,
                    s.customer_segment,
                    s.channel,
                    s.occasion,
                    s.quantity,
                    s.unit_price,
                    s.sale_total,
                    s.customer_note,
                    s.sale_context,
                    p.part_number,
                    p.name,
                    p.category,
                    vector_distance(s.embedding, :query_vector, cosine) as distance
                from {SALES_TABLE_NAME} s
                join {TABLE_NAME} p on p.id = s.product_id
                order by distance
            )
            where rownum <= :result_limit
            """,
            query_vector=vector,
            result_limit=max(1, min(limit, 25)),
        )
        results = []
        for row in cursor.fetchall():
            results.append(
                {
                    "id": int(row[0]),
                    "sale_code": row[1],
                    "sale_date": row[2].strftime("%Y-%m-%d") if row[2] else None,
                    "store_location": row[3],
                    "customer_segment": row[4],
                    "channel": row[5],
                    "occasion": row[6],
                    "quantity": int(row[7]),
                    "unit_price": float(row[8]),
                    "sale_total": float(row[9]),
                    "customer_note": row[10],
                    "sale_context": row[11],
                    "part_number": row[12],
                    "product_name": row[13],
                    "category": row[14],
                    "distance": float(row[15]),
                }
            )
        return {
            "query": query,
            "score_type": "cosine_distance",
            "results": results,
        }


def initialize_database(reset: bool) -> None:
    with get_connection() as connection:
        if reset:
            reset_schema(connection)
        ensure_schema(connection)
        if not reset and count_parts(connection) >= INVENTORY_TARGET and count_sales(connection) >= SALES_TARGET:
            return
        products = build_inventory_parts()
        if count_parts(connection) < INVENTORY_TARGET:
            seed_parts(connection)
        if count_sales(connection) < SALES_TARGET:
            seed_sales(connection, products, base_count=INVENTORY_TARGET)


def health_payload(connection: oracledb.Connection) -> dict[str, Any]:
    part_count = count_parts(connection)
    sale_count = count_sales(connection)
    return {
        "ok": True,
        "model": MODEL_NAME,
        "active_model": embedder.active_model_name,
        "fallback_model": FALLBACK_MODEL_NAME,
        "model_load_error": embedder.load_error,
        "app_version": APP_VERSION,
        "embedding_dims": EMBEDDING_DIMS,
        "embedding_vector_type": EMBEDDING_VECTOR_TYPE,
        "table_name": TABLE_NAME,
        "sales_table_name": SALES_TABLE_NAME,
        "installed": (
            table_exists(connection)
            and table_exists(connection, SALES_TABLE_NAME)
            and part_count >= INVENTORY_TARGET
            and sale_count >= SALES_TARGET
        ),
        "part_count": part_count,
        "sale_count": sale_count,
        "target_count": INSTALL_TARGET,
        "product_target_count": INVENTORY_TARGET,
        "sales_target_count": SALES_TARGET,
    }


def update_install_status(**values: Any) -> None:
    with INSTALL_STATUS_LOCK:
        INSTALL_STATUS.update(values)


def current_install_status() -> dict[str, Any]:
    with INSTALL_STATUS_LOCK:
        return dict(INSTALL_STATUS)


def start_install_job(reset: bool) -> dict[str, Any]:
    status = current_install_status()
    if status.get("status") in {"queued", "running"}:
        return {
            "ok": False,
            "status": status.get("status"),
            "job_id": status.get("job_id"),
            "error": "Ya hay una instalacion en ejecucion.",
        }

    job_id = f"install-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    update_install_status(
        ok=True,
        job_id=job_id,
        status="queued",
        step="queued",
        rows_inserted=0,
        embeddings_generated=0,
        target_count=INSTALL_TARGET,
        part_count=0,
        sale_count=0,
        message="Instalacion en cola.",
        error=None,
        reset=reset,
    )
    thread = threading.Thread(target=run_install_job,
                              args=(job_id, reset), daemon=True)
    thread.start()
    return {"ok": True, "job_id": job_id, "status": "queued"}


def run_install_job(job_id: str, reset: bool) -> None:
    started_at = time.time()

    def progress(step: str, embeddings_generated: int, rows_inserted: int, message: str) -> None:
        elapsed_seconds = round(time.time() - started_at, 1)
        update_install_status(
            ok=True,
            job_id=job_id,
            status="running",
            step=step,
            embeddings_generated=embeddings_generated,
            rows_inserted=rows_inserted,
            target_count=INSTALL_TARGET,
            elapsed_seconds=elapsed_seconds,
            message=message,
            reset=reset,
        )

    try:
        progress("conectando", 0, 0, "Conectando a Oracle Database")
        with get_connection() as connection:
            if reset:
                progress("eliminando tablas", 0, 0,
                         f"Eliminando {SALES_TABLE_NAME} y {TABLE_NAME}")
                reset_schema(connection)
            progress("creando tablas", 0, 0,
                     f"Creando {TABLE_NAME} y {SALES_TABLE_NAME} si hace falta")
            ensure_schema(connection)
            current_product_count = count_parts(connection)
            current_sale_count = count_sales(connection)
            if (
                not reset
                and current_product_count >= INVENTORY_TARGET
                and current_sale_count >= SALES_TARGET
            ):
                update_install_status(
                    ok=True,
                    job_id=job_id,
                    status="complete",
                    step="complete",
                    embeddings_generated=current_product_count + current_sale_count,
                    rows_inserted=current_product_count + current_sale_count,
                    target_count=INSTALL_TARGET,
                    part_count=current_product_count,
                    sale_count=current_sale_count,
                    elapsed_seconds=round(time.time() - started_at, 1),
                    message=f"{TABLE_NAME} y {SALES_TABLE_NAME} ya tienen filas de demo.",
                    reset=reset,
                    error=None,
                )
                return
            products = build_inventory_parts()
            if current_product_count < INVENTORY_TARGET:
                seed_parts(connection, progress)
            if count_sales(connection) < SALES_TARGET:
                seed_sales(connection, products, progress,
                           base_count=INVENTORY_TARGET)
            final_product_count = count_parts(connection)
            final_sale_count = count_sales(connection)
            final_total = final_product_count + final_sale_count
            update_install_status(
                ok=True,
                job_id=job_id,
                status="complete",
                step="complete",
                embeddings_generated=final_total,
                rows_inserted=final_total,
                target_count=INSTALL_TARGET,
                part_count=final_product_count,
                sale_count=final_sale_count,
                elapsed_seconds=round(time.time() - started_at, 1),
                message=f"Instalados {final_product_count} productos y {final_sale_count} filas de ventas.",
                reset=reset,
                error=None,
            )
    except Exception as exc:
        update_install_status(
            ok=False,
            job_id=job_id,
            status="failed",
            elapsed_seconds=round(time.time() - started_at, 1),
            error=str(exc),
            message=str(exc),
            reset=reset,
        )


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "CsvProductsVectorSearch/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(),
                         self.log_date_time_string(), format % args))

    def read_json(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length == 0:
            return {}
        return json.loads(self.rfile.read(content_length).decode("utf-8"))

    def send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_html(self) -> None:
        body = HTML.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def parse_optional_float(self, value: Any) -> float | None:
        if value in (None, "", "null"):
            return None
        return float(value)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_html()
            return
        if parsed.path == "/api/health":
            try:
                with get_connection() as connection:
                    self.send_json(health_payload(connection))
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)},
                               HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path == "/api/admin/install-status":
            self.send_json(current_install_status())
            return
        if parsed.path == "/api/search":
            params = parse_qs(parsed.query)
            query = params.get("q", [""])[0].strip()
            limit = int(params.get("limit", ["6"])[0])
            mode = params.get("mode", ["vector"])[0]
            max_distance = self.parse_optional_float(
                params.get("max_distance", [None])[0])
            if not query:
                self.send_json(
                    {"error": "Falta el parametro q"}, HTTPStatus.BAD_REQUEST)
                return
            self.handle_search(query, limit, include_vectors=params.get(
                "include_vectors", ["false"])[0].lower() == "true", mode=mode, max_distance=max_distance)
            return
        if parsed.path == "/api/sales/search":
            params = parse_qs(parsed.query)
            query = params.get("q", [""])[0].strip()
            limit = int(params.get("limit", ["6"])[0])
            if not query:
                self.send_json(
                    {"error": "Falta el parametro q"}, HTTPStatus.BAD_REQUEST)
                return
            self.handle_sales_search(query, limit)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/admin/install":
            try:
                payload = self.read_json()
                response = start_install_job(
                    reset=bool(payload.get("reset", False)))
                status = HTTPStatus.OK if response["ok"] else HTTPStatus.CONFLICT
                self.send_json(response, status)
            except json.JSONDecodeError:
                self.send_json(
                    {"ok": False, "error": "JSON invalido"}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)},
                               HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if path == "/api/sales/search":
            try:
                payload = self.read_json()
                query = str(payload.get("query", "")).strip()
                limit = int(payload.get("limit", 6))
                if not query:
                    self.send_json({"error": "Falta la consulta"},
                                   HTTPStatus.BAD_REQUEST)
                    return
                self.handle_sales_search(query, limit)
            except json.JSONDecodeError:
                self.send_json({"error": "JSON invalido"}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self.send_json({"error": str(exc)},
                               HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if path != "/api/search":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            payload = self.read_json()
            query = str(payload.get("query", "")).strip()
            limit = int(payload.get("limit", 6))
            include_vectors = bool(payload.get("include_vectors", False))
            mode = str(payload.get("mode", "vector"))
            max_distance = self.parse_optional_float(
                payload.get("max_distance"))
            if not query:
                self.send_json({"error": "Falta la consulta"},
                               HTTPStatus.BAD_REQUEST)
                return
            self.handle_search(query, limit, include_vectors, mode, max_distance)
        except json.JSONDecodeError:
            self.send_json({"error": "JSON invalido"}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self.send_json({"error": str(exc)},
                           HTTPStatus.INTERNAL_SERVER_ERROR)

    def handle_search(
        self,
        query: str,
        limit: int,
        include_vectors: bool = False,
        mode: str = "vector",
        max_distance: float | None = None,
    ) -> None:
        with get_connection() as connection:
            self.send_json(search_parts(
                connection, query, limit, include_vectors, mode, max_distance))

    def handle_sales_search(self, query: str, limit: int) -> None:
        with get_connection() as connection:
            self.send_json(search_sales(connection, query, limit))


def serve(host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), RequestHandler)
    print(f"Sirviendo busqueda vectorial de productos en http://{host}:{port}")
    print("REST endpoints: GET /api/health, POST /api/search, POST /api/sales/search, POST /api/admin/install")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDeteniendo servidor")
    finally:
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Demo de busqueda vectorial de productos y ventas para Oracle Database 26ai.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--reset", action="store_true",
                        help="Elimina y recrea las tablas de muestra antes de cargar datos.")
    parser.add_argument("--init-only", action="store_true",
                        help="Crea y carga las tablas, luego termina.")
    parser.add_argument("--auto-init", action="store_true",
                        help="Crea y carga las tablas antes de servir la aplicacion web.")
    args = parser.parse_args()

    try:
        if args.init_only or args.reset or args.auto_init:
            initialize_database(reset=args.reset)
        if args.init_only:
            with get_connection() as connection:
                print(f"{TABLE_NAME} inicializada con {
                      count_parts(connection)} productos.")
            return 0
        serve(args.host, args.port)
        return 0
    except oracledb.Error as exc:
        print(f"Error de Oracle: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
