# Demo FreeSQL Vector: busqueda semantica de productos y ventas

Este repositorio contiene una aplicacion practica para demostrar busqueda vectorial con Oracle Database 26ai en FreeSQL. La app carga un catalogo realista de productos desde `ventas_productos_realistas_1200.csv`, genera embeddings locales, los guarda en columnas `VECTOR(384, int8)` y permite consultar productos y ventas por significado.

El objetivo es que el laboratorio funcione aun en redes donde Hugging Face esta bloqueado. Por eso el modelo de embeddings ya viene incluido en el repositorio dentro de `modelo_local/`.

## Que demuestra

- Creacion de tablas Oracle con columnas nativas `VECTOR(384, int8)`.
- Carga de productos unicos desde un CSV de 1200 ventas.
- Carga de 1200 filas de ventas para buscar contexto comercial.
- Generacion local de embeddings con un modelo tipo Sentence Transformers.
- Comparacion entre busqueda literal con `INSTR` y busqueda vectorial semantica.
- Busqueda semantica con `vector_distance(..., cosine)`.
- Filtro de sensibilidad semantica desde la interfaz.
- Visualizacion de vectores de consulta y de filas en la pestana de detalles.
- Instalacion inicial de datos de demo en Oracle FreeSQL.

## Estructura principal

```text
app.py                              Aplicacion Python, API REST y UI web
ventas_productos_realistas_1200.csv Dataset de productos y ventas
modelo_local/                       Modelo local de embeddings incluido
requirements.txt                    Dependencias Python
.env.example                        Plantilla de conexion a Oracle FreeSQL
```

La app crea dos tablas de demo:

- `PRODUCTS`: catalogo unico de productos detectados por SKU.
- `PRODUCT_SALES`: ventas del CSV con contexto vectorizado por fila.

## Requisitos

- Python 3.11 o superior.
- Cuenta propia de FreeSQL.com o una base Oracle Database 26ai compatible con `VECTOR`.
- Usuario, password y DSN de la base.
- Acceso de red hacia la base de datos Oracle.

No se requiere acceso a Hugging Face durante el laboratorio porque `modelo_local/` ya esta incluido.

Opcionalmente, si tienes internet disponible, puedes probar un modelo multilingue
mas fuerte desde Hugging Face. Debe generar 384 dimensiones para ser compatible
con `VECTOR(384, int8)`. Por ejemplo:

```bash
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
EMBEDDING_FALLBACK_MODEL=modelo_local
```

Con acceso normal a Hugging Face, la app descarga ese modelo automaticamente la
primera vez que genera embeddings. Si ya descargaste el modelo una vez y necesitas
trabajar sin acceso a Hugging Face, agrega:

```bash
EMBEDDING_LOCAL_FILES_ONLY=1
```

Esto evita que la app intente consultar Hugging Face de nuevo y usa el cache
local normal de Hugging Face. Si quieres guardar ese cache dentro del proyecto,
define `HF_HOME=.cache/huggingface` antes de descargar el modelo. Si el modelo no
existe en cache, la app usa el fallback local. Cuando cambies de modelo, vuelve a
inicializar la base para regenerar todos los embeddings.

## Crear cuenta en FreeSQL

Cada participante debe crear o usar su propia cuenta de FreeSQL para trabajar en su propio esquema y poder inicializar los datos sin afectar a otros.

1. Abre `https://freesql.com/`.
2. Crea una cuenta o inicia sesion.
3. Localiza los datos de conexion de tu base Oracle 26ai.
4. Conserva estos valores para el archivo `.env`:
   - usuario
   - password
   - DSN o cadena de conexion

El DSN suele tener una forma similar a esta:

```bash
ORACLE_DSN="(description=(address=(protocol=tcps)(port=2484)(host=db.freesql.com))(connect_data=(service_name=26ai_un3c1)))"
```

El `service_name` puede variar segun tu instancia de FreeSQL.

## Descargar el repositorio

```bash
git clone https://github.com/Victor-123321/test-vectors.git
cd test-vectors
```

Si ya tienes el repositorio:

```bash
git pull
```

## Preparar el ambiente Python

En macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Configurar conexion a FreeSQL

Copia la plantilla:

```bash
cp .env.example .env
```

En Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Edita `.env` con tus credenciales:

```bash
ORACLE_USER=tu_usuario_freesql
ORACLE_PASSWORD=tu_password
ORACLE_DSN="(description=(address=(protocol=tcps)(port=2484)(host=db.freesql.com))(connect_data=(service_name=26ai_un3c1)))"
```

El archivo `.env` esta ignorado por git. No subas credenciales al repositorio.

## Inicializar los datos

Cada participante inicializa los datos en su propia instancia de FreeSQL. Para crear o reconstruir las tablas `PRODUCTS` y `PRODUCT_SALES`:

```bash
python app.py --reset --init-only
```

Este proceso:

1. Lee `ventas_productos_realistas_1200.csv`.
2. Detecta los productos unicos por SKU.
3. Elimina y recrea solo las tablas de demo en tu propio esquema.
4. Crea embeddings para productos y ventas usando `modelo_local/`.
5. Inserta los datos en Oracle.

La app enriquece el texto enviado al modelo con categoria, subcategoria, sinonimos e intenciones de busqueda en espanol. Si cambias el CSV o este texto de enriquecimiento, ejecuta de nuevo el comando con `--reset` para regenerar embeddings.

Tambien debes regenerar embeddings si cambias `EMBEDDING_MODEL`, porque las
distancias solo son comparables cuando los vectores fueron creados con el mismo
modelo.

## Ejecutar la aplicacion

```bash
python app.py --host 127.0.0.1 --port 8088
```

Abre:

```text
http://127.0.0.1:8088
```

Si quieres que la app intente inicializar los datos antes de arrancar el servidor:

```bash
python app.py --auto-init --host 127.0.0.1 --port 8088
```

## Como probar la demo

En la pestana **Buscar**, prueba consultas como:

- `tablet para clases lectura y entretenimiento`
- `mancuernas ajustables para entrenamiento en casa`
- `cojines decorativos con fundas lavables`
- `desodorante con proteccion de 48 horas`
- `linterna recargable para campamento`

Usa el selector **Literal / Vectorial** para comparar:

- **Literal**: busca coincidencias de texto con `INSTR`, parecido a un `LIKE`.
- **Vectorial**: convierte la consulta en embedding y ordena por distancia coseno.

Usa el selector **Sensibilidad semantica** para comparar:

- **Estricta**: muestra resultados mas cercanos semanticamente.
- **Balanceada**: punto medio recomendado para la demo.
- **Amplia**: permite resultados mas lejanos para explorar similitud semantica.

En la pestana **Ventas**, prueba consultas orientadas a contexto comercial:

- `ventas de electronicos para clases y entretenimiento`
- `productos deportivos vendidos en cantidad`
- `articulos de hogar para decoracion`
- `cuidado personal e higiene`
- `productos de camping y emergencias`

En la pestana **Detalles**, revisa el vector de consulta, los vectores de filas y el SQL base usado para explicar la mecanica a la audiencia.

## API REST

Estado general:

```bash
curl http://127.0.0.1:8088/api/health
```

Buscar productos:

```bash
curl -X POST http://127.0.0.1:8088/api/search \
  -H "Content-Type: application/json" \
  -d '{"query":"tablet para clases lectura y entretenimiento","limit":5,"max_distance":0.58}'
```

Buscar ventas:

```bash
curl -X POST http://127.0.0.1:8088/api/sales/search \
  -H "Content-Type: application/json" \
  -d '{"query":"ventas de electronicos para clases y entretenimiento","limit":5}'
```

Reinicializar datos desde la API:

```bash
curl -X POST http://127.0.0.1:8088/api/admin/install \
  -H "Content-Type: application/json" \
  -d '{"reset":true}'
```

Consultar progreso de instalacion:

```bash
curl http://127.0.0.1:8088/api/admin/install-status
```

## SQL principal

La busqueda de productos se basa en distancia coseno contra el embedding de la consulta:

```sql
select *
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
where rownum <= :result_limit
```

La busqueda de ventas usa el mismo patron, pero sobre `PRODUCT_SALES` y un `join` con `PRODUCTS` para mostrar el nombre y categoria del producto.

## Notas para el facilitador

- El demo busca por significado, no solamente por coincidencia exacta de palabras.
- Los precios, fechas y cantidades siguen siendo datos relacionales; conviene filtrarlos con SQL tradicional cuando se requieran condiciones numericas.
- Los embeddings se guardan como `int8` para mantener el laboratorio ligero.
- Cada participante trabaja en su propio esquema de FreeSQL, por lo que las tablas de demo quedan aisladas por cuenta.
- Si el CSV cambia, la app recalcula el numero esperado de productos y ventas al iniciar.

## Solucion de problemas

Si falta configuracion de Oracle, revisa que `.env` exista y tenga:

```bash
ORACLE_USER=...
ORACLE_PASSWORD=...
ORACLE_DSN=...
```

Si el puerto esta ocupado, usa otro:

```bash
python app.py --host 127.0.0.1 --port 8090
```

Si aparece un error de red hacia la base, valida el DSN, las credenciales y que tu red permita la salida hacia FreeSQL por TCPS.
