# Portfolio Optimization Service

Servicio REST en Python para estimar portafolios óptimos a partir de retornos diarios.

## Método de optimización

Se utiliza **optimización media-varianza (Markowitz)**:

- **Objetivo**: maximizar el retorno esperado del portafolio.
- **Métrica de riesgo**: volatilidad (desviación estándar) de los retornos diarios del portafolio.
- **Restricciones**:
  - Suma de pesos = 1 (fully invested)
  - Pesos ≥ 0 (no short-selling)
  - Peso individual ≤ `max_weight`
  - Volatilidad diaria del portafolio ≤ `risk_level`

El problema se formula en CVXPY con la restricción convexa equivalente
`wᵀΣw ≤ risk_level²` y se resuelve con CLARABEL (SCS como respaldo).

### Por qué este método

- Encaja de forma directa con los parámetros del servicio: `risk_level` es un tope de riesgo y `max_weight` es un tope de concentración.
- Maximizar retorno sujeto a un presupuesto de riesgo es un problema convexo, así que la solución es un óptimo global.
- La volatilidad es fácil de interpretar y se estima solo con el CSV de retornos diarios.
- No requiere opiniones de mercado adicionales, a diferencia de Black-Litterman.

## Uso

### Endpoint

```
POST /optimize-portfolio
```

**Content-Type**: `multipart/form-data`

**Parámetros**:

- `file`: CSV de retornos diarios. El formato principal es ancho: header = tickers, filas = fechas. Si la primera columna es fecha/`fecha`/índice, se ignora. También se acepta el formato transpuesto (`ticker` en la primera columna y fechas en el header), separadores `,` `;` o tab, y filas con valores faltantes (se descartan).
- `risk_level` (float): volatilidad diaria máxima permitida, en la misma escala que los retornos del CSV (`0.01` = 1% diario).
- `max_weight` (float): peso máximo por activo (`0 < max_weight ≤ 1`).

`risk_level=1.0` es un tope muy holgado en volatilidad diaria; en ese caso el resultado se acerca al portafolio de máximo retorno sujeto solo a `max_weight`.

### Ejemplo CURL

```bash
curl -X POST https://portfolio-optimizer-h0tm.onrender.com/optimize-portfolio \
  -F "file=@sample_returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

### Respuesta

```json
{
  "optimal_portfolio": {
    "AAPL": 0.15,
    "MSFT": 0.15,
    "GOOGL": 0.15,
    "META": 0.15,
    "NVDA": 0.15,
    "JPM": 0.15,
    "XOM": 0.1
  }
}
```

Los activos con peso 0 se omiten. Si las restricciones son infactibles, la API responde `400` con el motivo (por ejemplo, `max_weight` insuficiente para 100% invertido, o `risk_level` por debajo de la volatilidad mínima alcanzable).

## Instalación local

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Documentación interactiva local: `http://localhost:8000/docs`

Documentación del servicio desplegado: `https://portfolio-optimizer-h0tm.onrender.com/docs`

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Despliegue

El servicio se empaqueta con el `Dockerfile` y se publica en Render con `render.yaml`.

Render construye la imagen, arranca Uvicorn en `0.0.0.0` y usa el puerto de la variable `PORT`. El health check es `GET /health`.

Para desplegar:

1. En [Render](https://dashboard.render.com), crea un Blueprint y conecta `https://github.com/pacoguevara/portfolio-optimizer`.
2. Confirma el plan `free` y despliega.

URL pública: `https://portfolio-optimizer-h0tm.onrender.com`

En el plan gratuito el servicio se duerme tras 15 minutos sin tráfico; la primera petición puede tardar alrededor de un minuto.

Para probar la imagen en local:

```bash
docker build -t portfolio-optimizer .
docker run --rm -p 8000:8000 portfolio-optimizer
```

Comando de arranque del contenedor:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

## Notas

- Los retornos se asumen diarios. `risk_level` se interpreta como volatilidad diaria.
- Hace falta `n_assets * max_weight ≥ 1` para poder invertir el 100% del portafolio.
- La covarianza muestral se simetriza y se proyecta a semidefinida positiva antes de optimizar.
- Se ignoran columnas de fecha, índice de filas y seriales de Excel. Un ticker llamado `TIME` o `DATE` se conserva si contiene retornos numéricos.
- Los tickers duplicados, los valores `inf` y los archivos de más de 5 MB se rechazan con `400`.
- `risk_level` debe ser finito, positivo y no mayor que `1000000`.
