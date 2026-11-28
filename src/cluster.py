"""Reparto opcional del trabajo por archivo entre varias PC con Dask.

Si la variable ``COM2_DASK`` vale ``tcp://<ip>:8786``, ``activar()`` conecta con ese coordinador y hace que todo
``joblib.Parallel`` de los experimentos mande sus tareas a los trabajadores del clúster (todos sus núcleos, sin
importar el ``n_jobs`` pedido). Sin la variable no hace nada y todo corre en esta PC como siempre.

Cada trabajador debe arrancar en la raíz del repo, con el mismo commit y los mismos bancos en ``data/banco``:
las rutas son relativas. ``scripts/cluster.ps1`` arranca el coordinador y los trabajadores de las dos PC.
"""
# ─────────────────────────────  Imports  ─────────────────────────────
import os

import joblib

# ─────────────────────────────  Config  ──────────────────────────────
VARIABLE = "COM2_DASK"
_CLIENTE = {}


# ─────────────────────────────  Activar  ─────────────────────────────
def activar():
    direccion = os.environ.get(VARIABLE)
    if not direccion or "cliente" in _CLIENTE:
        return _CLIENTE.get("cliente")
    from dask.distributed import Client
    cliente = Client(direccion, timeout="20s")
    joblib.parallel_config(backend="dask")  # sin «with»: queda activo para el resto del proceso
    _CLIENTE["cliente"] = cliente
    nucleos = cliente.ncores()
    print(f"clúster {direccion}: {len(nucleos)} trabajadores, {sum(nucleos.values())} núcleos", flush=True)
    return cliente
