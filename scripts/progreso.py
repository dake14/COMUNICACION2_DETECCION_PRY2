"""Barra de progreso del reentreno con ISI graduada, en http://<esta-PC>:8790 (se ve desde la red local).

Cada etapa se da por terminada cuando aparece (o se reescribe después del arranque) el archivo que produce; la etapa
en curso se estima con lo que tardó la vez anterior. No toca el reentreno: solo mira archivos.

    .venv/Scripts/python.exe scripts/progreso.py
"""
# ─────────────────────────────  Imports  ─────────────────────────────
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# ─────────────────────────────  Config  ──────────────────────────────
RAIZ = Path(__file__).resolve().parents[1]
LOG = RAIZ / "results/familias_isi/reentreno2.log"
PUERTO = 8790
F = RAIZ / "results/familias"
ETAPAS = [  # nombre, archivo que la cierra, minutos estimados, ¿debe ser posterior al arranque?
    ("Enrutador de familias (RTX)", F / "modelo/info.json", 2, False),
    ("Símbolos del entreno graduado", F / "especialistas_familia/simbolos_entreno.npz", 8, False),
    ("Especialista QAM/APSK (RTX)", F / "especialistas_familia/especialista_qam+apsk.pt", 3, True),
    ("Huellas · entreno", F / "integracion/huellas_entreno.npz", 7.9, True),
    ("Huellas · evaluación", F / "integracion/huellas_evaluacion.npz", 11.4, True),
    ("Huellas · banco de la curva", F / "integracion/huellas_isi.npz", 9.2, True),
    ("Ajuste a la constelación · entreno", F / "desconocidas/mediciones_entreno.npz", 17, True),
    ("Calibrar decisor y evaluar", F / "integracion/resumen.json", 4, True),
    ("Curva ISI y comparación", RAIZ / "results/familias_isi/comparacion.json", 3, True),
]


# ─────────────────────────────  Estado  ──────────────────────────────
def estado():
    inicio = os.stat(LOG).st_ctime if LOG.exists() else time.time()
    filas, previo, terminadas = [], inicio, 0
    en_curso = None
    for nombre, archivo, minutos, posterior in ETAPAS:
        hecho = archivo.exists() and (not posterior or archivo.stat().st_mtime >= inicio)
        if hecho:
            fin = archivo.stat().st_mtime
            filas.append({"nombre": nombre, "estado": "hecho", "fraccion": 1.0,
                          "detalle": time.strftime("%H:%M", time.localtime(fin))})
            previo, terminadas = max(previo, fin), terminadas + 1
        elif en_curso is None:
            transcurrido = (time.time() - previo) / 60
            en_curso = min(transcurrido / minutos, 0.97)
            filas.append({"nombre": nombre, "estado": "en curso", "fraccion": en_curso,
                          "detalle": f"{transcurrido:.0f} de ~{minutos:.0f} min"})
        else:
            filas.append({"nombre": nombre, "estado": "pendiente", "fraccion": 0.0, "detalle": f"~{minutos:.0f} min"})
    total = sum(m for _, _, m, _ in ETAPAS)
    hecho_min = sum(m * f["fraccion"] for (_, _, m, _), f in zip(ETAPAS, filas))
    restante = total - hecho_min
    log = LOG.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:] if LOG.exists() else []
    terminado = terminadas == len(ETAPAS)
    return {"etapas": filas, "fraccion": 1.0 if terminado else hecho_min / total, "terminado": terminado,
            "restante_min": 0 if terminado else round(restante),
            "fin_estimado": time.strftime("%H:%M", time.localtime(time.time() + restante * 60)),
            "ahora": time.strftime("%H:%M:%S"), "log": log}


# ─────────────────────────────  Página  ──────────────────────────────
PAGINA = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Reentreno ISI</title>
<style>
:root{--fondo:#0f141b;--tarjeta:#171e28;--borde:#263142;--texto:#e6edf3;--suave:#8b98a9;--verde:#3fb950;--azul:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--fondo);color:var(--texto);font:15px/1.45 system-ui,Segoe UI,sans-serif}
main{max-width:760px;margin:0 auto;padding:24px 16px}h1{font-size:20px;margin:0 0 4px}p{margin:0;color:var(--suave)}
.tarjeta{background:var(--tarjeta);border:1px solid var(--borde);border-radius:10px;padding:16px;margin-top:16px}
.barra{height:14px;background:#0b1016;border-radius:7px;overflow:hidden;border:1px solid var(--borde)}
.barra>i{display:block;height:100%;background:var(--azul);transition:width .6s}
.grande{font-size:32px;font-weight:600;font-variant-numeric:tabular-nums}
.fila{display:grid;grid-template-columns:22px 1fr 110px;gap:10px;align-items:center;padding:7px 0;border-top:1px solid var(--borde)}
.fila:first-child{border-top:0}.fila .barra{height:6px;grid-column:2/4}.det{color:var(--suave);text-align:right;font-variant-numeric:tabular-nums}
.hecho i{background:var(--verde)}.pendiente{opacity:.55}pre{margin:0;color:var(--suave);white-space:pre-wrap;font-size:12px}
</style></head><body><main>
<h1>Reentreno con ISI graduada</h1><p id="sub">Cargando…</p>
<div class="tarjeta"><div class="grande" id="pct">–</div><div class="barra"><i id="total" style="width:0"></i></div>
<p id="eta" style="margin-top:8px"></p></div>
<div class="tarjeta" id="etapas"></div>
<div class="tarjeta"><p style="margin-bottom:6px">Últimas líneas del registro</p><pre id="log"></pre></div>
<p style="margin-top:12px;font-size:12px">La etapa en curso se estima por lo que tardó la vez anterior.</p>
</main><script>
const ICONO={"hecho":"✓","en curso":"●","pendiente":"○"};
async function actualizar(){
  try{
    const e=await (await fetch("/estado",{cache:"no-store"})).json();
    document.getElementById("pct").textContent=Math.round(e.fraccion*100)+" %";
    document.getElementById("total").style.width=(e.fraccion*100)+"%";
    document.getElementById("eta").textContent=e.terminado?"Terminado.":"Faltan ~"+e.restante_min+" min · fin estimado "+e.fin_estimado;
    document.getElementById("sub").textContent="Actualizado "+e.ahora;
    document.getElementById("etapas").innerHTML=e.etapas.map(s=>`<div class="fila ${s.estado==="hecho"?"hecho":s.estado==="pendiente"?"pendiente":""}">
      <span>${ICONO[s.estado]}</span><span>${s.nombre}</span><span class="det">${s.detalle}</span>
      <div class="barra"><i style="width:${s.fraccion*100}%"></i></div></div>`).join("");
    document.getElementById("log").textContent=e.log.join("\\n");
  }catch(err){document.getElementById("sub").textContent="Sin conexión con la PC principal…";}
}
actualizar();setInterval(actualizar,3000);
</script></body></html>"""


class Manejador(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/estado"):
            cuerpo, tipo = json.dumps(estado(), ensure_ascii=False).encode(), "application/json"
        else:
            cuerpo, tipo = PAGINA.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def log_message(self, *args):
        pass


# ─────────────────────────────  Entry  ───────────────────────────────
if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PUERTO), Manejador).serve_forever()
