"""Monitor en vivo de las dos PC del clúster: GPU (uso, memoria, temperatura, potencia) y CPU.

Sirve http://<esta-PC>:8791 en la red local. Esta PC se lee con nvidia-smi y psutil; DAKE-PC con dos conexiones SSH
que quedan abiertas y emiten una línea cada 2 s (nvidia-smi -l y un bucle de PowerShell para la CPU).

    .venv/Scripts/python.exe scripts/monitor.py
"""
# ─────────────────────────────  Imports  ─────────────────────────────
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psutil

# ─────────────────────────────  Config  ──────────────────────────────
PUERTO = 8791
REMOTO = "dake-pc"
CONSULTA = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
NVIDIA = ["nvidia-smi", f"--query-gpu={CONSULTA}", "--format=csv,noheader,nounits", "-l", "2"]
CPU_REMOTA = "while ($true) { (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; Start-Sleep 2 }"
ESTADO = {"local": {"nombre": "Esta PC (Ryzen 9 5900HS)"}, "dake-pc": {"nombre": "DAKE-PC (i5-11400F)"}}


# ─────────────────────────────  Lectura  ─────────────────────────────
def _gpu(linea):
    n, uso, mem, total, temp, pot, lim = [v.strip() for v in linea.split(",")]
    num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None
    return {"gpu": n, "uso": num(uso), "mem": num(mem), "mem_total": num(total), "temp": num(temp),
            "potencia": num(pot), "limite": num(lim), "visto": time.time()}


def _seguir(comando, clave, campo):
    while True:
        try:
            proceso = subprocess.Popen(comando, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            for linea in proceso.stdout:
                linea = linea.strip()
                if not linea:
                    continue
                if campo == "gpu":
                    ESTADO[clave].update(_gpu(linea))
                else:
                    ESTADO[clave].update(cpu=float(linea.replace(",", ".")), visto_cpu=time.time())
        except Exception as e:
            ESTADO[clave]["error"] = str(e)
        time.sleep(3)


def _cpu_local():
    while True:
        ESTADO["local"].update(cpu=psutil.cpu_percent(interval=2), visto_cpu=time.time())


def arrancar():
    hilos = [(_seguir, (NVIDIA, "local", "gpu")), (_cpu_local, ()),
             (_seguir, (["ssh", REMOTO, " ".join(NVIDIA)], "dake-pc", "gpu")),
             (_seguir, (["ssh", REMOTO, CPU_REMOTA], "dake-pc", "cpu"))]
    for funcion, argumentos in hilos:
        threading.Thread(target=funcion, args=argumentos, daemon=True).start()


# ─────────────────────────────  Página  ──────────────────────────────
PAGINA = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Monitor del clúster</title>
<style>
:root{--fondo:#0f141b;--tarjeta:#171e28;--borde:#263142;--texto:#e6edf3;--suave:#8b98a9;--gpu:#3fb950;--cpu:#58a6ff;--mem:#d29922}
*{box-sizing:border-box}body{margin:0;background:var(--fondo);color:var(--texto);font:15px/1.45 system-ui,Segoe UI,sans-serif}
main{max-width:900px;margin:0 auto;padding:24px 16px}h1{font-size:20px;margin:0 0 4px}p{margin:0;color:var(--suave)}
.rejilla{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin-top:16px}
.tarjeta{background:var(--tarjeta);border:1px solid var(--borde);border-radius:10px;padding:16px}
h2{font-size:16px;margin:0}.gpu{color:var(--suave);font-size:13px;margin-bottom:12px}
.metrica{margin-top:12px}.cab{display:flex;justify-content:space-between;font-variant-numeric:tabular-nums}
.cab b{font-size:20px}.barra{height:12px;background:#0b1016;border-radius:6px;overflow:hidden;border:1px solid var(--borde);margin-top:4px}
.barra>i{display:block;height:100%;transition:width .5s}.datos{display:flex;gap:16px;margin-top:12px;color:var(--suave);font-size:13px;font-variant-numeric:tabular-nums}
.caida{color:#f85149;font-size:13px;margin-top:8px}
</style></head><body><main>
<h1>Monitor del clúster</h1><p id="sub">Cargando…</p><div class="rejilla" id="pcs"></div>
<p style="margin-top:12px;font-size:12px">Se actualiza cada 2 s. La recuperación de símbolos y las huellas corren en CPU; las GPU solo trabajan al entrenar.</p>
</main><script>
const barra=(etq,val,max,color,txt)=>`<div class="metrica"><div class="cab"><span>${etq}</span><b>${txt}</b></div>
<div class="barra"><i style="width:${max?Math.min(100,100*val/max):0}%;background:${color}"></i></div></div>`;
async function actualizar(){
  try{
    const e=await (await fetch("/estado",{cache:"no-store"})).json(), ahora=Date.now()/1000;
    document.getElementById("pcs").innerHTML=Object.values(e).map(m=>{
      const viejo=!m.visto||ahora-m.visto>10;
      return `<div class="tarjeta"><h2>${m.nombre}</h2><div class="gpu">${m.gpu||"GPU sin datos"}</div>
      ${barra("GPU",m.uso||0,100,"var(--gpu)",m.uso==null?"–":Math.round(m.uso)+" %")}
      ${barra("Memoria de video",m.mem||0,m.mem_total||1,"var(--mem)",m.mem==null?"–":(m.mem/1024).toFixed(1)+" / "+(m.mem_total/1024).toFixed(1)+" GB")}
      ${barra("CPU",m.cpu||0,100,"var(--cpu)",m.cpu==null?"–":Math.round(m.cpu)+" %")}
      <div class="datos"><span>🌡 ${m.temp==null?"–":m.temp+" °C"}</span><span>⚡ ${m.potencia==null?"–":Math.round(m.potencia)+(m.limite?" / "+Math.round(m.limite):"")+" W"}</span></div>
      ${viejo?'<div class="caida">Sin datos recientes de esta PC</div>':""}</div>`}).join("");
    document.getElementById("sub").textContent="Actualizado "+new Date().toLocaleTimeString();
  }catch(err){document.getElementById("sub").textContent="Sin conexión con la PC principal…";}
}
actualizar();setInterval(actualizar,2000);
</script></body></html>"""


class Manejador(BaseHTTPRequestHandler):
    def do_GET(self):
        cuerpo, tipo = ((json.dumps(ESTADO, ensure_ascii=False).encode(), "application/json")
                        if self.path.startswith("/estado") else (PAGINA.encode(), "text/html; charset=utf-8"))
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def log_message(self, *args):
        pass


# ─────────────────────────────  Entry  ───────────────────────────────
if __name__ == "__main__":
    arrancar()
    ThreadingHTTPServer(("0.0.0.0", PUERTO), Manejador).serve_forever()
