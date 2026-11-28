#!/usr/bin/env bash
# Clúster Dask de dos PC para las etapas por archivo (huellas, símbolos, mediciones). Ver src/cluster.py.
#
#   scripts/cluster.sh iniciar     # actualiza DAKE-PC (git + modelos), arranca coordinador y trabajadores
#   COM2_DASK=tcp://192.168.68.59:8786 .venv/Scripts/python.exe -m experiments.exp_f2_integracion --etapa huellas
#   scripts/cluster.sh detener
#
# Requisitos: `ssh dake-pc` con llave, el repo en ~/proyectocom22 de DAKE-PC con su .venv y los bancos en data/banco.
# Los modelos de results/ no están todos en git: se copian en cada inicio, y los trabajadores se reinician para que
# no queden con modelos viejos en memoria.
set -euo pipefail
cd "$(dirname "$0")/.."

REMOTO=dake-pc
IP_LOCAL=192.168.68.59
IP_REMOTO=192.168.68.60
PUERTO=8786
LOCALES=${LOCALES:-12}       # procesos en esta PC (Ryzen 9 5900HS, 16 hilos)
REMOTOS=${REMOTOS:-10}       # procesos en DAKE-PC (i5-11400F, 12 hilos)
LOGS=results/cluster
RAIZ_WIN=$(cygpath -w "$PWD")

sincronizar() {
    local rama
    rama=$(git rev-parse --abbrev-ref HEAD)
    if [ -n "$(git status --porcelain --untracked-files=no -- src experiments)" ]; then
        echo "Hay cambios sin commit en src/ o experiments/: DAKE-PC correría otro código. Haz commit y push antes." >&2
        exit 1
    fi
    git push -q github "$rama"
    ssh "$REMOTO" "cd \$HOME\\proyectocom22; git fetch -q origin; git checkout -q $rama; git reset -q --hard origin/$rama; git log --oneline -1"
    # modelos: todo lo que no es caché (.npz) en las carpetas que leen los trabajadores
    local paquete
    paquete=$(mktemp -d)/modelos.tar
    tar -cf "$paquete" --exclude='*.npz' --exclude='*.log' results/familias results/cascada/modelos_robustos
    scp -q "$paquete" "$REMOTO:proyectocom22/modelos.tar"
    ssh "$REMOTO" "cd \$HOME\\proyectocom22; tar -xf modelos.tar; Remove-Item modelos.tar"
    rm -f "$paquete"
    echo "DAKE-PC sincronizada con $(git rev-parse --short HEAD) y los modelos de results/."
}

iniciar() {
    mkdir -p "$LOGS"
    sincronizar
    PYTHONPATH="$RAIZ_WIN" nohup .venv/Scripts/dask.exe scheduler --host "$IP_LOCAL" --port "$PUERTO" \
        --dashboard-address :8787 > "$LOGS/coordinador.log" 2>&1 &
    sleep 5
    PYTHONPATH="$RAIZ_WIN" nohup .venv/Scripts/dask.exe worker "tcp://$IP_LOCAL:$PUERTO" --nworkers "$LOCALES" \
        --nthreads 1 --memory-limit 0 --name local > "$LOGS/trabajador_local.log" 2>&1 &
    nohup ssh "$REMOTO" "cd \$HOME\\proyectocom22; \$env:PYTHONPATH = (Get-Location).Path; .venv\\Scripts\\dask.exe worker tcp://$IP_LOCAL:$PUERTO --nworkers $REMOTOS --nthreads 1 --host $IP_REMOTO --memory-limit 0 --name dake-pc" \
        > "$LOGS/trabajador_dake.log" 2>&1 &
    COM2_DASK="tcp://$IP_LOCAL:$PUERTO" .venv/Scripts/python.exe -c "
import time
from dask.distributed import Client
c = Client('tcp://$IP_LOCAL:$PUERTO', timeout='30s')
c.wait_for_workers($LOCALES + $REMOTOS, timeout=180)
print('clúster listo:', len(c.ncores()), 'trabajadores; panel en http://localhost:8787')
"
    echo "Usar con: COM2_DASK=tcp://$IP_LOCAL:$PUERTO"
}

detener() {
    .venv/Scripts/python.exe -c "
from dask.distributed import Client
try:
    Client('tcp://$IP_LOCAL:$PUERTO', timeout='5s').shutdown()
except Exception as e:
    print('sin coordinador:', e)
" || true
    ssh "$REMOTO" "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'dask' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" || true
    echo "Clúster detenido."
}

case "${1:-}" in
    iniciar) iniciar ;;
    sincronizar) sincronizar ;;
    detener) detener ;;
    *) echo "uso: scripts/cluster.sh iniciar|sincronizar|detener" >&2; exit 2 ;;
esac
