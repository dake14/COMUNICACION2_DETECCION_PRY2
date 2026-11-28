const $ = (id) => document.getElementById(id);
const COLOR = { fondo: "#111a2c", rejilla: "#1b2740", eje: "#2d3d5c", texto: "#7486a3", i: "56,189,248", q: "240,97,74" };
const ESTADO = { datos: null };

// ─────────────────────────────  Lienzo  ─────────────────────────────
function lienzo(canvas) {
  const caja = canvas.getBoundingClientRect();
  const escala = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(caja.width * escala));
  canvas.height = Math.max(1, Math.round(caja.height * escala));
  const g = canvas.getContext("2d");
  g.setTransform(escala, 0, 0, escala, 0, 0);
  g.fillStyle = COLOR.fondo;
  g.fillRect(0, 0, caja.width, caja.height);
  return { g, ancho: caja.width, alto: caja.height };
}

function escalas({ ancho, alto }, xMin, xMax, yMin, yMax) {
  const area = { izq: 36, der: ancho - 16, arr: 8, aba: alto - 20 };
  return {
    area,
    x: (v) => area.izq + ((v - xMin) / (xMax - xMin)) * (area.der - area.izq),
    y: (v) => area.aba - ((v - yMin) / (yMax - yMin)) * (area.aba - area.arr),
  };
}

function linea(g, x1, y1, x2, y2, color) {
  g.strokeStyle = color;
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(Math.round(x1) + 0.5, Math.round(y1) + 0.5);
  g.lineTo(Math.round(x2) + 0.5, Math.round(y2) + 0.5);
  g.stroke();
}

function texto(g, t, x, y, alineacion = "center") {
  g.fillStyle = COLOR.texto;
  g.font = "11px Segoe UI, system-ui, sans-serif";
  g.textAlign = alineacion;
  g.textBaseline = "middle";
  g.fillText(t, x, y);
}

function marco(id, xMin, xMax, yMin, yMax, marcasX, marcasY, formatoX = String) {
  const contexto = lienzo($(id));
  const { g } = contexto;
  const e = escalas(contexto, xMin, xMax, yMin, yMax);
  for (const v of marcasY) {
    linea(g, e.area.izq, e.y(v), e.area.der, e.y(v), v === 0 ? COLOR.eje : COLOR.rejilla);
    texto(g, String(v), e.area.izq - 6, e.y(v), "right");
  }
  for (const v of marcasX) {
    linea(g, e.x(v), e.area.arr, e.x(v), e.area.aba, COLOR.rejilla);
    texto(g, formatoX(v), e.x(v), e.area.aba + 11);
  }
  g.save();
  g.beginPath();
  g.rect(e.area.izq, e.area.arr, e.area.der - e.area.izq, e.area.aba - e.area.arr);
  g.clip();
  return { g, e };
}

function curva(g, e, valores, xs, rgb, alfa = 0.9, grosor = 1.4) {
  g.strokeStyle = `rgba(${rgb},${alfa})`;
  g.lineWidth = grosor;
  g.beginPath();
  valores.forEach((y, i) => (i ? g.lineTo(e.x(xs(i)), e.y(y)) : g.moveTo(e.x(xs(i)), e.y(y))));
  g.stroke();
}

function marcas(maximo, n = 4) {
  const paso = Math.pow(10, Math.floor(Math.log10(maximo / n)));
  const bueno = [1, 2, 5, 10].map((m) => m * paso).find((p) => maximo / p <= n + 1);
  return Array.from({ length: Math.floor(maximo / bueno) + 1 }, (_, k) => k * bueno);
}

const compacto = (v) => (v >= 1000 ? `${(v / 1000).toLocaleString("es")}k` : String(v));
const porcentaje = (v) => `${(v * 100).toFixed(1)} %`;
const nombre = (m) => ({ DESCONOCIDA: "Desconocida", INDETERMINADA: "Sin decidir" })[m] || m;

// ─────────────────────────────  Gráficas  ───────────────────────────
function dibujarConstelacion(d) {
  const fuente = d.constelacion || d.entrada;
  const { g, e } = marco("c-constelacion", -2.2, 2.2, -2.2, 2.2, [-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2]);
  g.globalCompositeOperation = "lighter";
  g.fillStyle = `rgba(${COLOR.i},0.45)`;
  fuente.x.forEach((x, i) => g.fillRect(e.x(x) - 1.2, e.y(fuente.y[i]) - 1.2, 2.4, 2.4));
  g.restore();
  $("p-constelacion").textContent = d.constelacion
    ? `${fuente.x.length.toLocaleString("es")} símbolos recuperados`
    : "No se recuperaron símbolos: se muestran las muestras de entrada";
}

function dibujarSenal(s) {
  const n = s.tiempo.i.length;
  let m = marco("c-tiempo", 0, n - 1, -2.5, 2.5, marcas(n), [-2, 0, 2]);
  curva(m.g, m.e, s.tiempo.i, (i) => i, COLOR.i);
  curva(m.g, m.e, s.tiempo.q, (i) => i, COLOR.q);
  m.g.restore();

  const f = s.espectro.f;
  m = marco("c-espectro", -0.5, 0.5, -80, 3, [-0.5, -0.25, 0, 0.25, 0.5], [-80, -60, -40, -20, 0]);
  curva(m.g, m.e, s.espectro.db, (i) => f[i], COLOR.i);
  m.g.restore();

  const largo = s.envolvente.n;
  const tope = Math.max(2.5, Math.ceil(Math.max(...s.envolvente.v) * 2) / 2);
  m = marco("c-envolvente", 0, largo, 0, tope, marcas(largo), [0, 1, 2], compacto);
  curva(m.g, m.e, s.envolvente.v, (i) => i * s.envolvente.paso, COLOR.i, 0.8, 1);
  m.g.restore();
  m = marco("c-frecuencia", 0, largo, -0.5, 0.5, marcas(largo), [-0.5, 0, 0.5], compacto);
  curva(m.g, m.e, s.frecuencia.v, (i) => i * s.frecuencia.paso, COLOR.q, 0.8, 1);
  m.g.restore();
}

function dibujarOjo(id, trazas, tiempo, rgb) {
  const { g, e } = marco(id, -1, 1, -2, 2, [-1, -0.5, 0, 0.5, 1], [-2, -1, 0, 1, 2], (v) => (v ? `${v}T` : "0"));
  g.globalCompositeOperation = "lighter";
  for (const t of trazas) curva(g, e, t, (i) => tiempo[i], rgb, 0.18, 1);
  g.restore();
}

function dibujarTodo() {
  const d = ESTADO.datos;
  if (!d) return;
  dibujarConstelacion(d);
  dibujarSenal(d.senal);
  $("panel-ojo").hidden = !d.ojo;
  if (d.ojo) {
    dibujarOjo("c-ojo-i", d.ojo.i, d.ojo.t, COLOR.i);
    dibujarOjo("c-ojo-q", d.ojo.q, d.ojo.t, COLOR.q);
  }
}

// ─────────────────────────────  Textos  ─────────────────────────────
function pintarDecision(d) {
  const dec = d.decision;
  $("modulacion").textContent = nombre(dec.modulacion);
  const partes = [];
  if (dec.confianza != null) partes.push(`Confianza ${porcentaje(dec.confianza)}`);
  if (dec.modulacion === "INDETERMINADA" && dec.mas_probable) partes.push(`Más probable: ${dec.mas_probable}`);
  const alternativas = (dec.tambien_puede_ser || []).map((a) => `${nombre(a.nombre)} (${porcentaje(a.probabilidad)})`);
  if (alternativas.length) partes.push(`También puede ser ${alternativas.join(", ")}`);
  if (dec.misma_senal_que?.length) partes.push(`Indistinguible de ${dec.misma_senal_que.join(", ")}`);
  if (d.aviso) partes.push(d.aviso);
  $("detalle").textContent = partes.join(" · ");

  const e = d.etapas;
  const filas = e ? [
    ["SNR estimada", e.snr_db == null ? "n/d" : `${e.snr_db} dB`],
    ["Muestras por símbolo", e.sps],
    ["Símbolos", e.simbolos.toLocaleString("es")],
    ["Tiempo de análisis", `${e.tiempo_ms} ms`],
  ] : [["Muestras", d.muestras_analizadas.toLocaleString("es")]];
  $("datos").replaceChildren(...filas.map(([a, b]) => {
    const fila = document.createElement("div");
    const dt = document.createElement("dt");
    dt.textContent = a;
    const dd = document.createElement("dd");
    dd.textContent = b;
    fila.append(dt, dd);
    return fila;
  }));
}

function pintarProbabilidades(d) {
  const lista = (d.probabilidades || []).filter((p) => p.valor >= 0.01).slice(0, 8);
  const maximo = Math.max(...lista.map((p) => p.valor), 0);
  $("probabilidades").replaceChildren(...lista.map((p) => {
    const li = document.createElement("li");
    li.classList.toggle("elegida", p.valor === maximo);
    const n = document.createElement("span");
    n.className = "nombre";
    n.textContent = nombre(p.nombre);
    const pista = document.createElement("span");
    pista.className = "pista";
    const relleno = document.createElement("span");
    relleno.className = "relleno";
    relleno.style.width = `${p.valor * 100}%`;
    pista.append(relleno);
    const v = document.createElement("span");
    v.className = "valor";
    v.textContent = porcentaje(p.valor);
    li.append(n, pista, v);
    return li;
  }));
}

// ─────────────────────────────  Flujo  ──────────────────────────────
function ponerEstado(t) {
  $("estado").textContent = t;
}

async function analizar(archivo) {
  if (!archivo) return;
  $("error").hidden = true;
  ponerEstado(`Analizando ${archivo.name}…`);
  try {
    const consulta = new URLSearchParams({ nombre: archivo.name, formato: "auto" });
    const respuesta = await fetch(`/api/analizar?${consulta}`, { method: "POST", body: archivo });
    const d = await respuesta.json();
    if (!respuesta.ok) throw new Error(d.error || "No se pudo analizar el archivo.");
    ESTADO.datos = d;
    $("resultado").hidden = false;
    pintarDecision(d);
    pintarProbabilidades(d);
    dibujarTodo();
    ponerEstado(`${archivo.name} · ${d.muestras_totales.toLocaleString("es")} muestras`);
  } catch (error) {
    $("error").textContent = error.message === "Failed to fetch" ? "No hay conexión con el servidor local." : error.message;
    $("error").hidden = false;
    ponerEstado("");
  }
}

function conectar() {
  $("archivo").addEventListener("change", (e) => {
    analizar(e.target.files[0]);
    e.target.value = "";
  });
  $("zona").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("archivo").click(); }
  });
  let profundidad = 0;
  const conArchivos = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  window.addEventListener("dragenter", (e) => {
    if (!conArchivos(e)) return;
    e.preventDefault();
    profundidad += 1;
    $("soltar").hidden = false;
  });
  window.addEventListener("dragover", (e) => { if (conArchivos(e)) e.preventDefault(); });
  window.addEventListener("dragleave", () => {
    profundidad = Math.max(0, profundidad - 1);
    if (!profundidad) $("soltar").hidden = true;
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    profundidad = 0;
    $("soltar").hidden = true;
    analizar(e.dataTransfer?.files?.[0]);
  });
  let espera;
  window.addEventListener("resize", () => {
    clearTimeout(espera);
    espera = setTimeout(dibujarTodo, 120);
  });
}

conectar();
