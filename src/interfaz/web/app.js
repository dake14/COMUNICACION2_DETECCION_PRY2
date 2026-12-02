const $ = (id) => document.getElementById(id);
const COLOR = { rejilla: "#2f3249", eje: "#4a4e6b", texto: "#a3aec0", i: "237,242,244", q: "239,35,60" };
const DURACION = 900;
const LIMITE = 1.8;
const SIN_MOVIMIENTO = matchMedia("(prefers-reduced-motion: reduce)");
const ESTADO = { datos: null, peticion: null, cuadro: 0 };

// ─────────────────────────────  Lienzo  ─────────────────────────────
function lienzo(canvas) {
  const ancho = canvas.clientWidth, alto = canvas.clientHeight;
  const escala = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(ancho * escala)), h = Math.max(1, Math.round(alto * escala));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const g = canvas.getContext("2d");
  g.setTransform(escala, 0, 0, escala, 0, 0);
  g.clearRect(0, 0, ancho, alto);
  return { g, ancho, alto };
}

function escalas({ ancho, alto }, xMin, xMax, yMin, yMax) {
  const area = { izq: 32, der: ancho - 10, arr: 6, aba: alto - 18 };
  return {
    area,
    x: (v) => area.izq + ((v - xMin) / (xMax - xMin)) * (area.der - area.izq),
    y: (v) => area.aba - ((v - yMin) / (yMax - yMin)) * (area.aba - area.arr),
    inversa: (px) => xMin + ((px - area.izq) / (area.der - area.izq)) * (xMax - xMin),
  };
}

function marco(id, [xMin, xMax, yMin, yMax], marcasX, marcasY, formatoX = String) {
  const contexto = lienzo($(id));
  const { g } = contexto;
  const e = escalas(contexto, xMin, xMax, yMin, yMax);
  g.font = "11px Inter, system-ui, sans-serif";
  g.fillStyle = COLOR.texto;
  g.textBaseline = "middle";
  g.lineWidth = 1;
  const linea = (x1, y1, x2, y2, color) => {
    g.strokeStyle = color;
    g.beginPath();
    g.moveTo(Math.round(x1) + 0.5, Math.round(y1) + 0.5);
    g.lineTo(Math.round(x2) + 0.5, Math.round(y2) + 0.5);
    g.stroke();
  };
  g.textAlign = "right";
  for (const v of marcasY) {
    linea(e.area.izq, e.y(v), e.area.der, e.y(v), v === 0 ? COLOR.eje : COLOR.rejilla);
    g.fillText(String(v).replace("-", "−"), e.area.izq - 6, e.y(v));
  }
  for (const v of marcasX) {
    const t = formatoX(v).replace("-", "−");
    linea(e.x(v), e.area.arr, e.x(v), e.area.aba, COLOR.rejilla);
    g.textAlign = e.x(v) + g.measureText(t).width / 2 > contexto.ancho ? "right" : "center";
    g.fillText(t, g.textAlign === "right" ? contexto.ancho : e.x(v), e.area.aba + 11);
  }
  g.save();
  g.beginPath();
  g.rect(e.area.izq, e.area.arr, e.area.der - e.area.izq, e.area.aba - e.area.arr);
  g.clip();
  return { g, e };
}

function curva(g, e, valores, xs, rgb, alfa = 1, grosor = 1.4) {
  g.strokeStyle = `rgba(${rgb},${alfa})`;
  g.lineWidth = grosor;
  g.lineJoin = "round";
  g.beginPath();
  for (let k = 0; k < valores.length; k += 1) g.lineTo(e.x(xs(k)), e.y(valores[k]));
  g.stroke();
}

function marcas(maximo, n = 4) {
  const paso = Math.pow(10, Math.floor(Math.log10(maximo / n)));
  const bueno = [1, 2, 5, 10].map((m) => m * paso).find((p) => maximo / p <= n + 1);
  return Array.from({ length: Math.floor(maximo / bueno) + 1 }, (_, k) => k * bueno);
}

const numero = (v, d = 0) => v.toLocaleString("es", { minimumFractionDigits: d, maximumFractionDigits: d }).replace("-", "−");
const compacto = (v) => (v >= 1000 ? `${(v / 1000).toLocaleString("es")}k` : String(v));
const porcentaje = (v) => `${numero(v * 100, 1)} %`;
const nombre = (m) => ({ DESCONOCIDA: "Desconocida", INDETERMINADA: "Sin decidir" })[m] || m;

// ───────────────────────────  Constelación  ─────────────────────────
function pintarPuntos(x, y, rgb, alfa, lado) {
  const { g, e } = marco("c-constelacion", [-LIMITE, LIMITE, -LIMITE, LIMITE], [-1, 0, 1], [-1, 0, 1]);
  g.globalCompositeOperation = "lighter";
  g.fillStyle = `rgba(${rgb},${alfa})`;
  const { izq, der, arr, aba } = e.area;
  const kx = (der - izq) / (2 * LIMITE), ky = (aba - arr) / (2 * LIMITE), cx = (izq + der) / 2 - lado / 2, cy = (arr + aba) / 2 - lado / 2;
  for (let k = 0; k < x.length; k += 1) g.fillRect(cx + x[k] * kx, cy - y[k] * ky, lado, lado);
  g.restore();
}

const nube = (d) => pintarPuntos(d.entrada.x, d.entrada.y, "141,153,174", 0.5, 2);
const simbolos = (d) => pintarPuntos(d.constelacion.x, d.constelacion.y, COLOR.q, 0.6, d.constelacion.x.length > 1500 ? 2.4 : 3.2);

// Cada símbolo parte de una muestra cruda y viaja hasta el punto que recuperó el receptor.
function formarConstelacion(d) {
  cancelAnimationFrame(ESTADO.cuadro);
  if (!d.constelacion) return nube(d);
  if (SIN_MOVIMIENTO.matches || document.hidden) return simbolos(d);
  const { x, y } = d.constelacion, n = x.length, m = d.entrada.x.length;
  const px = new Float32Array(n), py = new Float32Array(n);
  let inicio = 0;
  const paso = (ahora) => {
    inicio = inicio || ahora;
    const t = Math.min((ahora - inicio) / DURACION, 1);
    if (t === 1) return simbolos(d);
    const s = 1 - (1 - t) ** 4;
    for (let k = 0; k < n; k += 1) {
      const j = k % m;
      px[k] = d.entrada.x[j] + (x[k] - d.entrada.x[j]) * s;
      py[k] = d.entrada.y[j] + (y[k] - d.entrada.y[j]) * s;
    }
    pintarPuntos(px, py, COLOR.q, 0.6, n > 1500 ? 2.4 : 3.2);
    ESTADO.cuadro = requestAnimationFrame(paso);
  };
  ESTADO.cuadro = requestAnimationFrame(paso);
}

// ────────────────────────────  Gráficas  ────────────────────────────
const LECTORES = {};

function dibujarSenal(s) {
  const n = s.tiempo.i.length;
  let m = marco("c-tiempo", [0, n - 1, -2.5, 2.5], marcas(n - 1, 6), [-2, 0, 2]);
  curva(m.g, m.e, s.tiempo.q, (i) => i, COLOR.q);
  curva(m.g, m.e, s.tiempo.i, (i) => i, COLOR.i);
  m.g.restore();
  LECTORES.tiempo = { e: m.e, n, indice: (v) => v, texto: (k) => `muestra ${k} · I ${numero(s.tiempo.i[k], 2)} · Q ${numero(s.tiempo.q[k], 2)}` };

  const { f, db } = s.espectro;
  m = marco("c-espectro", [-0.5, 0.5, -80, 3], [-0.5, -0.25, 0, 0.25, 0.5], [-80, -40, 0]);
  const relleno = m.g.createLinearGradient(0, m.e.area.arr, 0, m.e.area.aba);
  relleno.addColorStop(0, "rgba(239,35,60,.55)");
  relleno.addColorStop(1, "rgba(239,35,60,.04)");
  m.g.beginPath();
  m.g.moveTo(m.e.x(f[0]), m.e.area.aba);
  for (let k = 0; k < f.length; k += 1) m.g.lineTo(m.e.x(f[k]), m.e.y(db[k]));
  m.g.lineTo(m.e.x(f[f.length - 1]), m.e.area.aba);
  m.g.fillStyle = relleno;
  m.g.fill();
  curva(m.g, m.e, db, (i) => f[i], COLOR.q);
  m.g.restore();
  LECTORES.espectro = { e: m.e, n: f.length, indice: (v) => (v + 0.5) * f.length, texto: (k) => `${numero(f[k], 3)} · ${numero(db[k], 1)} dB` };

  const largo = s.envolvente.n, paso = s.envolvente.paso;
  const tope = Math.max(2.5, Math.ceil(Math.max(...s.envolvente.v) * 2) / 2);
  m = marco("c-envolvente", [0, largo, 0, tope], marcas(largo, 3), marcas(tope, 3), compacto);
  curva(m.g, m.e, s.envolvente.v, (i) => i * paso, COLOR.i, 0.85, 1);
  m.g.restore();
  LECTORES.envolvente = { e: m.e, n: s.envolvente.v.length, indice: (v) => v / paso, texto: (k) => numero(s.envolvente.v[k], 2) };
  m = marco("c-frecuencia", [0, largo, -0.5, 0.5], marcas(largo, 3), [-0.5, 0, 0.5], compacto);
  curva(m.g, m.e, s.frecuencia.v, (i) => i * paso, COLOR.q, 0.9, 1);
  m.g.restore();
  LECTORES.frecuencia = { e: m.e, n: s.frecuencia.v.length, indice: (v) => v / paso, texto: (k) => numero(s.frecuencia.v[k], 3) };
}

function dibujarOjo(id, trazas, tiempo, rgb, marcasX) {
  const { g, e } = marco(id, [-1, 1, -1.9, 1.9], marcasX, [-1, 1], (v) => (v ? `${v}T` : "0"));
  g.globalCompositeOperation = "lighter";
  for (const t of trazas) curva(g, e, t, (i) => tiempo[i], rgb, 0.16, 1);
  g.restore();
}

function dibujarOjos(d) {
  $("panel-ojo").classList.toggle("vacio", !d.ojo);
  if (!d.ojo) { lienzo($("c-ojo-i")); lienzo($("c-ojo-q")); return; }
  dibujarOjo("c-ojo-i", d.ojo.i, d.ojo.t, COLOR.i, [-1, 0, 1]);
  dibujarOjo("c-ojo-q", d.ojo.q, d.ojo.t, COLOR.q, [-1, 0, 1]);
}

function redibujar() {
  const d = ESTADO.datos;
  if (!d) return;
  cancelAnimationFrame(ESTADO.cuadro);
  dibujarSenal(d.senal);
  dibujarOjos(d);
  (d.constelacion ? simbolos : nube)(d);
}

// ─────────────────────────────  Textos  ─────────────────────────────
function elemento(etiqueta, clase, contenido) {
  const n = document.createElement(etiqueta);
  if (clase) n.className = clase;
  if (contenido != null) n.textContent = contenido;
  return n;
}

function pintarDecision(d) {
  const dec = d.decision, titulo = nombre(dec.modulacion);
  $("modulacion").textContent = titulo;
  $("modulacion").className = `modulacion${titulo.length > 8 ? " larga" : ""}`;
  $("confianza").textContent = dec.confianza == null ? "" : `${porcentaje(dec.confianza)} de confianza`;
  const partes = [];
  if (dec.modulacion === "INDETERMINADA" && dec.mas_probable) partes.push(`La más probable es ${nombre(dec.mas_probable)}.`);
  const otras = (dec.tambien_puede_ser || []).map((a) => (a.nombre === "DESCONOCIDA" ? "una modulación desconocida" : a.nombre));
  if (otras.length) partes.push(`También puede ser ${new Intl.ListFormat("es", { type: "disjunction" }).format(otras)}.`);
  if (dec.misma_senal_que?.length) partes.push(`No se distingue de ${dec.misma_senal_que.join(", ")}.`);
  if (d.aviso) partes.push(d.aviso);
  $("detalle").textContent = partes.join(" ");

  const e = d.etapas;
  const filas = e ? [
    ["SNR estimada", e.snr_db == null ? "n/d" : `${numero(e.snr_db, 1)} dB`],
    ["Muestras por símbolo", numero(e.sps, 2)],
    ["Símbolos", numero(e.simbolos)],
    ["Análisis", `${numero(e.tiempo_ms)} ms`],
  ] : [["Muestras", numero(d.muestras_analizadas)]];
  $("datos").replaceChildren(...filas.map(([a, b]) => {
    const fila = elemento("div");
    fila.append(elemento("dt", "", a), elemento("dd", "", b));
    return fila;
  }));
  $("p-constelacion").textContent = d.constelacion
    ? `${numero(d.constelacion.x.length)} símbolos recuperados`
    : "No se recuperaron símbolos: estas son las muestras de entrada";
}

function pintarProbabilidades(d) {
  const lista = (d.probabilidades || []).filter((p) => p.valor >= 0.01).slice(0, 5);
  $("probabilidades").replaceChildren(...lista.map((p, k) => {
    const li = elemento("li", k ? "" : "elegida");
    const pista = elemento("span", "pista"), relleno = elemento("span", "relleno");
    relleno.style.width = `${p.valor * 100}%`;
    pista.append(relleno);
    li.append(elemento("span", "nombre", nombre(p.nombre)), pista, elemento("span", "valor", porcentaje(p.valor)));
    return li;
  }));
}

// ─────────────────────────────  Flujo  ──────────────────────────────
const rotulo = (d) => (d ? `${d.nombre} · ${numero(d.muestras_totales)} muestras` : "");

function mostrarPrevia(d) {
  document.body.dataset.fase = "resultado";
  $("resultado").hidden = false;
  $("modulacion").textContent = "Clasificando";
  $("modulacion").className = "modulacion larga espera";
  for (const id of ["confianza", "detalle"]) $(id).textContent = "";
  for (const id of ["probabilidades", "datos"]) $(id).replaceChildren();
  $("p-constelacion").textContent = "Muestras de entrada";
  $("estado").textContent = rotulo(d);
  redibujar();
}

function mostrarResultado(d) {
  pintarDecision(d);
  pintarProbabilidades(d);
  dibujarOjos(d);
  formarConstelacion(d);
}

async function* lineas(respuesta) {
  const lector = respuesta.body.pipeThrough(new TextDecoderStream()).getReader();
  let resto = "";
  for (;;) {
    const { value, done } = await lector.read();
    if (done) return;
    const trozos = (resto + value).split("\n");
    resto = trozos.pop();
    for (const t of trozos) yield JSON.parse(t);
  }
}

async function analizar(archivo) {
  if (!archivo) return;
  ESTADO.peticion?.abort();
  const peticion = ESTADO.peticion = new AbortController();
  $("error").hidden = true;
  $("estado").textContent = `Leyendo ${archivo.name}…`;
  document.body.classList.add("ocupado");
  let datos = null, completo = false;
  try {
    const consulta = new URLSearchParams({ nombre: archivo.name, formato: "auto", partes: "1" });
    const respuesta = await fetch(`/api/analizar?${consulta}`, { method: "POST", body: archivo, signal: peticion.signal });
    if (!respuesta.ok) throw new Error((await respuesta.json()).error || "No se pudo analizar el archivo.");
    for await (const parte of lineas(respuesta)) {
      if (peticion.signal.aborted) return;
      if (parte.error) throw new Error(parte.error);
      completo = datos !== null;
      ESTADO.datos = datos = { ...datos, ...parte };
      (completo ? mostrarResultado : mostrarPrevia)(datos);
    }
    if (!completo) throw new Error("El análisis se cortó antes de terminar. Vuelve a subir el archivo.");
  } catch (error) {
    if (peticion.signal.aborted) return;
    const sinServidor = error instanceof TypeError;
    $("error").textContent = sinServidor ? "No hay conexión con el servidor local. Abre de nuevo abrir_interfaz.bat." : error.message;
    $("error").hidden = false;
    $("estado").textContent = rotulo(ESTADO.datos);
    if (datos && !completo) $("modulacion").textContent = "Sin resultado";
  } finally {
    if (ESTADO.peticion === peticion) document.body.classList.remove("ocupado");
  }
}

// ────────────────────────────  Conexiones  ──────────────────────────
function conectarLecturas() {
  for (const clave of ["tiempo", "espectro", "envolvente", "frecuencia"]) {
    const canvas = $(`c-${clave}`), salida = $(`l-${clave}`);
    canvas.addEventListener("pointermove", (ev) => {
      const l = LECTORES[clave];
      if (!l) return;
      const k = Math.round(l.indice(l.e.inversa(ev.offsetX)));
      salida.textContent = l.texto(Math.max(0, Math.min(l.n - 1, k)));
    });
    canvas.addEventListener("pointerleave", () => { salida.textContent = ""; });
  }
}

function conectarArrastre() {
  let profundidad = 0;
  const conArchivos = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  const mostrar = (n) => { profundidad = Math.max(0, n); $("soltar").hidden = !profundidad; };
  window.addEventListener("dragenter", (e) => { if (conArchivos(e)) { e.preventDefault(); mostrar(profundidad + 1); } });
  window.addEventListener("dragover", (e) => { if (conArchivos(e)) e.preventDefault(); });
  window.addEventListener("dragleave", (e) => { if (conArchivos(e)) mostrar(profundidad - 1); });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    mostrar(0);
    analizar(e.dataTransfer?.files?.[0]);
  });
}

$("archivo").addEventListener("change", (e) => {
  analizar(e.target.files[0]);
  e.target.value = "";
});
$("zona").addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("archivo").click(); }
});
let espera;
window.addEventListener("resize", () => {
  clearTimeout(espera);
  espera = setTimeout(redibujar, 100);
});
conectarLecturas();
conectarArrastre();
