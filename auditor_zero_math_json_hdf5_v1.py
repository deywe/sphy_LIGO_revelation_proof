from datetime import datetime
import http.server
import json
from pathlib import Path
import secrets
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


def ler_sinal_hdf5(caminho_hdf5: Path) -> tuple[np.ndarray, int]:
    """Lê o sinal de referência do HDF5 e aplica apenas o condicionamento passa-alta padrão."""
    with h5py.File(caminho_hdf5, "r") as arquivo:
        if "strain" in arquivo and "Strain" in arquivo["strain"]:
            dataset = arquivo["strain"]["Strain"]
        elif "Strain" in arquivo:
            dataset = arquivo["Strain"]
        else:
            chave = next(iter(arquivo.keys()), None)
            if chave is None:
                raise ValueError(f"Nenhum dataset encontrado em {caminho_hdf5.name}")
            item = arquivo[chave]
            dataset = (
                item["Strain"]
                if hasattr(item, "__contains__") and "Strain" in item
                else item
            )

        sinal_bruto = np.asarray(dataset[:], dtype=float)
        attrs = dataset.attrs
        if "Xspacing" in attrs:
            xspacing = float(attrs["Xspacing"])
        elif "dx" in attrs:
            xspacing = float(attrs["dx"])
        else:
            xspacing = 1.0 / 16384.0
        fs = int(round(1.0 / xspacing)) if xspacing > 0 else 16384

    if not np.any(np.isfinite(sinal_bruto)):
        raise ValueError(f"O sinal em {caminho_hdf5.name} não contém valores finitos.")

    sinal_limpo = np.nan_to_num(sinal_bruto, nan=0.0, posinf=0.0, neginf=0.0)
    nyquist = 0.5 * fs
    b, a = butter(4, min(500.0 / nyquist, 0.95), btype="high")
    sinal_filtrado = filtfilt(b, a, sinal_limpo)
    return sinal_filtrado, fs


def normalizar_0_1(vetor: np.ndarray) -> np.ndarray:
    """Normaliza qualquer série numérica para [0, 1] sem depender de constantes ou fórmulas externas."""
    vmin = float(np.min(vetor))
    vmax = float(np.max(vetor))
    amplitude = vmax - vmin
    if amplitude <= 1e-30:
        return np.zeros_like(vetor, dtype=float)
    return (vetor - vmin) / amplitude


def carregar_serie_json_ou_csv(caminho: Path) -> list[dict]:
    """
    Extrai diretamente a série escalar publicada no JSON ou CSV,
    sem nenhuma equação geométrica ou inversa do motor proprietário.
    """
    sufixo = caminho.suffix.lower()

    if sufixo == ".json":
        conteudo = json.loads(caminho.read_text(encoding="utf-8"))
        if not isinstance(conteudo, dict):
            raise ValueError("JSON inválido: objeto raiz esperado.")

        if "espaco_fase" not in conteudo or not isinstance(conteudo["espaco_fase"], list):
            raise ValueError(
                "Campo 'espaco_fase' não encontrado no JSON. "
                "Exporte o arquivo usando o botão 'Exportar Espaço de Fase (.json)'."
            )

        pontos = conteudo["espaco_fase"]
        if not pontos:
            raise ValueError("A lista 'espaco_fase' está vazia.")

        if "intensidade_normalizada" not in pontos[0]:
            raise ValueError("Campo 'intensidade_normalizada' ausente nos pontos do JSON.")

        serie = np.array([float(p["intensidade_normalizada"]) for p in pontos], dtype=float)
        return [
            {
                "segmento_id": 1,
                "serie_norm": normalizar_0_1(serie),
                "dica_tempo_s": 0.113,
                "frame_val": None,
                "origem_declarada": str(conteudo.get("dataset_origem", "N/A")),
            }
        ]

    if sufixo == ".csv":
        df = pd.read_csv(caminho)
        col_alvo = next(
            (c for c in ("intensidade_normalizada", "radius", "r", "amplitude", "valor") if c in df.columns),
            None,
        )
        if col_alvo is None:
            raise ValueError("Nenhuma coluna numérica compatível encontrada no CSV.")

        grupos = list(df.groupby("nave_idx", sort=True)) if "nave_idx" in df.columns else [(1, df)]
        saida = []
        for pos, (chave, grupo) in enumerate(grupos):
            seg_id = int(pd.to_numeric(chave, errors="coerce") or (pos + 1))
            if "ponto_idx" in grupo.columns:
                grupo = grupo.sort_values("ponto_idx")
            serie = pd.to_numeric(grupo[col_alvo], errors="coerce").dropna().to_numpy(dtype=float)

            frame_val = None
            dica_t = None
            if "frame" in grupo.columns:
                frame_val = float(pd.to_numeric(grupo["frame"].iloc[0], errors="coerce") or 0.0)
                t_base = (frame_val / 1000.0) if frame_val > 0 else 0.113
                dica_t = t_base + pos * 0.001

            saida.append(
                {
                    "segmento_id": seg_id,
                    "serie_norm": normalizar_0_1(serie),
                    "dica_tempo_s": dica_t,
                    "frame_val": frame_val,
                    "origem_declarada": caminho.name,
                }
            )
        return saida

    raise ValueError(f"Formato não suportado: {sufixo}. Selecione .json ou .csv.")


def localizar_correspondencia_hdf5(
    serie_norm: np.ndarray,
    sinal_hdf5: np.ndarray,
    dica_amostra: int | None = None,
) -> tuple[int, np.ndarray, float, float]:
    """
    Busca a janela no HDF5 cuja envoltória normalizada corresponde à série do JSON/CSV.
    """
    n = len(serie_norm)
    env_hdf5 = np.abs(sinal_hdf5)
    total = len(env_hdf5)
    if n == 0 or total < n:
        raise ValueError(f"Segmento ({n} pts) maior que o sinal HDF5 ({total} amostras).")

    def avaliar_janela(inicio: int) -> tuple[float, np.ndarray]:
        trecho_norm = normalizar_0_1(env_hdf5[inicio : inicio + n])
        mae = float(np.mean(np.abs(trecho_norm - serie_norm)))
        return mae, trecho_norm

    melhor_idx = 0
    menor_mae = float("inf")

    if dica_amostra is not None and 0 <= dica_amostra <= total - n:
        mae_exato, _ = avaliar_janela(dica_amostra)
        if mae_exato <= 1e-4:
            melhor_idx = dica_amostra
            menor_mae = mae_exato
        else:
            ini = max(0, dica_amostra - n * 2)
            fim = min(total - n, dica_amostra + n * 2)
            for idx in range(ini, fim + 1):
                mae, _ = avaliar_janela(idx)
                if mae < menor_mae:
                    menor_mae = mae
                    melhor_idx = idx
    else:
        passo = max(1, n // 16)
        for idx in range(0, total - n + 1, passo):
            mae, _ = avaliar_janela(idx)
            if mae < menor_mae:
                menor_mae = mae
                melhor_idx = idx

        ini_ref = max(0, melhor_idx - passo)
        fim_ref = min(total - n, melhor_idx + passo)
        for idx in range(ini_ref, fim_ref + 1):
            mae, _ = avaliar_janela(idx)
            if mae < menor_mae:
                menor_mae = mae
                melhor_idx = idx

    menor_mae, melhor_trecho_norm = avaliar_janela(melhor_idx)
    if np.std(melhor_trecho_norm) > 0 and np.std(serie_norm) > 0:
        correlacao = float(np.corrcoef(melhor_trecho_norm, serie_norm)[0, 1])
    else:
        correlacao = 1.0 if np.allclose(melhor_trecho_norm, serie_norm, atol=1e-4) else 0.0

    return melhor_idx, melhor_trecho_norm, menor_mae, correlacao

# ---------------------------------------------------------------------------
# Interface web (HTML) -- o motor de auditoria acima permanece inalterado.
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Auditor Zero-Math | Prova de Origem JSON / CSV → HDF5</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
  :root { --void:#03050d; --cyan:#19e3ff; --mag:#ff3df2; --mint:#5dffb0; --red:#ff4d6d; --amber:#ffc24d; --ink:#d6e8ff; --dim:#6f88a8; --glass:rgba(8,16,34,.58); --v:var(--cyan);
    --disp:'Orbitron','Segoe UI',system-ui,sans-serif; --mono:'Share Tech Mono','Courier New',monospace; }
  * { box-sizing:border-box; }
  html,body { margin:0; min-height:100%; background:var(--void); color:var(--ink); font-family:var(--mono); }
  body { overflow-x:hidden; }
  #bg { position:fixed; inset:0; z-index:0; }
  #crt { position:fixed; inset:0; pointer-events:none; z-index:50; mix-blend-mode:overlay; background:repeating-linear-gradient(0deg, rgba(255,255,255,.025) 0 1px, transparent 1px 3px); }
  .glass { background:var(--glass); backdrop-filter:blur(14px) saturate(1.4); -webkit-backdrop-filter:blur(14px) saturate(1.4);
    border:1px solid rgba(25,227,255,.28); box-shadow:0 0 40px rgba(25,227,255,.07), inset 0 0 30px rgba(25,227,255,.04); border-radius:14px; }
  #app { position:relative; z-index:2; max-width:1500px; margin:0 auto; padding:22px 24px 40px; }
  header { display:flex; align-items:flex-end; justify-content:space-between; gap:16px; flex-wrap:wrap; margin-bottom:18px; }
  h1 { margin:0; font:900 30px/1.05 var(--disp); letter-spacing:.14em; color:transparent; -webkit-background-clip:text; background-clip:text;
    background-image:linear-gradient(100deg,var(--cyan),#fff 40%,var(--mag) 80%); background-size:200% 100%; animation:sheen 6s linear infinite; filter:drop-shadow(0 0 14px rgba(25,227,255,.5)); }
  @keyframes sheen { to { background-position:-200% 0; } }
  header p { margin:8px 0 0; color:var(--dim); font-size:12.5px; letter-spacing:.05em; }
  .grid { display:grid; grid-template-columns:400px 1fr; gap:18px; align-items:start; }
  @media (max-width:1000px) { .grid { grid-template-columns:1fr; } }
  .card { padding:16px 18px; }
  h2 { margin:0 0 12px; font:700 12px var(--disp); letter-spacing:.14em; color:var(--cyan); }

  .src { margin-bottom:12px; } .src label { display:block; font-size:11.5px; color:var(--dim); margin-bottom:4px; }
  .src .r { display:flex; gap:6px; }
  input[type=text] { flex:1; min-width:0; background:rgba(3,5,13,.7); color:var(--ink); border:1px solid rgba(25,227,255,.3); border-radius:8px; padding:8px 10px; font:inherit; font-size:12px; }
  input[type=text]:focus { outline:none; border-color:var(--cyan); box-shadow:0 0 14px rgba(25,227,255,.3); }
  button { background:rgba(25,227,255,.08); color:var(--ink); border:1px solid rgba(25,227,255,.35); border-radius:999px; padding:7px 14px; font:inherit; font-size:12px; cursor:pointer; transition:background .15s, box-shadow .15s, transform .1s; white-space:nowrap; }
  button:hover:not(:disabled) { background:rgba(25,227,255,.22); box-shadow:0 0 14px rgba(25,227,255,.45); } button:active:not(:disabled) { transform:scale(.95); } button:disabled { opacity:.45; cursor:wait; }
  button:focus-visible, input:focus-visible { outline:2px solid var(--mag); outline-offset:2px; }
  #go { width:100%; margin-top:4px; padding:13px; font:700 13px var(--disp); letter-spacing:.12em; background:rgba(25,227,255,.14); box-shadow:0 0 26px rgba(25,227,255,.25); border-radius:12px; }
  #prog { height:4px; margin-top:12px; background:rgba(255,255,255,.08); border-radius:2px; overflow:hidden; }
  #prog u { display:block; height:100%; width:0; background:linear-gradient(90deg,var(--cyan),var(--mag)); box-shadow:0 0 10px var(--cyan); transition:width .35s; }
  #status { margin-top:10px; font-size:12px; color:var(--dim); min-height:18px; } #status.err { color:var(--red); }
  #log { margin-top:12px; height:230px; overflow-y:auto; background:rgba(2,4,10,.75); border:1px solid rgba(25,227,255,.2); border-radius:8px; padding:10px; font-size:11px; line-height:1.55; white-space:pre-wrap; word-break:break-word; }
  #log .ok { color:var(--mint); } #log .bad { color:var(--red); } #log .fin { color:var(--cyan); } #log .dim { color:var(--dim); }
  .mini { display:flex; gap:8px; margin-top:10px; }

  #verdict { display:grid; grid-template-columns:auto 1fr; gap:22px; align-items:center; padding:20px 24px; border-color:color-mix(in srgb, var(--v) 55%, transparent); box-shadow:0 0 50px color-mix(in srgb, var(--v) 22%, transparent); }
  #seal { font:900 clamp(22px,3vw,38px)/1.05 var(--disp); letter-spacing:.1em; color:var(--v); text-shadow:0 0 26px var(--v); }
  #seal.pop { animation:pop .9s cubic-bezier(.2,.8,.2,1); } @keyframes pop { 0% { scale:1.35; filter:brightness(2.4); } 100% { scale:1; filter:none; } }
  #vsub { color:var(--dim); font-size:12.5px; margin-top:8px; } #vsub b { color:var(--ink); font-weight:normal; }
  .count { font:700 44px/1 var(--disp); color:#fff; text-shadow:0 0 22px var(--v); } .count small { font-size:20px; color:var(--dim); }
  #tiles { display:flex; flex-wrap:wrap; gap:6px; margin-top:14px; }
  .tile { min-width:34px; height:34px; padding:0 6px; display:grid; place-content:center; font-size:11.5px; border-radius:8px; cursor:pointer; border:1px solid currentColor; background:rgba(3,5,13,.55); transition:transform .12s, box-shadow .12s; }
  .tile.ok { color:var(--mint); } .tile.no { color:var(--red); } .tile:hover { transform:translateY(-2px); box-shadow:0 0 14px currentColor; } .tile.act { background:currentColor; } .tile.act span { color:#03050d; font-weight:bold; }
  .rd { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin-top:14px; }
  .rd div { border:1px solid rgba(25,227,255,.2); border-radius:10px; padding:8px 11px; background:rgba(3,5,13,.45); }
  .rd span { display:block; font-size:10.5px; color:var(--dim); } .rd b { font:700 15px var(--disp); color:var(--cyan); font-weight:700; } .rd b.ok { color:var(--mint); } .rd b.no { color:var(--red); }
  .charts { display:grid; grid-template-columns:1.6fr 1fr; gap:14px; margin-top:14px; } @media (max-width:1250px) { .charts { grid-template-columns:1fr; } }
  .cw { position:relative; } canvas.ch { width:100%; display:block; border:1px solid rgba(25,227,255,.2); border-radius:10px; background:rgba(2,4,10,.55); }
  #c1 { height:300px; cursor:crosshair; } #c2 { height:110px; margin-top:10px; } #c3 { aspect-ratio:1/1; max-height:430px; }
  .lg { display:flex; gap:16px; font-size:11.5px; color:var(--dim); margin-bottom:8px; flex-wrap:wrap; } .lg i { display:inline-block; width:18px; height:3px; margin-right:6px; vertical-align:middle; border-radius:2px; }
  #tip { position:absolute; pointer-events:none; z-index:5; font-size:11px; padding:6px 9px; border-radius:6px; background:rgba(3,5,13,.88); border:1px solid var(--cyan); opacity:0; transition:opacity .12s; white-space:nowrap; line-height:1.5; }
  #empty { padding:60px 20px; text-align:center; color:var(--dim); } #empty b { display:block; font:700 18px var(--disp); letter-spacing:.14em; color:var(--cyan); margin-bottom:10px; text-shadow:0 0 18px var(--cyan); }
  #empty .ring { width:90px; height:90px; margin:0 auto 22px; border-radius:50%; border:2px solid rgba(25,227,255,.35); position:relative; animation:spin 4s linear infinite; }
  #empty .ring::after { content:""; position:absolute; top:-5px; left:50%; width:8px; height:8px; margin-left:-4px; border-radius:50%; background:var(--cyan); box-shadow:0 0 14px var(--cyan); } @keyframes spin { to { transform:rotate(360deg); } }
  .hint { color:var(--dim); font-size:11px; margin-top:14px; line-height:1.6; }
  [hidden] { display:none !important; }
  @media (prefers-reduced-motion:reduce) { h1, #empty .ring, #seal.pop { animation:none; } }
</style>
</head>
<body>
<canvas id="bg"></canvas><div id="crt"></div>
<div id="app">
  <header>
    <div><h1>AUDITOR ZERO-MATH</h1><p>Prova de origem direta &middot; JSON / CSV &rarr; HDF5 &middot; sem equações do motor proprietário</p></div>
  </header>
  <div class="grid">
    <aside>
      <div class="glass card">
        <h2>FONTES DE DADOS</h2>
        <div class="src"><label for="p_dados">JSON ou CSV</label><div class="r"><input type="text" id="p_dados" placeholder="caminho do arquivo .json / .csv"><button data-pick="dados">Procurar</button></div></div>
        <div class="src"><label for="p_hdf5">Arquivo HDF5</label><div class="r"><input type="text" id="p_hdf5" placeholder="caminho do arquivo .hdf5 / .h5"><button data-pick="hdf5">Procurar</button></div></div>
        <div class="src"><label for="p_pq">Parquet (opcional)</label><div class="r"><input type="text" id="p_pq" placeholder="opcional"><button data-pick="parquet">Procurar</button></div></div>
        <button id="go">AUDITAR ORIGEM NO HDF5</button>
        <div id="prog"><u></u></div>
        <div id="status">Selecione o arquivo JSON (ou CSV) e o arquivo HDF5 original para auditar.</div>
      </div>
      <div class="glass card" style="margin-top:18px">
        <h2>REGISTRO DA AUDITORIA</h2>
        <div id="log" aria-live="polite"></div>
        <div class="mini"><button id="bCopy">Copiar log</button><button id="bRep" disabled>Exportar relatório</button></div>
      </div>
    </aside>

    <main>
      <div id="empty" class="glass"><div class="ring"></div><b>AGUARDANDO AUDITORIA</b>Informe o JSON/CSV e o HDF5 original e inicie.<br>O resultado mostra, segmento a segmento, onde a série aparece no sinal real.
        <div class="hint">Enter inicia &middot; ← → trocam de segmento &middot; E exporta o relatório</div></div>
      <div id="out" hidden>
        <div id="verdict" class="glass">
          <div><div class="count"><span id="c_ok">0</span><small> / <span id="c_n">0</span></small></div><div id="vsub2" style="font-size:11px;color:var(--dim);margin-top:4px">segmentos comprovados</div></div>
          <div><div id="seal">-</div><div id="vsub"></div></div>
        </div>
        <div class="glass card" style="margin-top:14px">
          <h2>MOSAICO DE SEGMENTOS</h2>
          <div id="tiles"></div>
          <div class="rd" id="rd"></div>
        </div>
        <div class="charts">
          <div class="glass card">
            <h2 id="t1">CURVAS</h2>
            <div class="lg"><span><i style="background:var(--cyan)"></i>HDF5 (assinatura real)</span><span><i style="background:var(--mag)"></i><span id="lgd">dados</span> (extraído)</span></div>
            <div class="cw"><canvas id="c1" class="ch"></canvas><div id="tip"></div></div>
            <div class="lg" style="margin:10px 0 0"><span>resíduo (extraído − HDF5)</span><b id="resl" style="color:var(--ink);font-weight:normal"></b></div>
            <canvas id="c2" class="ch"></canvas>
          </div>
          <div class="glass card"><h2 id="t3">DISPERSÃO</h2><canvas id="c3" class="ch"></canvas></div>
        </div>
      </div>
    </main>
  </div>
</div>

<script>
const TOKEN = '__TOKEN__', $ = i => document.getElementById(i), DPR = Math.min(devicePixelRatio || 1, 2);
const CY = '#19e3ff', MG = '#ff3df2';
async function api(path, body) {
  const r = await fetch(path, { method: body ? 'POST' : 'GET', headers: { 'Content-Type': 'application/json', 'X-Token': TOKEN }, body: body ? JSON.stringify(body) : undefined });
  return r.json();
}

/* ---------- fundo: campo de particulas ---------- */
const bg = $('bg'), bx = bg.getContext('2d'); let parts = [];
function bgResize() { bg.width = innerWidth; bg.height = innerHeight; parts = Array.from({ length: Math.min(110, innerWidth / 14 | 0) }, () => ({ x: Math.random() * bg.width, y: Math.random() * bg.height, vx: (Math.random() - .5) * .25, vy: (Math.random() - .5) * .25, s: Math.random() * 1.6 + .4 })); }
bgResize(); addEventListener('resize', () => { bgResize(); if (cur >= 0) drawAll(1); });
(function bgLoop() {
  const g = bx.createRadialGradient(bg.width * .5, bg.height * .35, 0, bg.width * .5, bg.height * .35, bg.width * .8); g.addColorStop(0, '#0a1530'); g.addColorStop(1, '#03050d');
  bx.fillStyle = g; bx.fillRect(0, 0, bg.width, bg.height);
  for (const p of parts) { p.x = (p.x + p.vx + bg.width) % bg.width; p.y = (p.y + p.vy + bg.height) % bg.height; bx.fillStyle = 'rgba(120,200,255,.55)'; bx.fillRect(p.x, p.y, p.s, p.s); }
  for (let i = 0; i < parts.length; i++) for (let j = i + 1; j < parts.length; j++) { const dx = parts[i].x - parts[j].x, dy = parts[i].y - parts[j].y, d = dx * dx + dy * dy;
    if (d < 9000) { bx.strokeStyle = `rgba(25,227,255,${.12 * (1 - d / 9000)})`; bx.beginPath(); bx.moveTo(parts[i].x, parts[i].y); bx.lineTo(parts[j].x, parts[j].y); bx.stroke(); } }
  requestAnimationFrame(bgLoop);
})();

/* ---------- fontes e disparo ---------- */
const stat = (t, err) => { $('status').textContent = t; $('status').classList.toggle('err', !!err); };
document.querySelectorAll('[data-pick]').forEach(b => b.onclick = async () => {
  const kind = b.dataset.pick, inp = { dados: 'p_dados', hdf5: 'p_hdf5', parquet: 'p_pq' }[kind]; b.disabled = true;
  try { const r = await api('/api/pick', { kind }); if (r.ok && r.path) $(inp).value = r.path; else if (!r.ok) stat(r.erro, true); } catch (e) { stat('Falha ao abrir o seletor.', true); }
  b.disabled = false;
});
let logN = 0, timer = null, results = [], cur = -1, logText = '';
function addLog(lines) {
  const box = $('log');
  lines.forEach(l => { const d = document.createElement('div'); d.textContent = l; logText += l + '\n';
    d.className = /ORIGEM PROVADA/.test(l) ? 'ok' : /DIVERGENTE|ERRO/.test(l) ? 'bad' : /Conclu/.test(l) ? 'fin' : /^-+$/.test(l) ? 'dim' : ''; box.appendChild(d); });
  box.scrollTop = box.scrollHeight;
}
async function start() {
  if ($('go').disabled) return;
  const body = { dados: $('p_dados').value, hdf5: $('p_hdf5').value, parquet: $('p_pq').value };
  const r = await api('/api/audit', body); if (!r.ok) return stat(r.erro, true);
  $('go').disabled = true; $('bRep').disabled = true; $('log').innerHTML = ''; logText = ''; logN = 0; stat('Auditando...');
  timer = setInterval(poll, 350);
}
$('go').onclick = start;
async function poll() {
  const s = await api('/api/status?since=' + logN); logN = s.total_log; addLog(s.log);
  $('prog').firstElementChild.style.width = (s.progress * 100) + '%'; stat(s.status, !!s.error);
  if (s.done && !s.running) {
    clearInterval(timer); $('go').disabled = false;
    if (!s.error) { const r = await api('/api/results'); results = r.results; show(); }
  }
}

/* ---------- resultado ---------- */
function countUp(el, to) { const t0 = performance.now(); (function f(n) { const k = Math.min(1, (n - t0) / 900); el.textContent = Math.round(to * (1 - Math.pow(1 - k, 3))); if (k < 1) requestAnimationFrame(f); })(t0); }
function show() {
  if (!results.length) return; $('empty').hidden = true; $('out').hidden = false; $('bRep').disabled = false;
  const ok = results.filter(r => r.ok).length, all = ok === results.length, none = ok === 0;
  document.documentElement.style.setProperty('--v', all ? 'var(--mint)' : none ? 'var(--red)' : 'var(--amber)');
  const seal = $('seal'); seal.textContent = all ? 'ORIGEM PROVADA' : none ? 'DIVERGENTE' : 'PARCIALMENTE PROVADA'; seal.classList.remove('pop'); void seal.offsetWidth; seal.classList.add('pop');
  countUp($('c_ok'), ok); $('c_n').textContent = results.length;
  const mr = results.reduce((a, r) => a + (r.correlacao || 0), 0) / results.length, wm = Math.max(...results.map(r => r.mae || 0));
  $('vsub').innerHTML = `${$('p_dados').value.split(/[\\/]/).pop()} contra ${$('p_hdf5').value.split(/[\\/]/).pop()} (${results[0].fs} Hz)<br>correlação média <b>${mr.toFixed(6)}</b> &middot; pior MAE <b>${wm.toExponential(2)}</b> &middot; critério r ≥ 0.9999 e MAE ≤ 5e-4`;
  $('tiles').innerHTML = ''; results.forEach((r, i) => { const t = document.createElement('div'); t.className = 'tile ' + (r.ok ? 'ok' : 'no'); t.innerHTML = `<span>${r.segmento_id}</span>`; t.title = `#${r.segmento_id} ${r.ok ? 'origem provada' : 'divergente'}`; t.onclick = () => select(i); $('tiles').appendChild(t); });
  select(results.findIndex(r => !r.ok) >= 0 && !all ? results.findIndex(r => !r.ok) : 0);
}
let reveal = 1, rT = 0;
function select(i) {
  cur = Math.max(0, Math.min(results.length - 1, i)); const r = results[cur];
  [...$('tiles').children].forEach((t, k) => t.classList.toggle('act', k === cur));
  const f = (v, d) => v == null ? '-' : v.toFixed(d);
  $('rd').innerHTML = [['SEGMENTO', '#' + r.segmento_id, ''], ['SELO', r.ok ? 'ORIGEM PROVADA' : 'DIVERGENTE', r.ok ? 'ok' : 'no'], ['AMOSTRA NO HDF5', r.indice_amostra.toLocaleString('pt-BR'), ''], ['TEMPO', f(r.tempo_s, 4) + ' s', ''],
    ['CORRELAÇÃO r', f(r.correlacao, 6), ''], ['MAE', r.mae == null ? '-' : r.mae.toExponential(2), ''], ['ERRO MÁXIMO', r.erro_max == null ? '-' : r.erro_max.toExponential(2), ''], ['PONTOS', r.pts.toLocaleString('pt-BR'), ''], ['PARQUET', r.parquet || 'n/d', '']]
    .map(([a, b, c]) => `<div><span>${a}</span><b class="${c}">${b}</b></div>`).join('');
  $('t1').textContent = `SEGMENTO #${r.segmento_id} | AMOSTRA ${r.indice_amostra} (${f(r.tempo_s, 4)}s)`; $('t3').textContent = `r = ${f(r.correlacao, 6)} | MAE = ${r.mae == null ? '-' : r.mae.toExponential(2)}`;
  $('lgd').textContent = r.rotulo; reveal = 0; rT = performance.now(); hv = -1; requestAnimationFrame(anim);
}
function anim(n) { reveal = Math.min(1, (n - rT) / 1100); drawAll(reveal); if (reveal < 1) requestAnimationFrame(anim); }

/* ---------- graficos ---------- */
function fit(c) { const w = c.clientWidth, h = c.clientHeight; c.width = w * DPR; c.height = h * DPR; const x = c.getContext('2d'); x.setTransform(DPR, 0, 0, DPR, 0, 0); x.clearRect(0, 0, w, h); return [x, w, h]; }
let hv = -1; const PAD = 30;
function drawAll(rev) {
  if (cur < 0) return; const r = results[cur], n = r.hdf5.length;
  let [x, w, h] = fit($('c1')); const px = i => PAD + i / Math.max(1, n - 1) * (w - PAD - 10), py = v => h - PAD + 6 - v * (h - PAD - 8);
  x.font = '10px monospace'; x.fillStyle = '#6f88a8'; x.strokeStyle = 'rgba(111,136,168,.18)'; x.lineWidth = 1;
  for (let k = 0; k <= 4; k++) { const yy = py(k / 4); x.beginPath(); x.moveTo(PAD, yy); x.lineTo(w - 10, yy); x.stroke(); x.fillText((k / 4).toFixed(2), 2, yy + 3); }
  x.fillText('índice da amostra', w / 2 - 36, h - 3);
  const m = Math.max(2, Math.floor(rev * n));
  const line = (arr, col, dash, lw) => { x.save(); x.strokeStyle = col; x.lineWidth = lw; x.shadowColor = col; x.shadowBlur = 12; x.setLineDash(dash); x.beginPath(); for (let i = 0; i < m && i < n; i++) i ? x.lineTo(px(i), py(arr[i])) : x.moveTo(px(i), py(arr[i])); x.stroke(); x.restore(); };
  line(r.hdf5, CY, [], 2); line(r.dados, MG, [6, 4], 1.5);
  if (hv >= 0) { const hx = px(hv); x.strokeStyle = 'rgba(255,255,255,.4)'; x.beginPath(); x.moveTo(hx, 4); x.lineTo(hx, h - PAD + 6); x.stroke();
    for (const [arr, col] of [[r.hdf5, CY], [r.dados, MG]]) { x.fillStyle = col; x.shadowColor = col; x.shadowBlur = 12; x.beginPath(); x.arc(hx, py(arr[hv]), 4, 0, 6.3); x.fill(); x.shadowBlur = 0; } }

  [x, w, h] = fit($('c2')); const d = r.dados.map((v, i) => v - r.hdf5[i]), mx = Math.max(1e-9, ...d.map(Math.abs)), mid = h / 2;
  x.strokeStyle = 'rgba(111,136,168,.4)'; x.beginPath(); x.moveTo(0, mid); x.lineTo(w, mid); x.stroke();
  x.fillStyle = 'rgba(93,255,176,.25)'; x.strokeStyle = '#5dffb0'; x.shadowColor = '#5dffb0'; x.shadowBlur = 8; x.beginPath(); x.moveTo(0, mid);
  const mm = Math.max(2, Math.floor(rev * n)); for (let i = 0; i < mm && i < n; i++) x.lineTo(i / Math.max(1, n - 1) * w, mid - d[i] / mx * (h / 2 - 6)); x.stroke();
  $('resl').textContent = mx < 1e-4 ? `≈ 0 (máx ${mx.toExponential(1)})` : `±${mx.toExponential(2)}`;

  [x, w, h] = fit($('c3')); const sx = v => 24 + v * (w - 36), sy = v => h - 24 - v * (h - 36);
  x.strokeStyle = 'rgba(111,136,168,.25)'; for (let k = 0; k <= 4; k++) { x.beginPath(); x.moveTo(sx(k / 4), sy(0)); x.lineTo(sx(k / 4), sy(1)); x.moveTo(sx(0), sy(k / 4)); x.lineTo(sx(1), sy(k / 4)); x.stroke(); }
  x.save(); x.setLineDash([6, 5]); x.strokeStyle = 'rgba(255,255,255,.5)'; x.beginPath(); x.moveTo(sx(0), sy(0)); x.lineTo(sx(1), sy(1)); x.stroke(); x.restore();
  x.globalCompositeOperation = 'lighter'; x.fillStyle = 'rgba(25,227,255,.55)'; const pm = Math.floor(rev * n); for (let i = 0; i < pm; i++) { x.beginPath(); x.arc(sx(r.hdf5[i]), sy(r.dados[i]), 2.2, 0, 6.3); x.fill(); }
  x.globalCompositeOperation = 'source-over'; if (hv >= 0) { x.fillStyle = '#fff'; x.shadowColor = '#fff'; x.shadowBlur = 14; x.beginPath(); x.arc(sx(r.hdf5[hv]), sy(r.dados[hv]), 5, 0, 6.3); x.fill(); x.shadowBlur = 0; }
  x.fillStyle = '#6f88a8'; x.font = '10px monospace'; x.fillText('HDF5 [0, 1]', w / 2 - 30, h - 6); x.save(); x.rotate(-Math.PI / 2); x.fillText(r.rotulo + ' [0, 1]', -h / 2 - 24, 12); x.restore();
}
$('c1').addEventListener('pointermove', e => {
  if (cur < 0) return; const r = results[cur], n = r.hdf5.length, c = $('c1'), b = c.getBoundingClientRect();
  hv = Math.max(0, Math.min(n - 1, Math.round((e.clientX - b.left - PAD) / (b.width - PAD - 10) * (n - 1)))); drawAll(1);
  const t = $('tip'); t.style.opacity = 1; t.style.left = Math.min(b.width - 190, e.clientX - b.left + 14) + 'px'; t.style.top = '12px';
  t.innerHTML = `amostra ${(hv * r.passo + r.indice_amostra).toLocaleString('pt-BR')}<br><span style="color:${CY}">HDF5 ${r.hdf5[hv].toFixed(5)}</span><br><span style="color:${MG}">${r.rotulo} ${r.dados[hv].toFixed(5)}</span>`;
});
$('c1').addEventListener('pointerleave', () => { hv = -1; $('tip').style.opacity = 0; drawAll(1); });

/* ---------- utilitarios e teclas ---------- */
$('bCopy').onclick = async () => { try { await navigator.clipboard.writeText(logText); stat('Log copiado.'); } catch (e) { stat('Não foi possível copiar.', true); } };
function exportar() {
  if (!results.length) return;
  const rel = { gerado_em: new Date().toISOString(), dados: $('p_dados').value, hdf5: $('p_hdf5').value, parquet: $('p_pq').value || null, segmentos: results.map(({ hdf5, dados, ...m }) => m) };
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(rel, null, 2)], { type: 'application/json' })); a.download = 'relatorio_auditoria_zero_math.json'; a.click(); URL.revokeObjectURL(a.href);
}
$('bRep').onclick = exportar;
addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') { if (e.key === 'Enter') start(); return; }
  if (e.key === 'ArrowRight') select(cur + 1); else if (e.key === 'ArrowLeft') select(cur - 1); else if (e.key === 'Enter') start(); else if (/^e$/i.test(e.key)) exportar();
});
</script>
</body>
</html>
"""

DIALOGOS = {
    "dados": ("Selecione o JSON ou CSV", [("JSON / CSV", "*.json *.csv"), ("JSON", "*.json"), ("CSV", "*.csv")]),
    "hdf5": ("Selecione o arquivo HDF5", [("Arquivos HDF5", "*.hdf5 *.h5"), ("Todos os arquivos", "*.*")]),
    "parquet": ("Selecione o Parquet (opcional)", [("Arquivos Parquet", "*.parquet"), ("Todos os arquivos", "*.*")]),
}

LOCK = threading.Lock()
JOB: dict = {
    "running": False, "done": False, "progress": 0.0, "status": "Selecione o arquivo JSON (ou CSV) e o arquivo HDF5 original para auditar.",
    "log": [], "error": None, "resumo": "", "results": [],
}


def escolher_arquivo(tipo: str) -> str:
    """Abre o seletor nativo em um subprocesso (evita problemas de thread do Tk)."""
    titulo, tipos = DIALOGOS[tipo]
    codigo = (
        "import tkinter as tk\nfrom tkinter import filedialog\n"
        "r = tk.Tk()\nr.withdraw()\nr.attributes('-topmost', True)\n"
        f"print(filedialog.askopenfilename(title={titulo!r}, filetypes={tipos!r}))\n"
    )
    saida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=600)
    linhas = saida.stdout.strip().splitlines()
    return linhas[-1].strip() if linhas else ""


def _num(valor):
    valor = float(valor)
    return valor if np.isfinite(valor) else None


def _lista(vetor: np.ndarray) -> list:
    return np.round(np.nan_to_num(vetor, nan=0.0, posinf=0.0, neginf=0.0), 5).tolist()


def _log(msg: str) -> None:
    with LOCK:
        JOB["log"].append(msg)


def _estado(**campos) -> None:
    with LOCK:
        JOB.update(campos)


def executar_auditoria(p_dados: Path, p_hdf5: Path, p_pq: Path | None) -> None:
    try:
        grupos = carregar_serie_json_ou_csv(p_dados)
        _estado(progress=0.08, status="Lendo e condicionando o sinal HDF5...")
        sinal_hdf5, fs = ler_sinal_hdf5(p_hdf5)
        df_pq = pd.read_parquet(p_pq) if p_pq is not None else None
        rotulo = p_dados.suffix.upper().lstrip(".")

        hora = datetime.now().strftime("%H:%M:%S")
        _log(f"[{hora}] AUDITORIA ZERO-MATH | {rotulo}: {p_dados.name} vs. HDF5: {p_hdf5.name} ({fs} Hz)")
        _estado(progress=0.18, status="Auditando correspondência direta contra o HDF5...")

        resultados = []
        aprovados = 0
        for pos, item in enumerate(grupos):
            seg_id = item["segmento_id"]
            serie_norm = item["serie_norm"]
            dica_amostra = int(round(item["dica_tempo_s"] * fs)) if item["dica_tempo_s"] is not None else None

            idx, trecho_norm, mae, r = localizar_correspondencia_hdf5(
                serie_norm=serie_norm, sinal_hdf5=sinal_hdf5, dica_amostra=dica_amostra,
            )

            ok = (r >= 0.9999) and (mae <= 5e-4)
            if ok:
                aprovados += 1

            pq_info = ""
            if df_pq is not None and item["frame_val"] is not None and "frame" in df_pq.columns:
                f_val = int(item["frame_val"])
                pq_info = " | Parquet: OK" if (df_pq["frame"] == f_val).any() else " | Parquet: sem frame"

            tempo_s = idx / fs if fs > 0 else 0.0
            selo = "ORIGEM PROVADA" if ok else "DIVERGENTE"
            _log(
                f"Segmento #{seg_id:02d} [{selo}] -> amostra {idx} ({tempo_s:.4f}s) | "
                f"r={r:.6f} | MAE={mae:.2e} | pts={len(serie_norm)}{pq_info}"
            )

            passo = max(1, len(serie_norm) // 3000)
            resultados.append({
                "segmento_id": int(seg_id),
                "ok": bool(ok),
                "indice_amostra": int(idx),
                "fs": int(fs),
                "tempo_s": _num(tempo_s),
                "correlacao": _num(r),
                "mae": _num(mae),
                "erro_max": _num(np.max(np.abs(trecho_norm - serie_norm))),
                "pts": int(len(serie_norm)),
                "passo": int(passo),
                "parquet": pq_info.replace(" | Parquet: ", "") if pq_info else "",
                "rotulo": rotulo,
                "hdf5": _lista(trecho_norm[::passo]),
                "dados": _lista(serie_norm[::passo]),
            })
            _estado(progress=0.18 + 0.82 * (pos + 1) / len(grupos))

        resumo = f"Concluído: {aprovados}/{len(grupos)} segmentos comprovados no HDF5."
        _log(resumo)
        _log("-" * 74)
        _estado(results=resultados, resumo=resumo, status=resumo, progress=1.0)
    except Exception as erro:
        _log(f"ERRO: {erro}")
        _estado(error=str(erro), status=f"Erro: {erro}")
    finally:
        _estado(running=False, done=True)


class Handler(http.server.BaseHTTPRequestHandler):
    token = ""

    def log_message(self, format, *args):
        pass

    def _enviar(self, codigo: int, corpo: bytes, tipo: str = "application/json") -> None:
        self.send_response(codigo)
        self.send_header("Content-Type", tipo + ("; charset=utf-8" if tipo.startswith("text") else ""))
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def _json(self, obj, codigo: int = 200) -> None:
        self._enviar(codigo, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _autorizado(self) -> bool:
        return self.headers.get("X-Token") == self.token

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self._enviar(200, HTML_TEMPLATE.replace("__TOKEN__", self.token).encode("utf-8"), "text/html")
        elif url.path == "/api/status" and self._autorizado():
            desde = int(parse_qs(url.query).get("since", ["0"])[0] or 0)
            with LOCK:
                self._json({
                    "running": JOB["running"], "done": JOB["done"], "progress": JOB["progress"], "status": JOB["status"],
                    "error": JOB["error"], "resumo": JOB["resumo"], "log": JOB["log"][desde:], "total_log": len(JOB["log"]),
                })
        elif url.path == "/api/results" and self._autorizado():
            with LOCK:
                self._json({"results": JOB["results"]})
        else:
            self._enviar(404, b"{}")

    def do_POST(self):
        if not self._autorizado():
            return self._enviar(403, b"{}")
        tamanho = int(self.headers.get("Content-Length", "0") or 0)
        try:
            corpo = json.loads(self.rfile.read(tamanho) or b"{}")
        except json.JSONDecodeError:
            return self._json({"ok": False, "erro": "Requisição inválida."}, 400)

        if self.path == "/api/pick":
            tipo = corpo.get("kind")
            if tipo not in DIALOGOS:
                return self._json({"ok": False, "erro": "Tipo inválido."}, 400)
            try:
                return self._json({"ok": True, "path": escolher_arquivo(tipo)})
            except Exception as erro:
                return self._json({"ok": False, "erro": f"Seletor indisponível ({erro}). Digite o caminho manualmente."})

        if self.path == "/api/audit":
            p_dados = Path(str(corpo.get("dados", "")).strip().strip('"'))
            p_hdf5 = Path(str(corpo.get("hdf5", "")).strip().strip('"'))
            pq_txt = str(corpo.get("parquet", "")).strip().strip('"')
            p_pq = Path(pq_txt) if pq_txt else None
            if not p_dados.is_file() or not p_hdf5.is_file():
                return self._json({"ok": False, "erro": "Selecione arquivos válidos para JSON/CSV e HDF5."})
            if p_pq is not None and not p_pq.is_file():
                return self._json({"ok": False, "erro": "O arquivo Parquet informado não existe."})
            with LOCK:
                if JOB["running"]:
                    return self._json({"ok": False, "erro": "Já existe uma auditoria em andamento."})
                JOB.update(running=True, done=False, progress=0.02, error=None, results=[], resumo="",
                           status="Carregando série do JSON/CSV...")
                JOB["log"] = []
            threading.Thread(target=executar_auditoria, args=(p_dados, p_hdf5, p_pq), daemon=True).start()
            return self._json({"ok": True})

        self._enviar(404, b"{}")


def main() -> None:
    Handler.token = secrets.token_urlsafe(16)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/"
        print(f"[Auditor Zero-Math] Interface web em {url} (Ctrl+C para encerrar)")
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nAuditor encerrado.")


if __name__ == "__main__":
    main()
