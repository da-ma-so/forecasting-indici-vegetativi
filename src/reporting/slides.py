"""Slide dei risultati e delle conclusioni (Parte 3), inserite nel template HTML delle slide.

    python -m src.main slide

Costruisce le slide dei risultati (Blocco 3 del talk) leggendo i numeri dai file generati
(`results/finale/metriche.csv`, `results/ablazioni/*.csv`, `results/errori/ens-finale-calibrato-gruppi.csv`)
e le immagini da `results/grafici/`: nessun numero è scritto a mano, quindi dopo un nuovo `finale`,
`ablazioni` o `grafici` basta rilanciare il comando. Le slide si inseriscono in docs/slide/template.html
tra due marcatori, in fondo al deck (il Blocco 3 lo chiude): rilanciare il comando le sostituisce,
senza toccare le slide di Dario e Maria. Immagini e font restano incorporati nel file (un solo file da consegnare).
"""

import base64
import csv
import html
import json
import re
from pathlib import Path

from src.evaluation.calibration import load_adopted_factor
from src.data import INDEX_NAMES
from src.evaluation.metrics import MEAN_INDEX

TEMPLATE = Path("docs/slide/template.html")
FIGURES_DIR = "grafici"
START_MARKER = "<!-- parte3:inizio (generata da `python -m src.main slide`, non modificare a mano) -->"
END_MARKER = "<!-- parte3:fine -->"
TEMPLATE_SLIDE_BG = "#fcfcfa"
CONTENT_PADDING = "92px 112px 170px"
GREEN, INK, MUTED, ACCENT, OCRA, LIGHT_GREEN = "#1f4d36", "#2b332e", "#5e6b63", "#2e7d4f", "#d99a2b", "#9bc53d"
TITLE_FONT = "Caladea, Georgia, ui-serif, serif"
TEXT_FONT = "Carlito, Arial, ui-sans-serif, system-ui, sans-serif"
FOOTER = "Progetto Deep Learning · Previsione degli indici di vegetazione · "
MODEL, REFERENCES = "ens-finale-calibrato", ("persistence", "quantreg")
UNCALIBRATED_MODEL = "ens-finale"   # i fattori di calibrazione sono salvati sotto il modello non calibrato
REFERENCE_LABELS = {"persistence": "Persistenza", "quantreg": "Quantile regression", MODEL: "Modello finale"}
SPLITS = ("validation", "id", "ood-s", "ood-t")
ABLATION_BASE = "ens-base"
ABLATION_LABELS = {"ens-base": "Modello base", "ens-abl-senza-residuo": "Senza residuo",
                   "ens-abl-senza-orizzonte": "Senza orizzonte"}
SLIDE_STATE = {"bg": TEMPLATE_SLIDE_BG, "steps": [{"hidden": [], "events": [], "auto": False}], "embeds": [],
               "plays": [], "drawn": True}   # voce dell'array "slides" del template (come le slide di Dario)


def pct(value, decimals=1):
    """Percentuale con la virgola decimale (0,8104 -> '81,0%')."""
    return f"{100 * value:.{decimals}f}".replace(".", ",") + "%"


def num(value, decimals=4):
    """Numero con la virgola decimale, come nelle altre slide."""
    return f"{value:.{decimals}f}".replace(".", ",")


def read_csv(path):
    """Righe di un CSV come dizionari; si ferma con il comando da lanciare se il file manca."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} non esiste: rifallo con il comando che lo scrive (vedi README, sezione Valutazione)")
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mean_rows(rows):
    """{(modello, insieme): riga} delle righe 'media' (media dei 3 indici) di una tabella di metriche, con i numeri come float."""
    text_columns = ("modello", "insieme", "indice")
    return {(r["modello"], r["insieme"]): {k: v if k in text_columns else float(v) for k, v in r.items()}
            for r in rows if r["indice"] == MEAN_INDEX}


def image_tag(path, alt, style):
    """<img> con l'immagine incorporata nel file (data URI), così il deck resta un file solo."""
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(alt)}" draggable="false" src="data:image/png;base64,{encoded}" style="{style}">'


def text(content, size, color=INK, weight=400, font=TEXT_FONT, margin="0", extra=""):
    """Blocco di testo nello stile delle slide del template (il contenuto è HTML già pronto)."""
    return (f'<div style="font-family: {font}; font-size: {size}px; font-weight: {weight}; line-height: 1.3; '
            f'color: {color}; margin: {margin}; {extra}">{content}</div>')


def table(headers, rows, highlight_row=None, widths=None):
    """Tabella HTML: prima colonna a sinistra, numeri a destra, una riga evidenziata (il modello finale)."""
    th = "".join(f'<th style="text-align: {"left" if i == 0 else "right"}; padding: 14px 20px; color: {MUTED}; '
                 f'font-weight: 400; border-bottom: 2px solid {GREEN};">{h}</th>' for i, h in enumerate(headers))
    body = ""
    for r, row in enumerate(rows):
        bold = "700" if r == highlight_row else "400"
        background = "background: #e8f0e4;" if r == highlight_row else ""
        cells = "".join(f'<td style="text-align: {"left" if i == 0 else "right"}; padding: 14px 20px; '
                        f'font-weight: {bold}; border-bottom: 1px solid #d8ddd9; {background}">{c}</td>'
                        for i, c in enumerate(row))
        body += f"<tr>{cells}</tr>"
    return (f'<table style="border-collapse: collapse; font-family: {TEXT_FONT}; font-size: 30px; color: {INK}; '
            f'width: 100%;"><tr>{th}</tr>{body}</table>')


def callout(title, body, color=ACCENT):
    """Riquadro con un titolo in grassetto e una riga di testo, con la barra colorata a sinistra."""
    return (f'<div style="border-left: 8px solid {color}; padding: 4px 0 4px 24px; margin-bottom: 36px;">'
            + text(title, 32, GREEN, 700) + text(body, 28, INK, margin="8px 0 0") + "</div>")


# Note del relatore della slide 18 e i passi che le seguono a schermo.
CALIBRATION_NOTES = (
    "Qui c'è il limite. Come ha detto Maria, gli intervalli erano troppo stretti: il modello era troppo sicuro di sé. "
    "Per questo li abbiamo calibrati. La mediana resta dov'è: allarghiamo solo la fascia attorno a lei, moltiplicandone "
    "l'ampiezza per un fattore poco più grande di 1. Per esempio 1,2 vuol dire una fascia più larga del 20%. Ne usiamo "
    "uno per ogni indice e per ogni passaggio, perché più il target è lontano, più serve allargare. I fattori li abbiamo "
    "tarati su aree del train escluse dal filtro, non sulla validation, così la validation resta pulita per giudicare. "
    "Siccome la mediana non si muove, la previsione centrale non cambia: diventano più affidabili solo gli intervalli. "
    "Dopo la correzione la coverage sale.")


def calibration_steps(factor):
    """Riquadri della slide 18, nell'ordine del discorso: problema, formula, fattori, dati di taratura.

    factor: (3, 3) = [step, indice], fattori adottati (results/calibrazione/escluse-fattori.json).
    """
    return "".join((
        callout("Problema", "Intervalli troppo stretti: il modello è troppo sicuro di sé.", OCRA),
        callout("Mediana ferma, fascia più larga",
                "<b>nuovo quantile = mediana + fattore × (quantile − mediana)</b>", ACCENT),
        callout("Un fattore per indice e passaggio", f"Tra {num(factor.min(), 2)} e {num(factor.max(), 2)}: più il target è lontano, più si allarga.", ACCENT),
        callout("Tarato su aree escluse dal train", "Non sulla validation, che resta pulita per giudicare.", GREEN)))


def calibration_effect(rows):
    """Riga della slide 16 su cosa cambia con la calibrazione: coverage media dei 3 indici prima e dopo, per split.

    rows: medie per (modello, split) di results/finale/metriche.csv (mean_rows), con il modello calibrato e non.
    La mediana non si muove, quindi MAE e MASE sono uguali prima e dopo: cambia solo la coverage.
    """
    def coverage(model, splits):
        return [rows[(model, split)]["COVERAGE"] for split in splits]

    def span(values):
        return f'<span style="white-space: nowrap;">{pct(min(values), 0).rstrip("%")}-{pct(max(values), 0)}</span>'

    (before,), (after,) = coverage(UNCALIBRATED_MODEL, SPLITS[:1]), coverage(MODEL, SPLITS[:1])
    return (f"Con la calibrazione la coverage sale: validation da {pct(before)} a {pct(after)} (attesa 80%), test da "
            f"{span(coverage(UNCALIBRATED_MODEL, SPLITS[1:]))} a {span(coverage(MODEL, SPLITS[1:]))}. MAE e MASE non cambiano.")


def section(number, total, label, notes, title, body, source, logos, dark=False):
    """Una slide completa (sezione HTML) nel formato del template: titolo, corpo, fonte, piè di pagina e loghi."""
    background = GREEN if dark else TEMPLATE_SLIDE_BG
    title_color = "#fbfbf6" if dark else GREEN
    return (
        f'<section class="deck-slide" id="{number}" aria-roledescription="slide" aria-label="Slide {number} of {total}" '
        f'data-document-role="page" data-label="{html.escape(label)}" data-speaker-notes="{html.escape(notes)}">'
        f'<div class="deck-fit"><div class="deck-scaler"><div style="width: 1920px; height: 1080px; position: relative; '
        f'background: {background}; overflow: clip; contain: paint;" class="slide" data-canvas-width="1920" '
        f'data-canvas-height="1080"><div style="position: absolute; inset: 0px; box-sizing: border-box;">'
        f'<div style="display: flex; flex-direction: column; width: 100%; height: 100%; padding: {CONTENT_PADDING}; '
        f'box-sizing: border-box;">'
        + text(title, 72, title_color, 700, TITLE_FONT, "0 0 48px", "line-height: 1.1;")
        + f'<div style="flex-grow: 1; min-height: 0;">{body}</div></div></div>'
        + (f'<div style="position: absolute; left: 112px; width: 1500px; bottom: 100px;">'
           + text(html.escape(source), 24, MUTED) + "</div>" if source else "")
        + f'<div style="position: absolute; left: 112px; width: 900px; bottom: 64px;">'
        + text(f"{FOOTER}{number}", 24, MUTED) + "</div>" + logos + "</div></div></div></section>")


def extract_logos(template_html):
    """Blocco dei due loghi (UCBM e ArCo) preso dalla prima slide di contenuto del template, senza ricopiare le immagini."""
    first_content = template_html.index('<section class="deck-slide" id="2"')
    logo = template_html.index('alt="Logo Università Campus Bio-Medico di Roma"', first_content)
    start = template_html.rfind('<div data-frame-id="', 0, logo)
    end = template_html.index("</section>", logo)
    return template_html[start:end].removesuffix("</div></div></div>")


def metric_slides(results):
    """Dati delle slide 14 e 15: righe della tabella modello contro baseline per split (MASE e pinball medie)."""
    rows = mean_rows(read_csv(results / "finale" / "metriche.csv"))
    out = []
    for split in SPLITS:
        values = {name: rows[(name, split)] for name in (*REFERENCES, MODEL)}
        out.append([split] + [num(values[n]["MASE"], 3) for n in (*REFERENCES, MODEL)]
                   + [num(values[n]["PINBALL"]) for n in (*REFERENCES, MODEL)])
    return rows, out


def highlight_row(rows, items):
    """Riga di riquadri con la MASE del modello finale e della quantile regression su alcuni split; items = (titolo, split, colore)."""
    boxes = ""
    for title, split, color in items:
        boxes += f'<div style="flex: 1;">{callout(title, f"MASE {num(rows[(MODEL, split)]['MASE'], 3)} contro "
                                                  f"{num(rows[('quantreg', split)]['MASE'], 3)} della quantile regression", color)}</div>'
    return f'<div style="display: flex; gap: 48px;">{boxes}</div>'


def paired_range(rows, model, part, metric="diff CRPS"):
    """Estremi (minimo, massimo) della differenza appaiata sui 3 indici per una parte della validation."""
    values = [float(r[metric]) for r in rows if r["modello"] == model and r["insieme"] == part]
    if len(values) != len(INDEX_NAMES):
        raise ValueError(f"{model} su {part}: attese {len(INDEX_NAMES)} righe (una per indice), trovate {len(values)}")
    return min(values), max(values)


def days_group(rows, value, metric):
    """Valore di una metrica dell'NDVI sulla validation nella fascia di giorni `value` (es. '<=10', '>30')."""
    for r in rows:
        if (r["insieme"], r["gruppo"], r["valore"], r["indice"]) == ("validation", "giorni", value, "NDVI"):
            return float(r[metric])
    raise ValueError(f"fascia '{value}' dei giorni non trovata in results/errori/{MODEL}-gruppi.csv")


def step_coverage_range(rows, part, steps=("2", "3")):
    """Estremi (minimo, massimo) della coverage del modello sui 3 indici negli step `steps` di una parte della validation."""
    values = [float(r["COVERAGE"]) for r in rows if (r["insieme"], r["gruppo"]) == (part, "step") and r["valore"] in steps]
    if len(values) != len(INDEX_NAMES) * len(steps):
        raise ValueError(f"{part}: attese {len(INDEX_NAMES) * len(steps)} righe di coverage per step, trovate {len(values)}")
    return min(values), max(values)


def signed(value):
    """Numero con il segno e la virgola (-0,0003 -> '−0,0003')."""
    return ("+" if value > 0 else "−" if value < 0 else "") + num(abs(value))


def build_slides(results, first_id, logos):
    """Le 6 slide del Blocco 3 e il ringraziamento finale (HTML) a partire dall'id `first_id`; `logos` è il blocco dei loghi del template."""
    total = first_id + 6
    ids = list(range(first_id, first_id + 7))
    metrics_rows, split_rows = metric_slides(results)
    ablation_rows = mean_rows(read_csv(results / "ablazioni" / "ablazioni.csv"))
    paired = read_csv(results / "ablazioni" / "appaiato.csv")
    groups = read_csv(results / "errori" / f"{MODEL}-gruppi.csv")
    figures = results / FIGURES_DIR
    full = metrics_rows

    cards = "".join(callout(t, b, c) for t, b, c in (
        ("MASE", "Errore del modello diviso l'errore della persistenza. Sotto 1 facciamo meglio della persistenza.", ACCENT),
        ("Pinball e CRPS", "Errore asimmetrico sui quantili 0.1, 0.5, 0.9: pinball = media sui tre, CRPS = 2 × integrale a trapezi.", OCRA),
        ("Coverage", "Quante volte il valore vero cade dentro l'intervallo 0.1–0.9: dice se gli intervalli sono affidabili.", GREEN)))
    s13 = section(ids[0], total, "Come si misura: le metriche dei docenti",
                  "Per valutare usiamo lo script dei docenti. La MASE è l'errore del nostro modello diviso l'errore "
                  "della persistenza. Sotto 1 facciamo meglio della persistenza. "
                  "Ci serve perché dice se il modello aggiunge qualcosa rispetto a copiare l'ultimo valore, ed è "
                  'confrontabile tra i tre indici anche se hanno scale diverse. La pinball è la loss che vi ha mostrato '
                  "Maria, qui in scala originale: è il numero con cui abbiamo scelto il modello. Infine la coverage dice quante volte il valore vero cade dentro l'intervallo. Ci "
                  'serve perché dice se gli intervalli sono affidabili.',
                  "Come si misura: le metriche dei docenti", f'<div style="max-width: 1400px;">{cards}</div>',
                  "Fonte: docs/metriche.md · python -m src.main metriche ens-finale-calibrato", logos)

    ms_validation = full[(MODEL, "validation")]
    ms_ood_t = full[(MODEL, "ood-t")]
    highlights = highlight_row(full, (("Validation", "validation", ACCENT), ("Regioni mai viste (ood-s)", "ood-s", OCRA),
                                      ("Anni mai visti (ood-t)", "ood-t", GREEN)))
    headers = ["split", "MASE persist.", "MASE quantreg", "MASE modello", "pinball persist.", "pinball quantreg",
               "pinball modello"]
    s14 = section(ids[1], total, "Il modello batte le baseline su ogni split",
                  f"Media dei 3 indici, metriche dei docenti. Sulla validation il modello ha MASE {num(ms_validation['MASE'], 3)} e "
                  f"pinball {num(ms_validation['PINBALL'])}, contro {num(full[('quantreg', 'validation')]['PINBALL'])} della quantile "
                  f"regression e {num(full[('persistence', 'validation')]['PINBALL'])} della persistenza. Il vantaggio resta su id, "
                  f"ood-s (regioni mai viste) e ood-t (anni mai visti): MASE fino a {num(ms_ood_t['MASE'], 3)} su ood-t. Sui test i "
                  "numeri sono più alti perché non sono filtrati per terreno coltivato.",
                  "Il modello batte le baseline su ogni split", table(headers, split_rows, None)
                  + text("Più basso è meglio. Media dei 3 indici; la validation è l'unico split usato per le scelte.", 26,
                         MUTED, margin="24px 0 48px") + highlights,
                  "Fonte: results/finale/metriche.md (python -m src.main finale)", logos)

    s15 = section(ids[2], total, "Coverage: il modello era troppo sicuro, lo calibriamo", CALIBRATION_NOTES,
                  "Coverage: il modello era troppo sicuro, lo calibriamo",
                  '<div style="display: flex; gap: 64px; align-items: flex-start;"><div style="width: 1080px; flex-shrink: 0;">'
                  + image_tag(figures / "coverage-per-insieme.png", "Coverage dell'intervallo 0.1-0.9 per indice e split",
                              "width: 1080px; height: auto; display: block;")
                  + text(calibration_effect(full), 26, MUTED, margin="24px 0 0") + "</div>"
                  + f'<div style="width: 552px;">{calibration_steps(load_adopted_factor(results, UNCALIBRATED_MODEL))}</div></div>', "", logos)

    table_rows = [[ABLATION_LABELS[m], num(r["PINBALL"]), num(r["CRPS"]), num(r["MASE"], 3), pct(r["COVERAGE"])]
                  for m in ABLATION_LABELS for r in [ablation_rows[(m, "validation")]]]
    residual_low, residual_high = paired_range(paired, "ens-abl-senza-residuo", "val-cubi")
    verdict = "".join((
        callout("Il residuo resta", f"Senza, il CRPS su val-cubi peggiora di {num(residual_low)}–{num(residual_high)}, "
                "con intervalli sopra 0.", ACCENT),
        callout("L'orizzonte in giorni non si misura", "Differenze dentro il rumore: né utile né inutile.", OCRA)))
    s16 = section(ids[3], total, "Ablation: cosa conta nel modello",
                  "Nelle ablation togliamo un pezzo alla volta, con gli stessi iperparametri e gli stessi tre semi, e confrontiamo "
                  "le stesse finestre. In media sulla validation le differenze non si vedono. Il confronto appaiato però mostra che "
                  "senza il residuo sulla persistenza il modello peggiora sulle aree già viste: il residuo resta. Senza l'orizzonte "
                  "in giorni non c'è una differenza misurabile: lo teniamo perché ha senso fisicamente. In generale cambiamo il "
                  "modello solo davanti a un vantaggio dimostrato.",
                  "Ablation: cosa conta nel modello",
                  '<div style="display: flex; gap: 72px;"><div style="width: 1000px;">'
                  + table(["ablation", "pinball", "CRPS", "MASE", "coverage"], table_rows, 0)
                  + text("Validation, media dei 3 indici, ensemble di 3 seed non calibrati.", 26, MUTED, margin="24px 0 0")
                  + f'</div><div style="width: 640px; padding-top: 20px;">{verdict}</div></div>',
                  "", logos)

    near, far = days_group(groups, "<=10", "MAE"), days_group(groups, ">30", "MAE")
    near_ref, far_ref = days_group(groups, "<=10", "MAE rif"), days_group(groups, ">30", "MAE rif")
    far_cov, far_cov_ref = days_group(groups, ">30", "COVERAGE"), days_group(groups, ">30", "COVERAGE rif")
    zone_low, zone_high = step_coverage_range(groups, "val-zone")
    cubes_low, cubes_high = step_coverage_range(groups, "val-cubi")
    errors = "".join((
        callout("Il guadagno cresce con i giorni", f"MAE NDVI entro 10 giorni {num(near)} contro {num(near_ref)}; "
                f"oltre 30 giorni {num(far)} contro {num(far_ref)} della persistenza.", ACCENT),
        callout("Oltre 30 giorni la coverage regge", f"{pct(far_cov, 0)} contro {pct(far_cov_ref, 0)} della persistenza.", OCRA),
        callout("Mesi difficili", "Primavera, inizio estate, novembre e dicembre.", GREEN)))
    s17 = section(ids[4], total, "Dove sbaglia il modello",
                  "A sinistra sei finestre della validation scelte a caso, non a mano, per l'NDVI: mediana, fascia 0.1-0.9, valore "
                  "vero e persistenza. A destra l'analisi degli errori del modello finale contro la persistenza sulla validation: "
                  "il guadagno cresce con i giorni dall'ultimo passaggio e la persistenza oltre 30 giorni copre meno della metà dei "
                  "valori. I mesi più difficili sono primavera, inizio estate, novembre e dicembre. Un limite: su val-zone la "
                  f"coverage agli step 2 e 3 è {pct(zone_low, 0)}-{pct(zone_high, 0)}, su val-cubi "
                  f"{pct(cubes_low, 0)}-{pct(cubes_high, 0)}.",
                  "Dove sbaglia il modello",
                  '<div style="display: flex; gap: 64px; align-items: flex-start;">'
                  + image_tag(figures / "esempi-previsione-NDVI.png", "Sei esempi di previsione dell'NDVI con la fascia 0.1-0.9",
                              "width: 1000px; height: auto; display: block; flex-shrink: 0;")
                  + f'<div style="width: 640px;">{errors}</div></div>',
                  "Fonte: results/errori/ens-finale-calibrato.md · results/grafici/esempi-previsione-NDVI.png", logos)

    takeaways = "".join((
        callout("Batte persistenza e quantile regression", f"Sbagliamo circa il {pct(1 - ms_validation['MASE'], 0)} in meno della persistenza sulla validation e il "
                f"{100 * (1 - max(full[(MODEL, s)]['MASE'] for s in SPLITS[1:])):.0f}–{pct(1 - min(full[(MODEL, s)]['MASE'] for s in SPLITS[1:]), 0)} "
                "in meno sui tre test (id, ood-s, ood-t).", ACCENT),
        callout("Riproducibile da clone pulito", "Clone nuovo e ambiente nuovo: i test passano e la tabella finale esce identica "
                "dai 3 checkpoint; il comando predict fa le previsioni su una cartella nuova.", GREEN)))
    s18 = section(ids[5], total, "Conclusioni",
                  "Il modello finale, ensemble di 3 GRU con intervalli calibrati, batte la persistenza e la quantile regression "
                  "su tutti gli split, anche su regioni e anni mai visti. Il tutto si rifà da un clone pulito con gli stessi numeri.",
                  "Conclusioni", f'<div style="max-width: 1500px;">{takeaways}</div>', "", logos)
    thanks = ('<div style="height: 100%; display: flex; flex-direction: column; justify-content: center; text-align: center;">'
              + text("Grazie per l'attenzione", 110, GREEN, 700, TITLE_FONT)
              + "</div>")
    s19 = section(ids[6], total, "Grazie per l'attenzione", "", "", thanks, "", logos)
    return [s13, s14, s15, s16, s17, s18, s19]


def insert_slides(template_html, slides_html, n_slides):
    """Mette le slide tra i marcatori (li crea in fondo al deck) e aggiorna l'array "slides" del template.

    L'array del template ha una voce per slide, nell'ordine del documento: le voci delle slide nostre
    vanno nella stessa posizione. Rilanciando, le vecchie slide e le loro voci si sostituiscono.
    """
    block = f"{START_MARKER}\n{''.join(slides_html)}\n{END_MARKER}"
    if START_MARKER in template_html:
        start = template_html.index(START_MARKER)
        end = template_html.index(END_MARKER) + len(END_MARKER)
        old_count = template_html[start:end].count('<section class="deck-slide"')
        template_html = template_html[:start] + block + template_html[end:]
    else:
        end = template_html.rindex("</section>") + len("</section>")
        start, old_count = end, 0
        template_html = template_html[:end] + "\n" + block + template_html[end:]
    # il totale in "Slide N of M" vale per tutto il deck, anche per le slide fuori dai marcatori
    total = template_html.count('<section class="deck-slide"')
    template_html = re.sub(r'(aria-label="Slide \d+ of )\d+"', rf'\g<1>{total}"', template_html)
    position = template_html[:start].count('<section class="deck-slide"')
    return update_motion(template_html, position, old_count, n_slides)


def update_motion(template_html, position, old_count, new_count):
    """Sostituisce `old_count` voci dell'array "slides" (da `position`) con `new_count` voci di slide di contenuto."""
    match = re.search(r'(<script type="application/json" id="deck-motion">)(.*?)(</script>)', template_html, re.S)
    if not match:
        raise ValueError('script "deck-motion" non trovato nel template: il template è cambiato?')
    motion = json.loads(match.group(2))
    motion["slides"][position:position + old_count] = [SLIDE_STATE] * new_count
    return (template_html[:match.start(2)] + json.dumps(motion, ensure_ascii=False, separators=(",", ":"))
            + template_html[match.end(2):])


def run_slides(results_dir, template_path=TEMPLATE):
    """Comando `slide`: genera le slide del Blocco 3 e le inserisce nel template."""
    template_path = Path(template_path)
    template_html = template_path.read_text(encoding="utf-8")
    base = template_html[:template_html.index(START_MARKER)] if START_MARKER in template_html else template_html
    first_id = base.count('<section class="deck-slide"') + 1
    slides = build_slides(Path(results_dir), first_id, extract_logos(base))
    template_path.write_text(insert_slides(template_html, slides, len(slides)), encoding="utf-8")
    print(f"{len(slides)} slide (id {first_id}-{first_id + len(slides) - 1}) inserite in {template_path}")
