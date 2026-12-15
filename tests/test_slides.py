"""Test su dati sintetici (senza DATA/) per le slide dei risultati: formattazione e inserimento nel template."""

import json
import re

import pytest

from src.reporting.slides import (END_MARKER, SLIDE_STATE, START_MARKER, calibration_effect, extract_logos, highlight_row,
                                 insert_slides, mean_rows, num, paired_range, pct, signed,
                                 step_coverage_range)


def _template(n_slides=3):
    """Template minimo: n_slides slide (la 2 con i loghi) e l'array delle voci."""
    logos = ('<div data-frame-id="e2-x"><div><img alt="Logo Università Campus Bio-Medico di Roma" src="u">'
             '<img alt="Logo ArCo" src="a"></div></div>')
    sections = []
    for i in range(1, n_slides + 1):
        body = logos if i == 2 else ""
        sections.append(f'<section class="deck-slide" id="{i}" data-label="slide {i}"><div class="deck-fit"><div>'
                        f'<div>{body}</div></div></div></section>')
    motion = json.dumps({"w": 1920, "slides": [{"bg": f"#{i}"} for i in range(n_slides)]})
    return (f'<html><script type="application/json" id="deck-motion">{motion}</script><main>'
            + "\n".join(sections) + "</main></html>")


def _motion(template_html):
    return json.loads(re.search(r'id="deck-motion">(.*?)</script>', template_html, re.S).group(1))["slides"]


def test_formati_con_la_virgola_a_mano():
    assert num(0.0127) == "0,0127" and num(0.6518, 3) == "0,652"
    assert pct(0.8104) == "81,0%" and pct(0.7456, 0) == "75%"
    assert signed(-0.0003) == "−0,0003" and signed(0.0006) == "+0,0006" and signed(0.0) == "0,0000"


def test_media_dei_3_indici_con_numeri_float():
    rows = [{"modello": "m", "insieme": "id", "indice": "media", "MASE": "0.5"},
            {"modello": "m", "insieme": "id", "indice": "NDVI", "MASE": "0.9"}]
    assert mean_rows(rows) == {("m", "id"): {"modello": "m", "insieme": "id", "indice": "media", "MASE": 0.5}}


def test_estremi_della_differenza_appaiata():
    rows = [{"modello": "a", "insieme": "val-cubi", "diff CRPS": v} for v in ("0.0003", "0.0006", "0.0003")]
    assert paired_range(rows, "a", "val-cubi") == (0.0003, 0.0006)
    with pytest.raises(ValueError, match="attese 3 righe"):
        paired_range(rows[:2], "a", "val-cubi")


def test_coverage_degli_step_2_e_3_a_mano():
    """Solo gli step 2 e 3 di val-zone: lo step 1 (0.99) e val-cubi (0.10) non entrano negli estremi."""
    rows = [{"insieme": part, "gruppo": "step", "valore": step, "indice": index, "COVERAGE": cov}
            for part, base in (("val-zone", None), ("val-cubi", "0.10"))
            for step, covs in (("1", ("0.99",) * 3), ("2", ("0.751", "0.763", "0.777")), ("3", ("0.757", "0.751", "0.768")))
            for index, cov in zip(("NDVI", "GNDVI", "EVI"), covs if base is None else (base,) * 3)]
    assert step_coverage_range(rows, "val-zone") == (0.751, 0.777)
    with pytest.raises(ValueError, match="attese 6 righe"):
        step_coverage_range(rows[:4], "val-zone")


def test_riquadri_con_mase_modello_e_quantile_regression():
    rows = {("ens-finale-calibrato", "id"): {"MASE": 0.775}, ("quantreg", "id"): {"MASE": 0.887}}
    html_row = highlight_row(rows, (("In distribuzione", "id", "#000"),))
    assert "MASE 0,775 contro 0,887 della quantile regression" in html_row


def test_loghi_estratti_dalla_slide_2():
    logos = extract_logos(_template())
    assert logos.startswith('<div data-frame-id="e2-x">') and "Logo ArCo" in logos and logos.count("<div") == logos.count("</div>")


def test_inserimento_in_fondo_e_voci_dell_array():
    new = ['<section class="deck-slide" id="4"></section>', '<section class="deck-slide" id="5"></section>']
    result = insert_slides(_template(3), new, 2)
    assert result.index('data-label="slide 3"') < result.index(START_MARKER) < result.index(END_MARKER)
    assert result.count('<section class="deck-slide"') == 5
    assert _motion(result)[:3] == [{"bg": "#0"}, {"bg": "#1"}, {"bg": "#2"}] and _motion(result)[3:] == [SLIDE_STATE] * 2


def test_rilanciare_sostituisce_le_slide_senza_duplicarle():
    first = insert_slides(_template(3), ['<section class="deck-slide" id="4"></section>'], 1)
    again = insert_slides(first, ['<section class="deck-slide" id="4"></section>',
                                  '<section class="deck-slide" id="5"></section>'], 2)
    assert again.count(START_MARKER) == 1 and again.count('<section class="deck-slide"') == 5
    assert len(_motion(again)) == 5 and _motion(again)[:3] == [{"bg": "#0"}, {"bg": "#1"}, {"bg": "#2"}]


def test_il_totale_delle_slide_si_aggiorna_su_tutto_il_deck():
    template = _template(3).replace('id="1"', 'id="1" aria-label="Slide 1 of 3"')
    result = insert_slides(template, ['<section class="deck-slide" id="4" aria-label="Slide 4 of 4"></section>'], 1)
    assert 'aria-label="Slide 1 of 4"' in result and 'of 3"' not in result


def test_effetto_della_calibrazione_prima_e_dopo_per_split():
    # Validation 0,74 -> 0,81; sui test (id, ood-s, ood-t) da 0,65-0,68 a 0,73-0,76, scritti come intervallo.
    before = {"validation": 0.74, "id": 0.68, "ood-s": 0.66, "ood-t": 0.65}
    after = {"validation": 0.81, "id": 0.76, "ood-s": 0.74, "ood-t": 0.73}
    rows = {**{("ens-finale", s): {"COVERAGE": c} for s, c in before.items()},
            **{("ens-finale-calibrato", s): {"COVERAGE": c} for s, c in after.items()}}
    assert calibration_effect(rows) == ("Con la calibrazione la coverage sale: validation da 74,0% a 81,0% (attesa 80%), "
                                        "test da <span style=\"white-space: nowrap;\">65-68%</span> a "
                                        '<span style="white-space: nowrap;">73-76%</span>. MAE e MASE non cambiano.')
