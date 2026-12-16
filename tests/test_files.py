"""Filtro delle aree di train: lettura della lista e scelta delle aree.

Casi fatti a mano su file sintetici, senza DATA/.
"""

import numpy as np
import pytest

from src.data import (EXCLUDED_TRAIN, SPLIT_DIRS, TRAIN_AREAS_FILE, excluded_train_areas, filter_train_areas,
                      list_areas, read_area_list, split_dir)


def test_read_area_list_ignora_commenti_e_righe_vuote(tmp_path):
    path = tmp_path / "lista.txt"
    path.write_text("# commento\n29SND\n\n  30TXS  \n# altro\n", encoding="utf-8")
    assert read_area_list(path) == ["29SND", "30TXS"]


@pytest.mark.parametrize("text, message", [
    ("# solo commenti\n\n", "nessuna area"),
    ("29SND\n30TXS\n29SND\n", "ripetute"),
])
def test_read_area_list_si_ferma_su_lista_sbagliata(tmp_path, text, message):
    path = tmp_path / "lista.txt"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_area_list(path)


def test_read_area_list_file_mancante(tmp_path):
    with pytest.raises(FileNotFoundError, match="lista delle aree"):
        read_area_list(tmp_path / "non_esiste.txt")


def test_filter_train_areas_tiene_solo_la_lista_in_ordine():
    """Su disco A, B, C, D; lista {D, B} -> B, D (ordine del disco, non della lista)."""
    assert filter_train_areas(["A", "B", "C", "D"], {"D", "B"}) == ["B", "D"]


def test_filter_train_areas_si_ferma_se_manca_un_area():
    with pytest.raises(ValueError, match=r"\['Z'\]"):
        filter_train_areas(["A", "B"], {"A", "Z"})


def test_list_areas_filtra_solo_train(tmp_path, monkeypatch):
    """Stesse 3 aree su disco in train e in id: train ne vede 2 (lista), id tutte e 3."""
    monkeypatch.setattr("src.data.files.train_areas", lambda: frozenset({"A", "C"}))
    for split in ("train", "id"):
        d = tmp_path / SPLIT_DIRS[split]
        d.mkdir()
        for area in ("A", "B", "C"):
            np.savez(d / f"{area}.npz", x=np.zeros(1))
    assert list_areas(tmp_path, "train") == ["A", "C"]
    assert list_areas(tmp_path, "id") == ["A", "B", "C"]


def test_aree_escluse_a_mano():
    # Su disco A, B, C, D; lista B, D -> escluse A, C (il complemento, in ordine).
    assert excluded_train_areas(["A", "B", "C", "D"], {"D", "B"}) == ["A", "C"]
    with pytest.raises(ValueError, match=r"\['Z'\]"):
        excluded_train_areas(["A", "B"], {"A", "Z"})


def test_list_areas_aree_escluse(tmp_path, monkeypatch):
    """Le aree escluse stanno nella cartella di train e sono quelle fuori dalla lista."""
    monkeypatch.setattr("src.data.files.train_areas", lambda: frozenset({"A", "C"}))
    d = tmp_path / SPLIT_DIRS["train"]
    d.mkdir()
    for area in ("A", "B", "C", "D"):
        np.savez(d / f"{area}.npz", x=np.zeros(1))
    assert split_dir(tmp_path, EXCLUDED_TRAIN) == d
    assert list_areas(tmp_path, EXCLUDED_TRAIN) == ["B", "D"]
    assert list_areas(tmp_path, "train") == ["A", "C"]


def test_lista_dei_docenti_versionata():
    """Il file della repo ha le 31 aree dei docenti (email del 4 dicembre)."""
    areas = read_area_list(TRAIN_AREAS_FILE)
    assert len(areas) == 31
    assert areas[0] == "29SND" and areas[-1] == "34TFP"
