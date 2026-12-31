"""Tests for reference-data loading, comparison, calibration, and REPL commands."""

from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

import simtcad as ot
from simtcad.compat import SimTCADShell, Session


@pytest.fixture(scope="module")
def mos_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("meas")
    dev = ot.mosfet(L_gate_um=1.0, t_ox_nm=15.0, Na_sub=1e17)
    v = np.linspace(0.0, 1.8, 13)
    sw1 = dev.sweep("gate", v, fixed={"drain": 0.05})
    sw2 = dev.sweep("gate", v, fixed={"drain": 0.5})
    rng = np.random.default_rng(7)
    i1 = np.abs(sw1.current("drain")) * np.exp(rng.normal(0.0, 0.02, len(v)))
    i2 = np.abs(sw2.current("drain")) * np.exp(rng.normal(0.0, 0.02, len(v)))
    width_um = 100.0
    width_cm = width_um * 1e-4
    p = d / "idvg.csv"
    lines = ["Vg,Id"] + [f"{a:.8g},{b * width_cm:.10e}" for a, b in zip(v, i1)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    multi = d / "multi.tsv"
    lines = ["Vg\tVd=0.05\tVd=0.5"] + [
        f"{a:.8g}\t{b / 10:.10e}\t{c / 10:.10e}" for a, b, c in zip(v, i1, i2)
    ]
    multi.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"dir": d, "csv": p, "multi": multi, "sw1": sw1, "sw2": sw2, "i1": i1, "W": width_um}


def _load(mos_data):
    return ot.load_measurement(
        mos_data["csv"], x="Vg", y="Id",
        units={"Id": "A", "Vg": "V", "W": "um"},
        meta={"device": "nMOS", "W": mos_data["W"], "T": 300, "tag": "measured"},
    )


def test_load_and_compare_noisy_measurement(mos_data, tmp_path):
    m = _load(mos_data)
    assert np.allclose(m.y, mos_data["i1"], rtol=1e-8)
    c = ot.compare(mos_data["sw1"], m)
    assert c.metrics["subthreshold_rms_log10"] < 0.05
    assert c.metrics["on_rms_relative_error"] < 0.1
    for key in ("Vth", "SS", "Ion", "Ioff"):
        e = c.extracted[key]
        assert e["simulation"] is not None and e["reference"] is not None
        assert e["difference"] == pytest.approx(e["simulation"] - e["reference"])
    assert c.extracted["BV"]["simulation"] is None
    files = c.export(tmp_path / "report")
    for p in files.values():
        assert p.is_file() and p.stat().st_size > 0
    meta = json.loads(files["json"].read_text())
    assert meta["status"] == "uncalibrated"
    assert meta["reference"]["tag"] == "measured"
    pytest.importorskip("plotly", reason="interactive Plotly HTML output requires the optional plotly package")
    html, _ = c.plot(tmp_path / "overlay.html")
    assert html.is_file()
    scaled = ot.compare(mos_data["sw1"], m, unit="A/um")
    assert scaled.extracted["Ion"]["simulation"] == pytest.approx(c.extracted["Ion"]["simulation"] * 1e-4)


def test_units_and_tags(mos_data, tmp_path):
    assert ot.convert_current([1.0], "A/mm", "A/cm")[0] == pytest.approx(10.0)
    assert ot.convert_current([1.0], "A/um", "A/cm")[0] == pytest.approx(1e4)
    assert ot.convert_current([2e-3], "A", "A/cm", w_cm=1e-2)[0] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="width"):
        ot.load_measurement(mos_data["csv"], x="Vg", y="Id", units={"Vg": "V", "Id": "A"})
    with pytest.raises(ValueError, match="tag"):
        ot.load_measurement(mos_data["csv"], x="Vg", y="Id", units={"Vg": "V", "Id": "A/cm"},
                            meta={"tag": "unknown"})
    with pytest.raises(ValueError, match="tool"):
        ot.load_measurement(mos_data["csv"], x="Vg", y="Id", units={"Vg": "V", "Id": "A/cm"},
                            meta={"tag": "simulated-literature"})
    lit = ot.load_measurement(
        mos_data["multi"], x="Vg", y="*",
        units={"Vg": "V", "y": "A/mm"},
        meta={"tag": "simulated-literature", "tool": "reference-tool", "model": "drift-diffusion"},
        source={"doi": "10.0000/example", "figure": "Fig. 3", "curve": "Vd=0.05"},
    )
    assert lit.source["doi"] == "10.0000/example"
    c = ot.compare([mos_data["sw1"], mos_data["sw2"]], lit)
    assert [x.name for x in c.curves] == ["Vd=0.05", "Vd=0.5"]
    for cc in c.curves:
        assert cc.metrics["subthreshold_rms_log10"] < 0.05
    one = ot.compare(mos_data["sw2"], lit)
    assert [x.name for x in one.curves] == ["Vd=0.5"]
    ana = ot.load_measurement(mos_data["multi"], y="Vd=0.5", units={"Vg": "V", "Vd=0.5": "A/mm"},
                              meta={"tag": "analytic"})
    assert ana.tag == "analytic"


def test_xlsx(tmp_path):
    _make_xlsx(tmp_path / "data.xlsx")
    m = ot.load_measurement(tmp_path / "data.xlsx", x="Vg", y="Id",
                            units={"Vg": "V", "Id": "A/um"})
    assert np.allclose(m.y, [1e-8, 1e-5, 1e-2, 10.0])
    from simtcad.measurements import _read_xlsx_builtin
    raw = _read_xlsx_builtin(tmp_path / "data.xlsx", "Data")
    assert raw[0] == ["Vg", "Id"] and len(raw) == 5


def _make_xlsx(path: Path):
    rows = [("Vg", "Id"), (0, 1e-12), (0.5, 1e-9), (1.0, 1e-6), (1.5, 1e-3)]
    xr = ['<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>Id</t></is></c></row>']
    for i, (a, b) in enumerate(rows[1:], 2):
        xr.append(f'<row r="{i}"><c r="A{i}"><v>{a}</v></c><c r="B{i}"><v>{b}</v></c></row>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml",
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                   '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
                   '</Types>')
        z.writestr("_rels/.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
                   '</Relationships>')
        z.writestr("xl/workbook.xml",
                   '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                   'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                   '<sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                   '</Relationships>')
        z.writestr("xl/sharedStrings.xml",
                   '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1" uniqueCount="1">'
                   '<si><t>Vg</t></si></sst>')
        z.writestr("xl/worksheets/sheet1.xml",
                   '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                   + "".join(xr) + "</sheetdata></worksheet>".replace("sheetdata", "sheetData"))


def test_breakdown_comparison(tmp_path):
    from simtcad.api import SweepResult
    v = np.linspace(0, 20, 21)
    sim_i = 1e-12 + 1e-4 * np.exp((v - 16.0) / 0.5)
    ref_i = 1e-12 + 1e-4 * np.exp((v - 16.5) / 0.5)
    p = tmp_path / "bv.csv"
    p.write_text("Vd,Id\n" + "".join(f"{a},{b}\n" for a, b in zip(v, ref_i)))
    m = ot.load_measurement(p, x="Vd", y="Id", units={"Vd": "V", "Id": "A/cm"},
                            meta={"tag": "analytic", "analysis": "breakdown"})
    sw = SweepResult(terminal="drain", voltages=v, currents={"drain": sim_i})
    c = ot.compare(sw, m, bv_current=1e-4)
    assert c.extracted["BV"]["simulation"] == pytest.approx(16.0, abs=1e-3)
    assert c.extracted["BV"]["difference"] == pytest.approx(-0.5, abs=1e-3)


@pytest.fixture()
def diode_meas(tmp_path):
    true = ot.pn_diode(nx_half=15, ny=3, Na=2e16, Nd=1e16)
    v = np.linspace(0.2, 0.65, 10)
    sw = true.sweep("anode", v)
    rng = np.random.default_rng(3)
    cur = np.abs(sw.current("anode")) * np.exp(rng.normal(0, 0.005, len(v)))
    p = tmp_path / "diode.csv"
    p.write_text("Va,Ia\n" + "".join(f"{a:.8g},{b:.10e}\n" for a, b in zip(v, cur)))
    return ot.load_measurement(p, x="Va", y="Ia", units={"Va": "V", "Ia": "A/cm"})


def test_calibration_python_device(diode_meas, tmp_path):
    dev = ot.pn_diode(nx_half=15, ny=3, Na=5e16, Nd=1e16)
    with pytest.raises(ValueError):
        ot.calibrate(dev, diode_meas, {})
    with pytest.raises(KeyError):
        ot.calibrate(dev, diode_meas, {"not_a_parameter": (1, 2)})
    with pytest.raises(ValueError, match="outside"):
        ot.calibrate(dev, diode_meas, {"Na": (1e15, 1e16)})
    assert dev.info().get("status") is None

    fit = ot.calibrate(dev, diode_meas, {"T": (290.0, 310.0), "Na": (1e16, 6e16)}, max_evals=3)
    assert 1e16 <= fit.parameters["Na"] <= 6e16
    fit = ot.calibrate(ot.pn_diode(nx_half=15, ny=3, Na=5e16, Nd=1e16), diode_meas,
                       {"Na": (1e16, 6e16)}, max_evals=8)
    assert fit.parameters["Na"] == pytest.approx(2e16, rel=0.15)
    assert set(fit.record["parameters"]) == {"Na"}
    assert fit.comparison.calibrated
    assert fit.device._builder["values"]["Nd"] == 1e16
    assert fit.device.info()["status"] == "calibrated"
    again = fit.device.sweep("anode", [0.2, 0.3, 0.4])
    assert again.calibration["status"] == "calibrated"
    out = again.to_csv(tmp_path / "fit.csv")
    assert Path(str(out) + ".calibration.json").is_file()
    rep = fit.comparison.export(tmp_path / "rep")
    assert "calibrated" in rep["metrics_csv"].read_text()


def test_calibration_deck(diode_meas, tmp_path):
    deck = Path(__file__).parent / "fixtures" / "triage" / "si_diode" / "Diode_des.cmd"
    dev = ot.load(deck, output_root=tmp_path / "out")
    fit = ot.calibrate(dev, diode_meas, {"device.Na": {"bounds": [1.0e16, 4.0e16], "scale": "log"}},
                       terminal="anode", max_evals=6)
    assert fit.comparison.calibrated
    assert fit.parameters["device.Na"] == pytest.approx(2e16, rel=0.3)
    sw = dev.solve()
    manifest = json.loads(Path(sw.flow_run.manifest_path).read_text())
    assert manifest["status"] == "calibrated"


def test_repl_measurements(mos_data, tmp_path, monkeypatch):
    folder = tmp_path / "measurements"
    folder.mkdir()
    (folder / "idvg.csv").write_text(mos_data["csv"].read_text())
    (folder / "idvg.csv.json").write_text(json.dumps({
        "x": "Vg", "y": "Id",
        "units": {"Vg": "V", "Id": "A", "W": "um"},
        "meta": {"W": mos_data["W"], "T": 300, "tag": "measured", "device": "nMOS"},
    }))
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.chdir(tmp_path)
    buf = io.StringIO()
    sess = Session(output_root=tmp_path / "out")
    sess.attach(ot.mosfet())
    sess.last_sweep = mos_data["sw1"]
    sess.device.last_result = mos_data["sw1"]
    sh = SimTCADShell(session=sess, stdout=buf)
    sh.run_script("meas; meas load; compare out=report; meas load idvg.csv x=Vg y=Id xunit=V yunit=A W=100um")
    text = buf.getvalue()
    assert "error:" not in text, text
    assert "Loaded reference" in text
    assert (tmp_path / "report" / "comparison.png").is_file()
    assert sess.comparison is not None
