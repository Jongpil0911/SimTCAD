# Reference data / 측정 및 기준 데이터

Place your measured, literature, or analytic curves here as CSV, TSV, or XLSX files.
측정 데이터나 문헌·해석식 기준 데이터를 CSV, TSV, XLSX 형식으로 이 폴더에 넣으세요.

Optional metadata for 'idvg.csv' goes into 'idvg.csv.json':

~~~json
{
  "x": "Vg",
  "y": "*",
  "units": {"Vg": "V", "y": "A", "W": "um"},
  "meta": {"device": "nMOS", "W": 100, "T": 300, "tag": "measured"},
  "source": {"doi": "", "figure": "", "curve": ""}
}
~~~

The interactive shell lists these files with 'meas' and loads them with 'meas load <file>'.
See docs/python_api.md, section 5.
