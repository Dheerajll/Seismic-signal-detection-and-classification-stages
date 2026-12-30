import csv
from pathlib import Path

output = Path("outputs/sources.tsv")

if output.exists():
    raise SystemExit("Output already exists.")

fields = [
    "source_id", "type", "citation", "url",
    "verification", "licence", "labels_provenance",
    "suitability", "limitations", "evidence"
]

rows = [
    (
        "DOC-001", "documentation",
        "EarthScope FDSNWS Dataselect v1",
        "https://service.earthscope.org/fdsnws/dataselect/docs/1/",
        "documentation checked", "unknown", "not applicable",
        "waveform retrieval", "Does not establish archive coverage",
        "DOC-001"
    ),
    (
        "DOC-002", "documentation",
        "EarthScope FDSNWS Station v1",
        "https://service.earthscope.org/fdsnws/station/1/",
        "documentation checked", "unknown", "not applicable",
        "response metadata", "Does not establish waveform continuity",
        "DOC-002"
    ),
    (
        "DOC-003", "documentation",
        "EarthScope MUSTANG Metrics v1",
        "https://service.earthscope.org/mustang/metrics/1/",
        "notice checked", "unknown", "not applicable",
        "service status", "Status may change",
        "DOC-003"
    ),
    (
        "USGS-us7000tbwb", "catalogue",
        "USGS M5.2 Landslide near Kodari, Nepal",
        "https://earthquake.usgs.gov/earthquakes/eventpage/us7000tbwb",
        "owner-reported query", "unknown",
        "USGS event ID and classification",
        "target identity", "Origin differs from paper by 6 s",
        "E-002"
    ),
    (
        "Adhikari-2026", "paper",
        "Tsangbu Ri slope failure triggers massive flash flood across "
        "the Himalaya and shakes the globe – the seismic observations",
        "https://doi.org/10.26443/seismica.v5i2.3433",
        "publisher citation and article text checked",
        "CC BY 4.0 article", "Published event location and seismic observations",
        "target identity and scientific context",
        "Relocated origin and coordinates differ from USGS",
        "E-002"
    ),
    (
        "DATA-001", "catalogue",
        "Public Data Resources for the 26 August 2026 Nepal Hazard Cascade",
        "https://doi.org/10.5281/zenodo.23034746",
        "partially verified", "unknown",
        "Third-party catalogue; asset provenance needs checking",
        "access reference", "Full linked asset not independently checked",
        "DATA-001"
    ),
    (
        "PROPOSAL-WANG", "candidate dataset",
        "Wang et al. 2026 rockfall waveform dataset",
        "", "proposal only", "unknown", "unknown",
        "unassessed", "Rockfall labels require SC suitability review",
        "Workflow PDF p. 15"
    ),
    (
        "PROPOSAL-STEAD", "candidate dataset",
        "Mousavi et al. 2019 STEAD",
        "", "proposal only", "unknown", "unknown",
        "possible EQ and NO examples", "Event grouping and licence unverified",
        "Workflow PDF p. 15"
    ),
    (
        "PROPOSAL-SEISMICDF", "candidate dataset",
        "Song 2026 SeismicDF",
        "https://doi.org/10.5281/zenodo.20120785",
        "proposal only", "unknown", "Provenance limitations reported in proposal",
        "possible external test",
        "DOI, labels and suitability require independent review",
        "Workflow PDF pp. 14–15"
    ),
]

with output.open("x", newline="", encoding="utf-8") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(fields)
    writer.writerows(rows)

print("Sources recorded:", len(rows))
print("Output:", output)