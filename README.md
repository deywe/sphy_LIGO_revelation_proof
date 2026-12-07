# HARPIA-VISION VOYNITCH KARDASHEV II — API Manual & Zero-Math Auditor

This repository brings together the technical manual-article in **IEEEtran** format (in both Portuguese and English) along with the **Zero-Math** auditor script (`auditor_zero_math_json_hdf5_v1.py`), designed to prove that processed and exported data match the original **LIGO** data identically.

## Repository Contents

* **`Manual_IEEE.pdf`** — Portuguese version of the technical manual-article in `IEEEtran` format, covering the left panel architecture, Multi-Cloud module, qubit indicator and *Open-Hood Telemetry* (SHA-256), central rendering, right panel controls, and deterministic field proofs.

* **`Manual_IEEE_en.pdf`** — English version of the technical manual-article in `IEEEtran` format (`API Usage Manual and Deterministic Telemetry Architecture: HARPIA-VISION VOYNITCH KARDASHEV II`).

* **`auditor_zero_math_json_hdf5_v1.py`** — Python **Zero-Math** auditor to verify and prove data identity between JSON exports/files and LIGO `.hdf5` datasets, without mathematical reinterpretation or alteration of original values.

## How to Use the Zero-Math Auditor

Run the Python script passing the JSON reference/export files and the LIGO `.hdf5` dataset according to the options supported by the script:

```
python auditor_zero_math_json_hdf5_v1.py --help

```

Refer to **`Manual_IEEE.pdf`** (PT) or **`Manual_IEEE_en.pdf`** (EN) for full details on the architecture, deterministic telemetry, and export workflows.

**Deywe Okabe**

*Harpia Quantum* · *Black Swan Research*
https://harpia.cloud-ip.cc/api/sphy_naves_v1/
