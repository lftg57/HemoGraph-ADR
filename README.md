Mapping the perforator network of venous leg ulcers across six vascular laboratories
====================================================================================

*HemoGraph-ADR · Duplex ultrasonography · Venous anatomy*

A duplex examination may document the deep and superficial veins while leaving a perforator unexamined. HemoGraph-ADR preserves that distinction when it maps the connections between the veins and the skin territory around an ulcer.

### From a measurement to a territory

Each limb forms a directed network. The nodes carry reflux time, diameter, flow direction and anatomical level. Five types of connection link fifteen anatomical groups. An observation mask distinguishes a missing measurement from a measured zero.

Four rounds of message passing bring information from connected segments into each perforator group. The model assigns a grade from 0 to 3 in the medial calf, posterior calf, lateral calf, popliteal fossa and thigh. Independent image review supplies the reference grades.

### Across laboratories

**A–E · Development**  
Both limbs of a patient stay together throughout cross-validation. Training varies acquisition conditions across six environments and minimizes the largest loss in each batch.

**F · External evaluation**  
The sixth laboratory provides an independent comparison across sites. A separate 2024 cohort from laboratories A–E measures performance over time.

**A, C and F · Prospective observation**  
The silent study records coverage, time from report signing, alert burden and agreement with the reviewed territory. A separate five-week extension at laboratory A examines clinician responses.

### Reading the results

The analysis distinguishes detection in a limb from identification of the correct perforator group. It reports discrimination with patient-clustered confidence intervals, calibration and predictive values at the study threshold of 0.32. The recurrence analysis follows each limb for twelve months after the index examination.

### Working with the archive

The study uses restricted clinical records. The package contains the analysis software only. Work with an authorized, de-identified archive in a separate directory. Supply either `duplex.jsonl` or four linked tables named `studies.csv`, `segments.csv`, `links.csv` and `assessments.csv`. The field definitions in `intake.py` describe the local exchange format.

Run the following commands from `code` with Python 3.14. Replace `records` and `results` with the input and output directories for the study.

```sh
python -m pip install -r requirements.txt
python laboratory.py cohorts records results/cohorts.json
python laboratory.py train records results/training.json
python laboratory.py compare records results/comparison.json --methods full without_randomisation
```

The cohort command compares archive counts with the published tables. Training settings are in `laboratory.yaml`. The comparison command fits each selected model on the development data and writes aggregate results for the available cohorts.
