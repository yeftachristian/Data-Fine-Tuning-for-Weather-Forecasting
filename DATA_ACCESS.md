# Data access and attribution

## Public Open-Meteo material

Source: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), weather API software citation DOI10.5281/zenodo.14582479. Provider license/terms: https://open-meteo.com/en/licence and https://open-meteo.com/en/terms. Data attribution: Open-Meteo, CC BY4.0 (https://creativecommons.org/licenses/by/4.0/).

The supplied hourly snapshot is preserved in the release asset. Derived series convert naive requested Asia/Singapore UTC+8 timestamps to Asia/Jakarta UTC+7. Temperature and humidity use (2*x07+x13+x18)/4. Daily rainfall sums preceding-hour endpoints08D through07D+1. Quality control, merged duplicate districts and training-only scaling are documented in the protocol and executed source. Changes were made by the research authors with AI-assisted implementation and verification. Backend versions/acquisition times are not fully recoverable from the source archive; the snapshot and hashes identify the actual evaluated inputs.

## BMKG material needed for complete station reproduction

BMKG Data Online: https://dataonline.bmkg.go.id/. Station: Hang Nadim, coordinates1.11667N104.11667E. Obtain authorized daily TAVG, RH_AVG and RR exports for16June2024–15June2026 under BMKG's access conditions. No permission for unrestricted redistribution is inferred from possession of the source exports.

Place the24 original-format XLSX exports in `Benedict_eksperimen/sumber/v5/data/raw/bmkg/` locally. `aligned_data.py` expects a TANGGAL header, dd-mm-yyyy dates, and TAVG/RH_AVG/RR columns. It maps the rainfall reading date D+1 to label D, treats8888 as missing in the primary analysis and as zero in the sensitivity, and treats9999 as missing. Both inputs and targets are rebuilt for that sensitivity.

`python Benedict_eksperimen/lanjutan_20261210/aligned_data.py` creates the two station aligned CSVs locally. This requires the public hourly snapshot from the release asset as well. Check `aligned_input_manifest.csv` against the original supplied snapshot if you have the same authorized exports. Newly downloaded/revised records may differ; report such differences instead of claiming bitwise identity.

The source folder originally supplied by the authors was Google Drive folder1nbitaMi3prV0mTfsSxhjRA8E1IDaCiSQ, accessed10December2026. Its contents are not incorporated wholesale into this public repository.

## Excluded data

No raw BMKG XLSX, aligned BMKG CSV, or foldB per-window NPZ is uploaded. The final model weights were trained/selected using gridded client/public data, not station observations. Their publication does not release the station inputs. Aggregate station metrics and comparisons support inspection of reported results but are not a substitute for the withheld measurements.
