# Beat-after-contraction-counter-for-CytoCypher-Excel-exports.
This project detects and classifies contraction peaks in time-series recordings by separating MAIN beats from AFTER-contractions (secondary peaks occurring after a main peak within the same transient). It then computes summary rhythm metrics and produces analysis outputs suitable for downstream QC and reporting.

## 1) Why this code exists

CytoCypher recordings often contain:
- **Main beats** (the paced/primary contractions), and
- **After-contractions** (secondary peaks that happen after a main beat).

If you simply count “all peaks”, you will overestimate BPM, and you will not be able to quantify arrhythmia-like events.

This script solves that by:
- Detecting peaks in the trace,
- Separating **MAIN beats** from **AFTER-contractions** using timing + prominence rules,
- Returning **BPM**, counts, a table of events, and an optional plot.


## 2) What it expects as input (IMPORTANT)

The script reads **one Excel sheet** exported from CytoCypher, where:
- Each transient is stored as a **row**
- The raw trace is stored in columns starting with **`"y "`** (example: `y 0`, `y 1`, …).  
If those `y ` columns are missing, the script raises an error.

### How to export the correct file in CytoCypher (based on your screenshot)

In **Export Transient Analysis Results**:
1. **Transients to export:** `Individual transients`
2. **Save as file format type:** `(XLSX) Microsoft Excel`
3. **Data grouped in:** **Select `Multiple sheet/file`**  
4. Enable **Export individual data points**.  
5. Click **Export**.

> Temporary solution: select the sheet you are interested in and create a new XLXS file with all the information from the sheet. 

## 3) Basic architecture 

The script is intentionally modular. The main pipeline is:

1. **Load + sanity checks**
   - Read Excel
   - Confirm `y ` columns exist
   - Read sampling frequency (`Sampling Frequency`) and start time (`Begin (seconds)`) if present, otherwise use defaults. 

2. **Build one continuous signal**
   - Choose global peak direction (flip sign if needed so peaks become positive)
   - Baseline-shift each transient (percentile)
   - Concatenate all transients into one long trace (keeps transient IDs internally)

3. **Noise screen**
   - Compute a robust global SNR using MAD
   - If SNR is below a threshold, return “0 beats” (prevents nonsense results on very noisy/corrupted traces). 

4. **Peak detection (ultra-sensitive pass)**
   - `scipy.signal.find_peaks` with a very low initial prominence
   - Filter by width (removes very narrow noise spikes and extremely wide artefacts)

5. **Automatic prominence thresholds**
   - Compute `strong_thr` for MAIN beats and `weak_thr` for AFTER candidates from the prominence distribution
   - Includes a “heavy-tail guard” so shoulders/small peaks don’t become MAIN when a few peaks are huge. 

6. **Classify + clean MAIN beats**
   - MAIN = peaks with prominence ≥ `strong_thr`
   - Deduplicate MAIN peaks that are too close (plateau/shoulders inside one beat)

7. **Detect AFTER-contractions**
   - Look for weaker peaks **after** each MAIN beat inside a time window
   - Require:
     - minimum delay after main (`min_after_delay_s`)
     - not too close to the next main beat (`min_pre_main_gap_s`)
     - after peak must be weaker than main (ratio rule)
     - local noise-based threshold
     - shape check (“peak should drop after itself”)
   - **End-guard**: ignore peaks too close to the end of the recording to avoid counting truncated peaks. 

8. **Outputs**
   - `bpm`, `n_main`, `n_after`
   - `events_df` table (time, type, amplitude, prominence, width, transient index)
   - `meta` dictionary (thresholds, SNR, duration, orientation decision, etc.) 


## 4) Main features (what the script already does)

### a) Noise check (global file quality gate)
- Robust SNR computed from MAD.
- If `snr < min_snr`, the script returns 0 beats (prevents false positives in bad files).

### b) Corrupted / incorrect input detection
- If no columns start with `y ` → **hard error** explaining what is missing. 
- If sampling frequency columns are missing, → uses a default value (safe fallback). 
- Handles empty traces and returns empty outputs instead of crashing. 

### c) Tested datasets (practical validation)
Checked on:
- **Isolated adult human cardiomyocytes** (sarcomere shortening)
- **Adult rat cardiomyocytes** (sarcomere shortening)
- **Rat neonatal cardiomyocytes** using **pixel correlation** traces

(These tests were used to tune the default parameters and the directionality logic.)

### d) Peak directionality detection (important for pixel correlation)
Some signals have negative-going peaks depending on the export type.
The script:
- Automatically decides whether to invert the signal so contractions become **positive peaks**
- Applies that decision consistently to the whole file.

### e) Export instructions (so the file matches the parser)
See section **“What it expects as input”**.
Key requirement: **one Excel sheet** containing `y ` trace columns.

### f) Current limitation: single sheet only
- Right now, the loader reads **one sheet**.
- If you export “multiple sheets/files”, you will need to merge/convert first.
- Extension idea: iterate over all sheets and produce a combined output Excel (events per sheet + summary table).

### Extra important safeguards you may not have listed
- **Width filtering**: rejects ultra-narrow spikes and very wide artefacts.
- **Local noise gating** for after-contractions: after peaks must beat a local MAD-based threshold.
- **Ratio rule**: after-contraction prominence must be smaller than the main beat prominence.
- **End-guard** (`after_end_guard_s`): prevents the “truncated last peak counted as after-contraction” problem. 


## 5) How to run (quick start)

### Dependencies
- Python 3.9+
- numpy, pandas, matplotlib
- scipy

Install:
```bash
pip install numpy pandas matplotlib scipy
