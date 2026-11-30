# Inference Latency Research Dashboard

**Topic:** AIP-01 — Inference Latency Spikes  
**Project:** Flask research dashboard extending the Activity 10 application  
**Student:** ADONIS — TUPM-26-1828

The project retains Activity 10's Flask/Jinja application, Flask-WTF forms, SQLAlchemy/SQLite account storage, and Flask-Login authentication. It adds a reproducible NumPy/Pandas analysis pipeline, a protected dashboard, static charts, and interactive workload animations. It explores total inference latency, time to first token (TTFT), and throughput by prompt length for the `vLLM` rows in the Hugging Face `rbgo/llm-inference-benchmark` dataset. The records are cross-sectional benchmark conditions, not timestamped production telemetry. IQR outliers are statistical flags, not proof of system faults.

## Dataset and approval status

- **Dataset:** <https://huggingface.co/datasets/rbgo/llm-inference-benchmark>
- **CSV:** `LLM-inference-benchmark-3.csv` (downloaded by the pipeline on first analysis run)
- **Observed source schema:** `Token_Count`, `TTFT`, `Latency`, `Tokens-per-Second`, `output_length`, `input_length`, `Library`, `Model_Name`.
- **Unique subset:** `Library == "vLLM"` (case-insensitive after whitespace trimming).
- **Comparison groups:** short prompt (`input_length <= 500` tokens) and long prompt (`input_length > 500` tokens).
- **Project approval and redistribution:** The student reports permission to include the original dataset and cleaned records in this course submission. The upstream Hugging Face repository does not declare a general license; this permission is limited to this submission.
- **Included source data:** `data/raw/LLM-inference-benchmark-3.csv`. The pipeline can also download the file from the dataset URL if it is absent.
- **Units:** The source repository does not document units. The dashboard provisionally interprets latency/TTFT as seconds, throughput as tokens/second, and prompt/output lengths as tokens based on labels and observed values; verify these with the dataset provider.

The pipeline records source, filter, cleaning, calculation definitions, row counts, and analysis duration in `outputs/tables/analysis_summary.json` after a successful run. Missing core measurements, exact duplicate rows, and invalid numeric values are excluded with counts recorded. The source uses `Not-Available` for some TTFT values; these rows remain for total-latency, throughput, and prompt-length analysis while TTFT statistics use available numeric values only. Latency IQR flags use `1.5 × IQR` and are retained in the cleaned data. NumPy sample standard deviation and variance use `ddof=1`; skewness uses `pandas.Series.skew`; Pearson correlation describes association, not causation.

## Setup (Windows PowerShell)

Tested with Python 3.10.11 and the exact dependency versions pinned in `requirements.txt`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `FLASK_SECRET_KEY` to a unique random value. Generate one with:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

Do not commit `.env`. The SQLite account database is created empty at `instance/app.sqlite` on startup and is ignored by Git.

## Run and use

```powershell
python app.py
```

Open `http://127.0.0.1:5000`, create an account, and sign in. The protected dashboard's **Run analysis** button loads the included source CSV (or downloads it if missing), applies the documented vLLM filter and cleaning steps, then writes:

- `outputs/static/` — three PNG graphs
- `outputs/animations/` — two self-contained Plotly HTML animations with Play/Pause controls
- `outputs/tables/` — cleaned data, preview, feature/group tables, and JSON analysis summary

All research outputs are served through authenticated routes; the public `static/` directory is limited to interface assets. The HTML animations progress through prompt-length and output-length categories, not time.

## Limitations

The source dataset's upstream license and measurement units are undocumented. The student reports permission to redistribute the original and cleaned records for this course submission; this is not a general license. The benchmark has no timestamp, so the project cannot identify temporal spikes, estimate incident rates, or establish that a serving configuration caused a latency change. Results apply only to the selected source revision and vLLM subset.

## Submission

- Public repository name: `EDS_TUPM-26-1828_ADONIS`
- IEEE paper PDF (submitted separately): `ADONIS_TUPM-26-1828_IEEE_Paper.pdf`
- LMS archive: `EDS_TUPM-26-1828_ADONIS.zip`

The archive contains the required application source, permitted dataset and cleaned output, exported graphs and animations, dependencies, and these instructions. It excludes virtual environments, the local SQLite account database, and secret values.
