from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px


DATASET_URL = (
    "https://huggingface.co/datasets/rbgo/llm-inference-benchmark/"
    "resolve/main/LLM-inference-benchmark-3.csv"
)
DATASET_NAME = "rbgo/llm-inference-benchmark"
DATASET_FILENAME = "LLM-inference-benchmark-3.csv"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / DATASET_FILENAME
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

NUMERIC_COLUMNS = (
    "Token_Count",
    "TTFT",
    "Latency",
    "Tokens-per-Second",
    "output_length",
    "input_length",
)
REQUIRED_COLUMNS = (
    "TTFT",
    "Latency",
    "Tokens-per-Second",
    "output_length",
    "input_length",
    "Library",
    "Model_Name",
)


class PipelineError(Exception):
    """Base class for expected data-pipeline errors."""


class DatasetLoadError(PipelineError):
    """Raised when the source dataset cannot be loaded."""


class DatasetValidationError(PipelineError):
    """Raised when the dataset does not have the expected schema or records."""


def download_dataset(destination: Path = RAW_DATA_PATH) -> Path:
    """Download and cache the published CSV without bundling it in the repository."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(DATASET_URL, timeout=30) as response:
            if response.status != 200:
                raise DatasetLoadError(
                    f"Dataset download returned HTTP status {response.status}."
                )
            temporary_path.write_bytes(response.read())
        temporary_path.replace(destination)
    except (OSError, URLError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise DatasetLoadError(
            "Could not download the benchmark CSV. Check the network connection "
            "or place the source file in data/raw."
        ) from exc
    return destination


def load_dataset(path: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    """Read a local CSV or fetch the configured Hugging Face CSV on first run."""
    source_path = Path(path) if path is not None else RAW_DATA_PATH
    if path is None and not source_path.exists():
        source_path = download_dataset(source_path)
    elif not source_path.is_file():
        raise DatasetLoadError(f"Dataset file was not found: {source_path}")

    try:
        frame = pd.read_csv(source_path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise DatasetLoadError(f"Could not read dataset CSV: {exc}") from exc
    return frame, str(source_path)


def _column_key(name: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize source column names and validate the variables used downstream."""
    aliases = {
        "tokencount": "Token_Count",
        "ttft": "TTFT",
        "latency": "Latency",
        "tokenspersecond": "Tokens-per-Second",
        "outputlength": "output_length",
        "inputlength": "input_length",
        "library": "Library",
        "modelname": "Model_Name",
    }
    rename = {
        column: aliases[_column_key(column)]
        for column in frame.columns
        if _column_key(column) in aliases
    }
    standardized = frame.rename(columns=rename).copy()
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(standardized.columns))
    if missing_columns:
        raise DatasetValidationError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )
    if standardized.columns.duplicated().any():
        raise DatasetValidationError(
            "Dataset contains duplicate columns after column-name normalization."
        )
    return standardized


def apply_unique_filter(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Select the vLLM records as this project's unique, documented subset."""
    library = frame["Library"].astype("string").str.strip().str.casefold()
    subset = frame.loc[library.eq("vllm")].copy()
    if subset.empty:
        raise DatasetValidationError(
            "The selected vLLM subset is empty; check the Library column values."
        )
    return subset, {
        "source_rows": int(len(frame)),
        "subset_rows": int(len(subset)),
        "excluded_by_filter": int(len(frame) - len(subset)),
    }


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Convert measurements, remove invalid/duplicate rows, and flag IQR outliers."""
    cleaned = frame.copy()
    numeric_columns = [column for column in NUMERIC_COLUMNS if column in cleaned]
    original_nonempty = cleaned[numeric_columns].notna()
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    conversion_failures = int(
        (original_nonempty & cleaned[numeric_columns].isna()).sum().sum()
    )
    core_columns = [
        "Latency",
        "Tokens-per-Second",
        "output_length",
        "input_length",
        "Library",
        "Model_Name",
    ]
    missing_rows = cleaned[core_columns].isna().any(axis=1)
    removed_missing = int(missing_rows.sum())
    cleaned = cleaned.loc[~missing_rows].copy()
    unavailable_ttft_rows = int(cleaned["TTFT"].isna().sum())

    duplicate_rows = cleaned.duplicated()
    removed_duplicates = int(duplicate_rows.sum())
    cleaned = cleaned.loc[~duplicate_rows].copy()

    invalid_rows = (
        cleaned["Latency"].le(0)
        | cleaned["TTFT"].lt(0).fillna(False)
        | cleaned["Tokens-per-Second"].le(0)
        | cleaned["input_length"].le(0)
        | cleaned["output_length"].le(0)
    )
    removed_invalid = int(invalid_rows.sum())
    cleaned = cleaned.loc[~invalid_rows].copy()
    if len(cleaned) < 2:
        raise DatasetValidationError(
            "At least two valid vLLM observations are required for sample statistics."
        )

    q1 = float(cleaned["Latency"].quantile(0.25))
    q3 = float(cleaned["Latency"].quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    cleaned["Latency_IQR_Outlier"] = (
        cleaned["Latency"].lt(lower_bound) | cleaned["Latency"].gt(upper_bound)
    )
    cleaned["Prompt_Group"] = np.where(
        cleaned["input_length"].le(500),
        "Short prompt (≤500 tokens)",
        "Long prompt (>500 tokens)",
    )

    summary = {
        "subset_rows_before_cleaning": int(len(frame)),
        "numeric_conversion_failures": conversion_failures,
        "rows_removed_for_missing_core_values": removed_missing,
        "rows_with_unavailable_ttft_retained_for_other_metrics": unavailable_ttft_rows,
        "exact_duplicate_rows_removed": removed_duplicates,
        "rows_removed_for_invalid_values": removed_invalid,
        "rows_after_cleaning": int(len(cleaned)),
        "latency_iqr_outliers_flagged_not_removed": int(
            cleaned["Latency_IQR_Outlier"].sum()
        ),
    }
    return cleaned, summary


def _sample_statistics(series: pd.Series) -> dict[str, float | int | None]:
    values = series.dropna().to_numpy(dtype=float)
    count = int(values.size)
    if count == 0:
        raise DatasetValidationError(f"No valid values remain for {series.name}.")
    return {
        "count": count,
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "sample_standard_deviation": (
            float(np.std(values, ddof=1)) if count > 1 else None
        ),
        "sample_variance": float(np.var(values, ddof=1)) if count > 1 else None,
        "skewness": float(series.skew()) if count > 2 else None,
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "range": float(np.max(values) - np.min(values)),
        "interquartile_range": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
    }


def analyze_dataset(frame: pd.DataFrame) -> dict[str, object]:
    """Calculate sample statistics, prompt-group comparisons, and Pearson correlation."""
    measures = [
        ("Latency", "Total inference latency", "seconds (as represented in source)"),
        ("TTFT", "Time to first token (TTFT)", "seconds (as represented in source)"),
        (
            "Tokens-per-Second",
            "Generation throughput",
            "tokens/second (as represented in source)",
        ),
        ("input_length", "Prompt length", "tokens"),
    ]
    statistics = [
        {
            "column": column,
            "label": label,
            "unit": unit,
            **_sample_statistics(frame[column]),
        }
        for column, label, unit in measures
    ]

    groups = []
    for label in ("Short prompt (≤500 tokens)", "Long prompt (>500 tokens)"):
        group = frame.loc[frame["Prompt_Group"].eq(label)]
        if group.empty:
            continue
        latency_stats = _sample_statistics(group["Latency"])
        groups.append(
            {
                "group": label,
                "count": int(len(group)),
                "mean_latency_seconds": latency_stats["mean"],
                "median_latency_seconds": latency_stats["median"],
                "sample_standard_deviation_seconds": latency_stats[
                    "sample_standard_deviation"
                ],
                "mean_throughput_tokens_per_second": float(
                    np.mean(group["Tokens-per-Second"].to_numpy(dtype=float))
                ),
            }
        )

    x = frame["input_length"].to_numpy(dtype=float)
    y = frame["Latency"].to_numpy(dtype=float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        correlation = None
    else:
        correlation = float(np.corrcoef(x, y)[0, 1])

    return {
        "observations": int(len(frame)),
        "statistics": statistics,
        "group_comparison": groups,
        "correlation": {
            "method": "Pearson product-moment correlation",
            "x": "input_length (tokens)",
            "y": "Latency (seconds as represented in source)",
            "coefficient": correlation,
        },
        "interpretation": _interpret_findings(statistics, groups, correlation),
    }


def _interpret_findings(
    statistics: list[dict[str, object]],
    groups: list[dict[str, object]],
    correlation: float | None,
) -> list[str]:
    latency = next(item for item in statistics if item["column"] == "Latency")
    findings = [
        (
            f"Across {latency['count']} cleaned vLLM records, mean total latency was "
            f"{latency['mean']:.3f} s and median latency was {latency['median']:.3f} s."
        ),
        (
            f"Latency skewness was {latency['skewness']:.3f}; "
            f"{latency['interquartile_range']:.3f} s is the interquartile spread. "
            "IQR-flagged observations remain in the analysis."
        ),
    ]
    if len(groups) == 2:
        short_group, long_group = groups
        findings.append(
            f"Median latency was {short_group['median_latency_seconds']:.3f} s for "
            f"{short_group['count']} short-prompt records and "
            f"{long_group['median_latency_seconds']:.3f} s for "
            f"{long_group['count']} long-prompt records."
        )
    if correlation is None:
        findings.append(
            "Pearson correlation is undefined because one of the variables is constant."
        )
    else:
        findings.append(
            f"Prompt length and total latency had a Pearson r of {correlation:.3f}. "
            "This cross-sectional association does not establish causation."
        )
    return findings


def _save_static_graphs(frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#f8fafc",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#d8e0ea",
            "axes.labelcolor": "#243247",
            "text.color": "#142235",
            "xtick.color": "#526277",
            "ytick.color": "#526277",
            "font.family": "DejaVu Sans",
        }
    )

    fig, axis = plt.subplots(figsize=(9, 5))
    axis.hist(frame["Latency"], bins=18, color="#3c75e8", edgecolor="white")
    axis.set(title="Total Inference Latency Distribution", xlabel="Latency (seconds)", ylabel="Observations")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "latency_distribution.png", dpi=160)
    plt.close(fig)

    prompt_order = ["Short prompt (≤500 tokens)", "Long prompt (>500 tokens)"]
    groups = [
        frame.loc[frame["Prompt_Group"].eq(label), "Latency"].to_numpy(dtype=float)
        for label in prompt_order
    ]
    labels = [label for label, values in zip(prompt_order, groups) if values.size]
    values = [values for values in groups if values.size]
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.boxplot(
        values,
        labels=labels,
        patch_artist=True,
        boxprops={"facecolor": "#dce8ff", "edgecolor": "#3c75e8"},
        medianprops={"color": "#eb6b45", "linewidth": 2},
        whiskerprops={"color": "#708198"},
        capprops={"color": "#708198"},
        flierprops={"markerfacecolor": "#eb6b45", "markeredgecolor": "none", "alpha": 0.65},
    )
    axis.set(
        title="Latency by Prompt-Length Group",
        xlabel="Analyst-defined prompt group",
        ylabel="Latency (seconds)",
    )
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "latency_prompt_groups.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    for output_length, group in frame.groupby("output_length", sort=True):
        axis.scatter(
            group["input_length"],
            group["Latency"],
            s=34,
            alpha=0.72,
            label=f"{int(output_length)} output tokens",
        )
    axis.set(
        title="Prompt Length and Total Inference Latency",
        xlabel="Prompt length (tokens)",
        ylabel="Latency (seconds)",
    )
    axis.legend(title="Output length")
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "prompt_length_vs_latency.png", dpi=160)
    plt.close(fig)


def _save_animations(frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_model = (
        frame.groupby(["input_length", "Model_Name"], as_index=False)
        .agg(median_latency=("Latency", "median"))
        .sort_values(["input_length", "Model_Name"])
    )
    maximum_latency = float(by_model["median_latency"].max())
    prompt_animation = px.bar(
        by_model,
        x="median_latency",
        y="Model_Name",
        orientation="h",
        animation_frame="input_length",
        animation_group="Model_Name",
        category_orders={
            "input_length": sorted(frame["input_length"].unique().tolist()),
            "Model_Name": sorted(frame["Model_Name"].unique().tolist()),
        },
        range_x=[0, maximum_latency * 1.12],
        labels={
            "Model_Name": "Model",
            "median_latency": "Median latency (s)",
            "input_length": "Prompt length (tokens)",
        },
        title="Median Latency by Prompt Length",
        color_discrete_sequence=["#3c75e8"],
    )
    prompt_animation.update_layout(
        height=560,
        margin={"b": 75, "l": 145, "r": 30, "t": 85},
        transition={"duration": 450},
    )
    prompt_animation.update_yaxes(autorange="reversed")
    if prompt_animation.layout.sliders:
        prompt_animation.layout.sliders[0].currentvalue.prefix = "Input tokens: "
        prompt_animation.layout.sliders[0].currentvalue.font.size = 10
    prompt_animation.write_html(
        output_dir / "latency_by_prompt_length.html",
        include_plotlyjs=True,
        full_html=True,
        config={"displaylogo": False, "responsive": True},
    )

    animated = frame.copy()
    animated["_observation_key"] = (
        animated["Model_Name"].astype(str)
        + "-"
        + animated["input_length"].astype(str)
        + "-"
        + animated["output_length"].astype(str)
    )
    output_animation = px.scatter(
        animated,
        x="input_length",
        y="Latency",
        color="Prompt_Group",
        animation_frame="output_length",
        animation_group="_observation_key",
        category_orders={
            "output_length": sorted(frame["output_length"].unique().tolist())
        },
        range_x=[0, float(frame["input_length"].max()) * 1.05],
        range_y=[0, float(frame["Latency"].max()) * 1.08],
        hover_data=["Model_Name", "input_length", "output_length", "TTFT"],
        labels={
            "input_length": "Prompt length (tokens)",
            "Latency": "Latency (s)",
            "output_length": "Output length (tokens)",
            "Model_Name": "Model",
        },
        title="Latency by Output Length",
        color_discrete_map={
            "Short prompt (≤500 tokens)": "#3c75e8",
            "Long prompt (>500 tokens)": "#e8835c",
        },
    )
    output_animation.update_layout(
        height=560,
        margin={"b": 125, "l": 60, "r": 25, "t": 120},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 9},
        },
        transition={"duration": 450},
    )
    if output_animation.layout.sliders:
        output_animation.layout.sliders[0].currentvalue.prefix = "Output tokens: "
        output_animation.layout.sliders[0].currentvalue.font.size = 10
        output_animation.layout.sliders[0].y = -0.2
    if output_animation.layout.updatemenus:
        output_animation.layout.updatemenus[0].y = -0.18
    output_animation.write_html(
        output_dir / "latency_by_output_length.html",
        include_plotlyjs=True,
        full_html=True,
        config={"displaylogo": False, "responsive": True},
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def run_pipeline(
    dataset_path: str | Path | None = None,
    output_dir: str | Path = OUTPUT_ROOT,
) -> dict[str, object]:
    """Load, filter, clean, analyze, visualize, and export one reproducible run."""
    started_at = time.perf_counter()
    raw_frame, source_path = load_dataset(dataset_path)
    standardized = standardize_columns(raw_frame)
    subset, filter_summary = apply_unique_filter(standardized)
    cleaned, cleaning_summary = clean_dataset(subset)
    results = analyze_dataset(cleaned)
    results["source"] = {
        "dataset": DATASET_NAME,
        "url": DATASET_URL,
        "license": (
            "The student reports permission to include the original and cleaned "
            "records in this course submission. No general license is declared in "
            "the Hugging Face dataset metadata or repository files checked for this "
            "implementation; this permission is limited to this submission."
        ),
        "cached_filename": Path(source_path).name,
    }
    results["filter"] = {
        "description": "Library equals vLLM, case-insensitive after whitespace trimming.",
        "comparison_groups": (
            "Short prompt: input_length ≤500 tokens; "
            "long prompt: input_length >500 tokens."
        ),
        **filter_summary,
    }
    results["cleaning"] = cleaning_summary
    results["statistical_conventions"] = {
        "standard_deviation_and_variance": "Sample estimates; NumPy ddof=1.",
        "skewness": "Bias-adjusted Fisher-Pearson sample skewness (Pandas Series.skew).",
        "outliers": (
            "1.5×IQR rule on total latency; flagged observations are retained."
        ),
        "correlation": "Pearson correlation; descriptive association only.",
        "units": (
            "Source columns do not document measurement units. Seconds and tokens/second "
            "are inferred from the source values and labels; confirm with the provider."
        ),
        "missing_values": (
            "Rows with an unavailable TTFT remain in latency, throughput, and prompt-length "
            "analysis. TTFT statistics use only records with a numeric TTFT."
        ),
    }

    root = Path(output_dir)
    static_dir = root / "static"
    animation_dir = root / "animations"
    table_dir = root / "tables"
    _save_static_graphs(cleaned, static_dir)
    _save_animations(cleaned, animation_dir)
    table_dir.mkdir(parents=True, exist_ok=True)

    cleaned.to_csv(table_dir / "cleaned_data.csv", index=False)
    pd.DataFrame(results["statistics"]).to_csv(
        table_dir / "feature_summary.csv", index=False
    )
    pd.DataFrame(results["group_comparison"]).to_csv(
        table_dir / "group_comparison.csv", index=False
    )
    preview_columns = [
        "Model_Name",
        "input_length",
        "output_length",
        "TTFT",
        "Latency",
        "Tokens-per-Second",
        "Prompt_Group",
        "Latency_IQR_Outlier",
    ]
    cleaned.loc[:, preview_columns].head(12).to_csv(
        table_dir / "cleaned_preview.csv", index=False
    )
    results["processing_time_seconds"] = round(time.perf_counter() - started_at, 3)
    _write_json(table_dir / "analysis_summary.json", results)
    return results
