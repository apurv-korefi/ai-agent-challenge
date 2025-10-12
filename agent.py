from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import re
import sys
import textwrap
import time
import traceback
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List

import pandas as pd
from dotenv import load_dotenv


# =============================================================================
# Simple console logging
# =============================================================================
def info(msg: str) -> None:
    print(f"[INFO] {msg}")

def warn(msg: str) -> None:
    print(f"[WARN] {msg}")

def err(msg: str) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)


# =============================================================================
# .env helpers
# =============================================================================
def str2bool(s: str | None, default: bool = False) -> bool:
    """Convert common truthy strings to bool."""
    if s is None:
        return default
    return s.strip().lower() in {"1", "true", "yes", "y", "on"}

def getenv_path(key: str, default: Optional[str] = None) -> Optional[Path]:
    """Read a path-like env var, return Path or None."""
    val = os.getenv(key, default)
    return Path(val) if val else None


# =============================================================================
# Path resolution
# =============================================================================
def resolve_paths(
    bank: str | None,
    pdf_path_arg: Optional[str],
    expected_csv_arg: Optional[str],
    output_csv_arg: Optional[str],
) -> Tuple[str, Path, Path, Path, Path]:
    """
    Resolve:
      - bank key,
      - PDF input,
      - expected CSV (ground truth),
      - output CSV (we write here every time),
      - parser module path (we generate/repair here).
    Precedence: CLI -> .env -> defaults under data/<bank>/
    """
    bank = (bank or os.getenv("BANK_TARGET", "")).strip().lower()
    if not bank:
        raise ValueError("Bank target not provided. Use --target or set BANK_TARGET in .env")

    data_dir = Path("data") / bank

    # PDF path
    pdf_path = Path(pdf_path_arg) if pdf_path_arg else (getenv_path("PDF_PATH") or (data_dir / f"{bank}_sample.pdf"))

    # Expected CSV (prefer expected.csv; fallback to result.csv if not overridden)
    if expected_csv_arg:
        expected_csv = Path(expected_csv_arg)
    else:
        env_expected = getenv_path("EXPECTED_CSV")
        if env_expected:
            expected_csv = env_expected
        else:
            expected_csv = data_dir / "expected.csv"
            if not expected_csv.exists():
                fallback = data_dir / "result.csv"
                if fallback.exists():
                    expected_csv = fallback

    # Output CSV (this is what we write on each attempt)
    output_csv = Path(output_csv_arg) if output_csv_arg else (getenv_path("OUTPUT_CSV") or (data_dir / "output.csv"))
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # Parser file
    parser_path = Path("custom_parsers")
    parser_path.mkdir(parents=True, exist_ok=True)
    parser_path = parser_path / f"{bank}_parser.py"

    # Artifacts dir
    Path(".agent_artifacts").mkdir(parents=True, exist_ok=True)

    return bank, pdf_path, expected_csv, output_csv, parser_path


def ensure_files(pdf_path: Path, expected_csv: Path) -> None:
    """Fail fast if input files are missing (clear message for beginners)."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not expected_csv.exists():
        raise FileNotFoundError(
            f"Expected CSV not found: {expected_csv}\n"
            f"Tip: set EXPECTED_CSV in .env or pass --expected-csv. "
            f"(The script also falls back to data/<bank>/result.csv if present.)"
        )


# =============================================================================
# Dynamic import of generated parser
# =============================================================================
def dynamic_import(module_path: Path):
    """
    Import the generated parser module from disk and return the module object.
    We will try to call:
      - parse_to_csv(pdf_path, out_csv_path)  # preferred if present
      - else parse(pdf_path) -> DataFrame     # fallback (we write CSV ourselves)
    """
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


# =============================================================================
# CSV equality and diffs
# =============================================================================
def compare_dataframes(df: pd.DataFrame, expected: pd.DataFrame) -> Tuple[bool, str]:
    """
    Provide a friendly diff for beginners, but the pass/fail still hinges on .equals().
    """
    if df.equals(expected):
        return True, "DataFrame.equals(expected) -> True"

    diffs: List[str] = []

    # Column mismatch (names or order)
    if list(df.columns) != list(expected.columns):
        diffs.append(
            f"- Column mismatch.\n"
            f"  Got:      {list(df.columns)}\n"
            f"  Expected: {list(expected.columns)}"
        )

    # Shape mismatch (rows/cols count)
    if df.shape != expected.shape:
        diffs.append(f"- Shape mismatch. Got {df.shape}, expected {expected.shape}")

    # Dtype mismatch (often reveals numeric vs string issues)
    if tuple(df.dtypes.astype(str)) != tuple(expected.dtypes.astype(str)):
        diffs.append(
            f"- Dtype mismatch.\n"
            f"  Got:      {tuple(df.dtypes.astype(str))}\n"
            f"  Expected: {tuple(expected.dtypes.astype(str))}"
        )

    # Quick preview of both frames
    diffs.append(f"- Head of output df (first 5 rows):\n{df.head(5).to_string(index=False)}")
    diffs.append(f"- Head of expected df (first 5 rows):\n{expected.head(5).to_string(index=False)}")

    # If shapes & columns match, show up to 5 first-row differences
    try:
        if df.shape == expected.shape and list(df.columns) == list(expected.columns):
            bad_rows = []
            N = min(10, len(df))
            for i in range(N):
                a = df.iloc[i].tolist()
                b = expected.iloc[i].tolist()
                if a != b:
                    bad_rows.append((i, a, b))
            if bad_rows:
                sample = "\n".join(
                    f"  row {i}: output={ra} | expected={rb}" for i, ra, rb in bad_rows[:5]
                )
                diffs.append("- Sample row differences:\n" + sample)
    except Exception:
        pass

    return False, "\n".join(diffs)


def write_output_csv(df: pd.DataFrame, out_path: Path) -> None:
    """Write output.csv from a DataFrame (no index column)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def run_file_equality_check(
    parser_module_path: Path,
    pdf_path: Path,
    output_csv_path: Path,
    expected_csv_path: Path,
) -> Tuple[bool, str]:
    """
    1) Import the generated parser module.
    2) Prefer calling parse_to_csv(pdf, output.csv) if present; otherwise call parse() and write CSV here.
    3) Load output.csv and expected.csv and compare with DataFrame.equals().

    Returns: (ok, report)
      ok    -> True when equals() passes.
      report-> helpful text (diffs or success string).
    """
    module = dynamic_import(parser_module_path)

    # Ensure output.csv is created by THIS run (fresh)
    if hasattr(module, "parse_to_csv"):
        try:
            module.parse_to_csv(str(pdf_path), str(output_csv_path))  # type: ignore[attr-defined]
        except Exception as e:
            tb = traceback.format_exc()
            return False, f"Runtime error in parse_to_csv('{pdf_path}', '{output_csv_path}'):\n{e}\n{tb}"
    else:
        # Fallback to parse() -> DataFrame -> write CSV
        if not hasattr(module, "parse"):
            return False, f"{parser_module_path} must define parse(pdf_path) -> DataFrame (not found)."
        try:
            df = module.parse(str(pdf_path))  # type: ignore[attr-defined]
            if not isinstance(df, pd.DataFrame):
                return False, f"`parse` must return pandas.DataFrame, got {type(df)}"
            write_output_csv(df, output_csv_path)
        except Exception as e:
            tb = traceback.format_exc()
            return False, f"Runtime error in parse('{pdf_path}'):\n{e}\n{tb}"

    # Now read both files and compare strictly
    try:
        output_df = pd.read_csv(output_csv_path)
    except Exception as e:
        return False, f"Failed reading output CSV at {output_csv_path}: {e}"
    try:
        expected_df = pd.read_csv(expected_csv_path)
    except Exception as e:
        return False, f"Failed reading expected CSV at {expected_csv_path}: {e}"

    ok, report = compare_dataframes(output_df, expected_df)

    # ---------------- Windows cleanup to avoid PermissionError on temp files ----------------
    # Camelot/Ghostscript can keep temp PDFs open a moment longer on Windows.
    # Drop references, collect garbage, and give the system a brief moment to release handles.
    if platform.system() == "Windows":
        try:
            del module
        except Exception:
            pass
        gc.collect()
        time.sleep(0.2)
    # --------------------------------------------------------------------------------------

    return ok, report


# =============================================================================
# LLM abstraction (Gemini / Groq)
# =============================================================================
class BaseLLM:
    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        raise NotImplementedError

class GeminiLLM(BaseLLM):
    def __init__(self):
        import google.generativeai as genai  # lazy import
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY not set for Gemini provider.")
        genai.configure(api_key=api_key)
        self._genai = genai

    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        model_name = model or "gemini-1.5-pro"
        gen_model = self._genai.GenerativeModel(model_name)
        resp = gen_model.generate_content(prompt)
        text = getattr(resp, "text", None)
        if not text and getattr(resp, "candidates", None):
            parts = []
            for part in resp.candidates[0].content.parts:
                if getattr(part, "text", None):
                    parts.append(part.text)
            text = "\n".join(parts)
        return text or ""

class GroqLLM(BaseLLM):
    def __init__(self):
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set for Groq provider.")
        self._client = Groq(api_key=api_key)

    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        model_name = model or "llama-3.1-70b-versatile"
        resp = self._client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a precise coding assistant. Output only Python code when asked."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""


def pick_llm(provider: Optional[str]) -> Tuple[BaseLLM, str]:
    """
    Provider choice rules:
    - If --provider provided (or PROVIDER in .env), honor it.
    - Else try in order: groq -> gemini
    - If none available and you're not in --offline mode, we'll error out.
    """
    errors = []
    if provider in (None, "groq"):
        try:
            return GroqLLM(), "groq"
        except Exception as e:
            errors.append(f"[groq] {e}")
            if provider == "groq":
                raise
    if provider in (None, "gemini"):
        try:
            return GeminiLLM(), "gemini"
        except Exception as e:
            errors.append(f"[gemini] {e}")
            if provider == "gemini":
                raise
    raise RuntimeError("No working LLM provider. Errors: " + " | ".join(errors))


# =============================================================================
# Prompt builders — with OS-aware extraction guidance for Windows
# =============================================================================
def _os_engine_hint() -> str:
    """
    Give the LLM a clear extraction engine hint:
    - On Windows, prefer pdfplumber and avoid Camelot (temp lock issues).
    - Allow an explicit override via PREFER_PLUMBER=true in .env
    """
    prefer_plumber_env = str2bool(os.getenv("PREFER_PLUMBER"), False)
    if platform.system() == "Windows" or prefer_plumber_env:
        return ("On Windows or when PREFER_PLUMBER=true: "
                "prefer pdfplumber and avoid Camelot (Ghostscript temp-file locks on Windows).")
    else:
        return ("On Linux/macOS: try Camelot first (flavor='lattice' then 'stream'); "
                "if Camelot fails, fall back to pdfplumber.")

AGENT_SPEC_BASE = """
You will write ONE Python module:
    custom_parsers/<BANK>_parser.py

It MUST define:
    def parse(pdf_path: str) -> "pandas.DataFrame"

It MAY also define (convenience, recommended):
    def parse_to_csv(pdf_path: str, out_csv_path: str) -> None
        - internally calls parse(pdf_path) and writes the DataFrame to out_csv_path with index=False

Contract:
- Return a DataFrame whose COLUMNS (names + order), DTYPES, VALUES, and ROW ORDER exactly match the expected CSV.
- Be robust to:
    • Repeated header rows across pages
    • Wrapped/multi-line descriptions (merge continuation lines into the previous row)
    • Thousands separators, negative amounts, and blanks
- Normalize headers to the exact names and order found in the expected CSV.
- Parse dates day-first (e.g., dd-mm-yyyy).
- Keep code simple, readable, and well-commented—no CLI, no tests, no external state.
- The agent will compare the CSV you produce (output.csv) to the expected CSV using pandas.DataFrame.equals.
"""

def _agent_spec_with_engine_hint() -> str:
    """Append the OS-aware engine guidance to the base spec."""
    return AGENT_SPEC_BASE + "\n- Extraction engine guidance:\n    • " + _os_engine_hint() + "\n"

def extract_code_block(text: str) -> str:
    """LLMs sometimes wrap code in ``` fences. Strip them if present."""
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return (m.group(1).strip() if m else text.strip())

def make_first_prompt(bank: str, pdf_path: Path, expected_df: pd.DataFrame, expected_csv_path: Path) -> str:
    expected_cols = list(expected_df.columns)
    expected_head = expected_df.head(10).to_string(index=False)
    return textwrap.dedent(f"""
    Write the file: custom_parsers/{bank}_parser.py

    {_agent_spec_with_engine_hint()}

    Context:
    - Bank key: {bank!r}
    - PDF path: {pdf_path}
    - Expected CSV path: {expected_csv_path}
    - Expected columns (order-sensitive): {expected_cols}

    First 10 rows of the expected CSV (for reference):
    {expected_head}

    Return ONLY the Python code for the module (no fences, no explanations).
    """)

def make_repair_prompt(
    bank: str,
    pdf_path: Path,
    expected_df: pd.DataFrame,
    expected_csv_path: Path,
    output_csv_path: Path,
    prior_code: str,
    diff_report: str,
) -> str:
    expected_cols = list(expected_df.columns)
    return textwrap.dedent(f"""
    The previously generated file custom_parsers/{bank}_parser.py failed strict CSV equality.

    {_agent_spec_with_engine_hint()}

    Context:
    - Bank key: {bank!r}
    - PDF path: {pdf_path}
    - Expected CSV path: {expected_csv_path}
    - Output CSV path (your code should create this, either via parse_to_csv() or parse()+to_csv): {output_csv_path}
    - Expected columns (order-sensitive): {expected_cols}

    Differences to fix (based on comparing output.csv vs expected.csv with DataFrame.equals):
    {diff_report}

    Previous code (revise and improve this):
    ```
    {prior_code}
    ```

    Return ONLY the corrected Python code for the module (no fences, no explanations).
    """)


# =============================================================================
# Offline baseline stub (Windows-safe; prefers pdfplumber on Windows)
# =============================================================================
def generate_offline_stub(expected_columns: List[str]) -> str:
    """
    Generates a simple parser module as a string.
    - On Windows: skip Camelot, prefer pdfplumber (temp-file lock avoidance).
    - Everywhere: use context managers so PDF handles close promptly.
    """
    cols_repr = "[" + ", ".join(repr(c) for c in expected_columns) + "]"
    return textwrap.dedent(f"""
    import re
    import platform
    import time
    import gc
    import pandas as pd

    IS_WINDOWS = (platform.system() == "Windows")

    def _try_camelot(pdf_path: str) -> pd.DataFrame:
        if IS_WINDOWS:
            # Avoid Camelot on Windows to sidestep Ghostscript temp-file locks.
            return pd.DataFrame()
        try:
            import camelot
        except Exception:
            return pd.DataFrame()
        for flavor in ("lattice", "stream"):
            try:
                tables = camelot.read_pdf(pdf_path, flavor=flavor, pages="all")
                if tables and len(tables) > 0:
                    df = pd.concat([t.df for t in tables], ignore_index=True)
                    # Give Ghostscript a beat to release temp files
                    gc.collect()
                    time.sleep(0.1)
                    return df
            except Exception:
                pass
        return pd.DataFrame()

    def _try_pdfplumber(pdf_path: str) -> pd.DataFrame:
        try:
            import pdfplumber
        except Exception:
            return pd.DataFrame()
        rows = []
        # ALWAYS use a context manager so the file handle closes
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                # 1) Try a single-table extraction
                try:
                    table = page.extract_table()
                    if table:
                        rows.extend(table)
                        continue
                except Exception:
                    pass
                # 2) Try multiple tables
                try:
                    tables = page.extract_tables() or []
                    if tables:
                        rows.extend(tables[0])
                        continue
                except Exception:
                    pass
                # 3) Fallback: text lines -> split on wide gaps
                text = page.extract_text() or ""
                for ln in text.splitlines():
                    parts = re.split(r"\\s{{2,}}", ln.strip())
                    if parts:
                        rows.append(parts)
        if not rows:
            return pd.DataFrame()
        width = max(len(r) for r in rows)
        norm = [r + [""] * (width - len(r)) for r in rows]
        return pd.DataFrame(norm)

    def _normalize_and_clean(df: pd.DataFrame, expected: list[str]) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=expected)

        # 1) Pick a header row near top (most non-empty cells)
        best_i, best_score = 0, -1
        for i in range(min(10, len(df))):
            score = df.iloc[i].notna().sum()
            if score > best_score:
                best_i, best_score = i, score
        headers = [str(x).strip() for x in df.iloc[best_i].tolist()]
        df = df.iloc[best_i+1:].reset_index(drop=True)
        df.columns = headers

        # 2) Map headers to expected names (simple normalization)
        mapping = {{
            'date':'Date', 'txn date':'Date', 'transaction date':'Date',
            'description':'Description', 'narration':'Description', 'details':'Description',
            'debit':'Debit Amt', 'withdrawal':'Debit Amt', 'debit amt':'Debit Amt', 'dr':'Debit Amt',
            'credit':'Credit Amt', 'deposit':'Credit Amt', 'credit amt':'Credit Amt', 'cr':'Credit Amt',
            'balance':'Balance', 'closing balance':'Balance', 'running balance':'Balance'
        }}
        new_cols = []
        for c in df.columns:
            k = re.sub(r"[^a-z]", "", str(c).lower())
            new_cols.append(mapping.get(k, c))
        df.columns = new_cols

        # 3) Keep expected cols in order; fill missing
        for col in expected:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[expected].copy()

        # 4) Light type coercion (numbers/dates)
        def to_num(x):
            if pd.isna(x):
                return pd.NA
            s = str(x).replace(",", "").replace("–", "-").replace("—", "-").strip()
            if s in ("", "-", "."):
                return pd.NA
            try:
                return float(s)
            except Exception:
                return pd.NA
        for c in ("Debit Amt", "Credit Amt", "Balance"):
            if c in df.columns:
                df[c] = df[c].map(to_num)
        if "Date" in df.columns:
            try:
                df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce").dt.strftime("%d-%m-%Y")
            except Exception:
                pass

        # 5) Merge continuation description lines
        if "Description" in df.columns:
            out = []
            for _, row in df.iterrows():
                is_cont = (
                    (not row.get("Date")) and
                    (pd.isna(row.get("Debit Amt")) or row.get("Debit Amt") in ("", None)) and
                    (pd.isna(row.get("Credit Amt")) or row.get("Credit Amt") in ("", None)) and
                    (pd.isna(row.get("Balance")) or row.get("Balance") in ("", None))
                )
                if is_cont and out:
                    prev = out[-1]
                    prev["Description"] = (str(prev.get("Description", "")) + " " + str(row.get("Description", ""))).strip()
                    out[-1] = prev
                else:
                    out.append(row.to_dict())
            df = pd.DataFrame(out)

        # Final order & return
        df = df[[c for c in expected if c in df.columns]].copy()
        for c in expected:
            if c not in df.columns:
                df[c] = pd.NA
        return df[expected].reset_index(drop=True)

    def parse(pdf_path: str) -> "pd.DataFrame":
        expected = {cols_repr}
        # On Windows: prefer pdfplumber; elsewhere try Camelot first for ruled tables
        if IS_WINDOWS:
            df = _try_pdfplumber(pdf_path)
            if df.empty:
                df = _try_camelot(pdf_path)
        else:
            df = _try_camelot(pdf_path)
            if df.empty:
                df = _try_pdfplumber(pdf_path)
        if df.empty:
            return pd.DataFrame(columns=expected)
        return _normalize_and_clean(df, expected)

    def parse_to_csv(pdf_path: str, out_csv_path: str) -> None:
        df = parse(pdf_path)
        df.to_csv(out_csv_path, index=False)
        # Help Windows release any file handles quickly
        gc.collect()
        time.sleep(0.1)
    """)


# =============================================================================
# Code writing & artifacts
# =============================================================================
def write_parser(bank: str, code: str) -> Path:
    """Persist generated code to custom_parsers/<bank>_parser.py (strip accidental fences)."""
    path = Path("custom_parsers") / f"{bank}_parser.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    code = extract_code_block(code)
    path.write_text(code, encoding="utf-8")
    info(f"Wrote parser to {path}")
    return path

def save_attempt_artifact(bank: str, attempt: int, code: str) -> None:
    """Store each attempt for debugging."""
    (Path(".agent_artifacts") / f"{bank}_attempt_{attempt}.py").write_text(code, encoding="utf-8")


# =============================================================================
# Agent config & main loop
# =============================================================================
@dataclass
class AgentConfig:
    bank: str
    pdf_path: Path
    expected_csv_path: Path
    output_csv_path: Path
    provider: Optional[str]
    model: Optional[str]
    max_attempts: int
    offline: bool

def run_agent(cfg: AgentConfig) -> int:
    """Generate/repair parser → write output.csv → compare vs expected.csv → self-fix loop."""
    try:
        expected_df_for_prompt = pd.read_csv(cfg.expected_csv_path)
    except Exception as e:
        err(f"Failed to read expected CSV for prompt: {cfg.expected_csv_path}\n{e}")
        return 2

    last_code: Optional[str] = None

    for attempt in range(1, cfg.max_attempts + 1):
        print(f"\n=== Attempt {attempt}/{cfg.max_attempts} ===")

        # 1) Generate code for this attempt
        if cfg.offline and attempt == 1:
            info("Offline mode: writing baseline stub (no LLM).")
            code = generate_offline_stub(list(expected_df_for_prompt.columns))
        else:
            provider_choice = cfg.provider or os.getenv("PROVIDER") or None
            try:
                llm, provider_used = pick_llm(provider_choice)
                info(f"Using LLM provider: {provider_used}")
            except Exception as e:
                if not cfg.offline:
                    err(f"LLM provider error: {e}\n"
                        f"Tip: set GOOGLE_API_KEY / GROQ_API_KEY / OPENAI_API_KEY in .env, or run with --offline.")
                    return 2
                warn("Falling back to offline stub due to LLM provider init failure.")
                code = generate_offline_stub(list(expected_df_for_prompt.columns))
                provider_used = "offline"

            if last_code is None:
                prompt = make_first_prompt(cfg.bank, cfg.pdf_path, expected_df_for_prompt, cfg.expected_csv_path)
            else:
                # Build a file-based diff by actually generating output.csv with the previous code
                prev_parser_path = write_parser(cfg.bank, last_code)
                ok_prev, diff_prev = run_file_equality_check(
                    prev_parser_path, cfg.pdf_path, cfg.output_csv_path, cfg.expected_csv_path
                )
                if ok_prev:
                    info("✅ output.csv already equals expected.csv (after previous attempt).")
                    return 0
                prompt = make_repair_prompt(
                    cfg.bank, cfg.pdf_path, expected_df_for_prompt, cfg.expected_csv_path,
                    cfg.output_csv_path, last_code, diff_prev
                )

            raw = llm.generate(prompt, model=(cfg.model or os.getenv("MODEL") or None))
            code = extract_code_block(raw)
            if not code.strip():
                err("Received empty response from LLM.")
                return 2

        # 2) Persist code & keep artifact
        parser_path = write_parser(cfg.bank, code)
        save_attempt_artifact(cfg.bank, attempt, code)

        # 3) Create/refresh OUTPUT_CSV and do file-based equality check
        ok, report = run_file_equality_check(
            parser_path, cfg.pdf_path, cfg.output_csv_path, cfg.expected_csv_path
        )
        if ok:
            info("✅ Strict equality passed (output.csv equals expected.csv).")
            info(f"Parser path: {parser_path}")
            info(f"Output CSV:  {cfg.output_csv_path}")
            return 0

        warn("Not equal yet. Will try to self-fix (if attempts remain).")
        last_code = code

    print("\n❗ Reached max attempts without passing equality.")
    print(f"• Check generated parser: {parser_path}")
    print(f"• Review output CSV:      {cfg.output_csv_path}")
    return 1


# =============================================================================
# CLI
# =============================================================================
def main():
    # Load .env first so CLI defaults can read env values
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Agent-as-Coder: generate/repair parser, write output.csv, and assert equals(expected.csv)."
    )
    parser.add_argument("--target", default=os.getenv("BANK_TARGET", None),
                        help="Bank key, e.g., icici, sbi, hdfc (or set BANK_TARGET in .env)")
    parser.add_argument("--pdf-path", default=os.getenv("PDF_PATH", None),
                        help="Path to the bank statement PDF (or set PDF_PATH in .env)")
    parser.add_argument("--expected-csv", default=os.getenv("EXPECTED_CSV", None),
                        help="Path to the expected CSV (or set EXPECTED_CSV in .env)")
    parser.add_argument("--output-csv", default=os.getenv("OUTPUT_CSV", None),
                        help="Path to write output CSV (or set OUTPUT_CSV in .env)")
    parser.add_argument("--provider", choices=["gemini", "groq", "openai"], default=os.getenv("PROVIDER", None),
                        help="LLM provider (or set PROVIDER in .env). Default: auto-detect")
    parser.add_argument("--model", default=os.getenv("MODEL", None),
                        help="Optional model override (or set MODEL in .env)")
    parser.add_argument("--max-attempts", type=int, default=int(os.getenv("MAX_ATTEMPTS", "3")),
                        help="Max code-gen/self-fix attempts (or set MAX_ATTEMPTS in .env)")
    parser.add_argument("--offline", action="store_true", default=str2bool(os.getenv("OFFLINE"), False),
                        help="Use an offline stub on attempt #1 (or set OFFLINE=true in .env)")

    args = parser.parse_args()

    try:
        bank, pdf_path, expected_csv, output_csv, parser_path = resolve_paths(
            args.target, args.pdf_path, args.expected_csv, args.output_csv
        )
        ensure_files(pdf_path, expected_csv)
    except Exception as e:
        err(str(e))
        sys.exit(2)

    cfg = AgentConfig(
        bank=bank,
        pdf_path=pdf_path,
        expected_csv_path=expected_csv,
        output_csv_path=output_csv,
        provider=args.provider,
        model=args.model,
        max_attempts=max(1, args.max_attempts),
        offline=bool(args.offline),
    )

    rc = run_agent(cfg)
    sys.exit(rc)


if __name__ == "__main__":
    main()
