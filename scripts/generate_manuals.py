"""
Generate synthetic technical manuals for a CVD semiconductor deposition system.
Run once to populate data/manuals/ before indexing.

Usage:
    python scripts/generate_manuals.py
"""

import os
import json
from pathlib import Path
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-12-01-preview",
)

OUTPUT_DIR = Path("data/manuals")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MANUALS = [
    {
        "filename": "cvd_system_overview.txt",
        "prompt": (
            "Write a detailed 800-word technical overview for the cmpy G5+ CVD "
            "semiconductor deposition system. Include: system specifications, "
            "supported wafer sizes, process gas handling, temperature ranges, "
            "vacuum system description, and key safety interlocks. "
            "Use realistic engineering terminology."
        ),
    },
    {
        "filename": "maintenance_schedule.txt",
        "prompt": (
            "Write a detailed 800-word preventive maintenance schedule for a CVD "
            "deposition system. Include: daily checks, weekly procedures, monthly "
            "tasks (reactor chamber cleaning, gas line inspection), quarterly "
            "(pump service, heater calibration), annual (full chamber rebuild). "
            "Include specific torque values, part numbers, and time estimates."
        ),
    },
    {
        "filename": "error_codes_troubleshooting.txt",
        "prompt": (
            "Write a detailed 900-word troubleshooting guide for a CVD deposition system. "
            "Include 15 specific error codes (e.g., E001–E015) with: error description, "
            "probable causes, step-by-step resolution procedure, and when to escalate "
            "to field service. Cover vacuum errors, temperature faults, gas flow alarms, "
            "and interlock triggers."
        ),
    },
    {
        "filename": "process_recipes.txt",
        "prompt": (
            "Write a detailed 700-word guide on process recipe management for a CVD "
            "semiconductor system. Include: recipe parameters (temperature ramp rates, "
            "gas flows in sccm, pressure in mTorr, rotation speed in RPM), "
            "recipe versioning best practices, recipe validation procedure, "
            "and 3 example recipe summaries for GaN, SiC, and AlGaAs processes."
        ),
    },
    {
        "filename": "safety_procedures.txt",
        "prompt": (
            "Write a detailed 700-word safety procedures document for a CVD semiconductor "
            "deposition system using toxic and flammable process gases (NH3, TMGa, TMAl, H2). "
            "Include: PPE requirements, gas cabinet interlock tests, emergency shutdown "
            "procedure (step by step), gas leak response protocol, and regulatory "
            "references (SEMI S2, OSHA 1910.119)."
        ),
    },
]


def generate_manual(entry: dict) -> None:
    print(f"Generating {entry['filename']} ...")
    response = client.chat.completions.create(
        model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior technical writer for cmpy, a semiconductor "
                    "equipment manufacturer. Write precise, realistic engineering documentation."
                ),
            },
            {"role": "user", "content": entry["prompt"]},
        ],
        temperature=0.3,
    )
    text = response.choices[0].message.content
    out_path = OUTPUT_DIR / entry["filename"]
    out_path.write_text(text, encoding="utf-8")
    print(f"  Saved → {out_path} ({len(text)} chars)")


def main():
    for entry in MANUALS:
        generate_manual(entry)
    print("\nDone. Manuals saved to data/manuals/")


if __name__ == "__main__":
    main()
