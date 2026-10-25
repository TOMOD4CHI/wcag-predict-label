
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SITES_FILE = BASE_DIR / "sites.txt"
OUTPUT_FILE = BASE_DIR / "dataset_lighthouse.csv"

AUDITS = [
    "image-alt",
    "color-contrast",
    "button-name",
    "link-name",
    "label",
    "html-has-lang",
    "html-lang-valid",
    "document-title",
    "aria-valid-attr",
    "aria-required-attr",
    "aria-allowed-attr",
    "frame-title",
    "input-image-alt",
    "list",
    "listitem",
]

COLUMNS = [
    "url",
    "score_lighthouse",
    "scan_date",
    "lighthouse_version",
] + AUDITS


def find_lighthouse():
    # Windows : Lighthouse est installé via npm
    executable = shutil.which("lighthouse.cmd")
    if not executable:
        executable = shutil.which("lighthouse")

    if not executable:
        raise FileNotFoundError(
            "Lighthouse introuvable. Vérifie : "
            "where.exe lighthouse.cmd"
        )

    return executable


def scan_site(url, lighthouse_path):
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "report.json"

        command = [
            lighthouse_path,
            url,
            "--only-categories=accessibility",
            "--output=json",
            f"--output-path={output}",
            "--chrome-flags=--headless",
            "--quiet",
        ]

        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=180
        )

        with open(output, encoding="utf-8") as f:
            data = json.load(f)

    score = data["categories"]["accessibility"].get("score")

    result = {
        "url": url,
        "score_lighthouse": round(score * 100, 2)
        if score is not None else "",
        "scan_date": data.get("fetchTime", ""),
        "lighthouse_version": data.get(
            "lighthouseVersion", ""
        ),
    }

    for audit_id in AUDITS:
        audit = data.get("audits", {}).get(audit_id, {})
        value = audit.get("score")
        result[audit_id] = value if value is not None else ""

    return result


def main():
    lighthouse_path = find_lighthouse()
    print("Lighthouse trouvé :", lighthouse_path)

    with open(SITES_FILE, encoding="utf-8") as f:
        urls = list(dict.fromkeys(
            line.strip()
            for line in f
            if line.strip()
            and not line.strip().startswith("#")
        ))

    print("Nombre de sites :", len(urls))

    # Reprendre les scans déjà enregistrés
    completed = set()

    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            completed = {
                row["url"] for row in reader
                if row.get("url")
            }

    file_exists = OUTPUT_FILE.exists() and OUTPUT_FILE.stat().st_size > 0

    with open(
        OUTPUT_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)

        if not file_exists:
            writer.writeheader()

        for i, url in enumerate(urls, 1):
            if url in completed:
                print(f"[{i}/{len(urls)}] Déjà analysé : {url}")
                continue

            print(f"[{i}/{len(urls)}] Analyse : {url}")

            try:
                result = scan_site(url, lighthouse_path)
                writer.writerow(result)
                f.flush()

                print("Score :", result["score_lighthouse"])

            except subprocess.TimeoutExpired:
                print("Erreur : délai dépassé")

            except subprocess.CalledProcessError as e:
                print("Erreur Lighthouse :", e.stderr[-500:])

            except Exception as e:
                print("Erreur :", e)

    print("\nTerminé ! Dataset :", OUTPUT_FILE)


if __name__ == "__main__":
    main()
